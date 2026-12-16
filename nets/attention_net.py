import torch
import torch.nn as nn
import torch.nn.functional as F
from my_env.deua_env import DynamicEUAEnv


class GNN(nn.Module):
    """Single-layer MGDN: weighted mean aggregation on the fully connected server
    graph (paper Eq. 4-6).

    y_j = W_e * concat(e_j, h_N(j)),  h_N(j) = sum_k ew_jk * e_k / sum_k ew_jk
    where ew_jk = 1/(dis_jk + 1) and there are no self-loops.
    Input features: [B, M, in_dim]; g: [M, M] row-normalized edge weights.
    Implemented with dense matrix multiplication, which naturally supports batching
    and does not require DGL.
    """

    def __init__(self, in_dim, hidden_dim, n_layers=1):
        super(GNN, self).__init__()
        self.n_layers = n_layers
        # The first layer keeps the original parameter name `linear`, so 1-layer
        # checkpoints remain loadable after adding the depth ablation.
        self.linear = nn.Linear(in_dim * 2, hidden_dim)
        self.extra_layers = nn.ModuleList([
            nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(n_layers - 1)
        ])

    def forward(self, features, g):
        neighbor = torch.einsum('ij,bjd->bid', g, features)
        x = self.linear(torch.cat((features, neighbor), dim=-1))
        # ReLU between stacked layers; the last layer stays linear (same as 1-layer).
        for layer in self.extra_layers:
            x = F.relu(x)
            neighbor = torch.einsum('ij,bjd->bid', g, x)
            x = layer(torch.cat((x, neighbor), dim=-1))
        return x


class UserEncoder(nn.Module):
    def __init__(
        self,
        input_dim,      # user feature dimension
        hidden_dim=256, # embedding dimension
        num_layers=3,   # number of self-attention layers L
        num_heads=8,    # number of attention heads
        ff_dim=512      # feed-forward dimension
    ):
        super(UserEncoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        # initial embedding layer
        self.embedding = nn.Linear(input_dim, hidden_dim)

        # multi-layer self-attention + feed-forward
        self.attn_layers = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
            for _ in range(num_layers)
        ])
        self.ffn_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, ff_dim),
                nn.ReLU(),
                nn.Linear(ff_dim, hidden_dim)
            )
            for _ in range(num_layers)
        ])

        # feature enhancement layer (FEL)
        self.fel = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # adaptive feature fusion layer (AFFL)
        self.aff_weights = nn.Parameter(torch.ones(num_layers) / num_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # feature combination layer (FCL)
        self.fcl = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, user_features):
        """
        user_features: [batch, num_users, input_dim]
        return: [batch, num_users, hidden_dim]
        """
        # initial embedding
        x = self.embedding(user_features)  # [B, N, H]

        # multi-layer self-attention + feed-forward
        layer_outputs = []
        for attn, ffn in zip(self.attn_layers, self.ffn_layers):
            # need_weights=False uses the memory-efficient / FlashAttention path,
            # reducing memory for large batches
            attn_out, _ = attn(x, x, x, need_weights=False)
            x = x + attn_out  # residual
            x = F.layer_norm(x, normalized_shape=[self.hidden_dim])

            # feed-forward
            ffn_out = ffn(x)
            x = x + ffn_out  # residual
            x = F.layer_norm(x, normalized_shape=[self.hidden_dim])

            layer_outputs.append(x)

        # feature enhancement layer (FEL)
        fel_out = self.fel(x)

        # adaptive feature fusion (AFFL)
        aff_out = sum(w * self.layer_norm(out) for w, out in zip(self.aff_weights, layer_outputs))

        # feature combination layer (FCL)
        combined = torch.cat([fel_out, aff_out], dim=-1)
        final_emb = self.fcl(combined)

        return final_emb



class ServerEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, embedding_type='linear', gnn_layers=1):
        super(ServerEncoder, self).__init__()
        if embedding_type == 'linear':
            self.embedding = nn.Linear(input_dim, hidden_dim)
        elif embedding_type == 'gnn':
            self.embedding = GNN(input_dim, hidden_dim, n_layers=gnn_layers)

    def forward(self, inputs, g=None):
        if g is not None:
            return self.embedding(inputs, g)
        return self.embedding(inputs)


class Attention(nn.Module):
    def __init__(self, hidden_dim, temperature=1.0, glimpse_dim=256):
        super(Attention, self).__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.glimpse_dim = glimpse_dim

        # glimpse module (builds the context vector)
        self.W_q = nn.Linear(hidden_dim, glimpse_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, glimpse_dim, bias=False)
        self.W_v = nn.Linear(hidden_dim, glimpse_dim, bias=False)

        # pointer module (computes the matching scores)
        self.W1 = nn.Linear(glimpse_dim, hidden_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def set_temperature(self, temperature):
        """tau: softmax(score/temperature); smaller tau makes the policy sharper."""
        self.temperature = float(temperature)

    def glimpse(self, user_emb, server_embs):
        """Glimpse: build the context vector of the user."""
        q = self.W_q(user_emb)          # [B, 1, G]
        k = self.W_k(server_embs)      # [B, M, G]
        v = self.W_v(server_embs)      # [B, M, G]

        attn_score = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.glimpse_dim, dtype=torch.float32))
        attn_weight = F.softmax(attn_score, dim=-1)
        context = torch.matmul(attn_weight, v)  # [B, 1, G]
        return context

    def pointer(self, context, server_embs, mask):
        """Pointer: compute the user-server matching probability."""
        # compatibility scores
        score = self.v(torch.tanh(self.W1(context) + self.W2(server_embs))).squeeze(-1)
        # servers outside the coverage area are masked to -inf
        score = score.masked_fill(~mask, -1e10)
        # softmax with temperature
        prob = F.softmax(score / self.temperature, dim=-1)
        return prob

    def forward(self, user_emb, server_embs, mask):
        """
        Inputs:
            user_emb: embedding of the current user [B, 1, H]
            server_embs: embeddings of all servers [B, M, H]
            mask: valid server mask [B, M] (True = inside the coverage area)
        Output:
            assignment probability [B, M]
        """
        context = self.glimpse(user_emb, server_embs)
        prob = self.pointer(context, server_embs, mask)
        return prob


class PointerAttention(nn.Module):
    """Pointer-only decoder of paper Section 4.4 (no glimpse).

        score_j = v^T * tanh(W1 * x_i + W2 * y_j)
        p_j     = softmax(score_j / tau), masked by coverage

    x_i is the current user embedding and y_j are the embeddings of all servers.
    """

    def __init__(self, hidden_dim, temperature=1.0):
        super(PointerAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def set_temperature(self, temperature):
        self.temperature = float(temperature)

    def forward(self, user_emb, server_embs, mask):
        # user_emb: [B, 1, H]; server_embs: [B, M, H]
        score = self.v(torch.tanh(self.W1(user_emb) + self.W2(server_embs))).squeeze(-1)
        # servers outside the coverage area are masked to -inf
        score = score.masked_fill(~mask, -1e10)
        return F.softmax(score / self.temperature, dim=-1)


class GlimpseOnlyAttention(nn.Module):
    """Glimpse-only ablation: the glimpse attention weights are used directly as the
    assignment probability (no pointer)."""

    def __init__(self, hidden_dim, temperature=1.0, glimpse_dim=256):
        super(GlimpseOnlyAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.temperature = temperature
        self.glimpse_dim = glimpse_dim
        self.W_q = nn.Linear(hidden_dim, glimpse_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, glimpse_dim, bias=False)

    def set_temperature(self, temperature):
        self.temperature = float(temperature)

    def forward(self, user_emb, server_embs, mask):
        # user_emb: [B, 1, H]; server_embs: [B, M, H]
        q = self.W_q(user_emb)                     # [B, 1, G]
        k = self.W_k(server_embs)                  # [B, M, G]
        score = torch.matmul(q, k.transpose(-2, -1)).squeeze(1) / (self.glimpse_dim ** 0.5)
        score = score.masked_fill(~mask, -1e10)
        return F.softmax(score / self.temperature, dim=-1)


class AttentionNet(nn.Module):
    def __init__(self, user_input_dim, server_input_dim, hidden_dim, device, server_embedding_type,
                 exploration_c=10, policy='sample', total_sec=100, user_encoder_type='linear',
                 decoder_type='pointer', gnn_layers=1):
        super(AttentionNet, self).__init__()
        # decoder hidden size
        self.hidden_dim = hidden_dim
        self.device = device
        self.total_sec = total_sec
        # Paper Section 4.2 uses a single linear user encoder; 'attention' keeps the
        # old MHA version for the ablation study
        if user_encoder_type == 'linear':
            self.user_encoder = nn.Linear(user_input_dim, hidden_dim).to(device)
        elif user_encoder_type == 'attention':
            self.user_encoder = UserEncoder(user_input_dim, hidden_dim).to(device)
        else:
            raise ValueError("user_encoder_type must be 'linear' or 'attention'")
        self.server_encoder = ServerEncoder(server_input_dim + 1, hidden_dim, server_embedding_type,
                                            gnn_layers=gnn_layers).to(device)

        # Paper Section 4.4 uses the pointer-only decoder as the main model; the other
        # decoders are kept for the ablation study
        if decoder_type == 'pointer':
            self.pointer = PointerAttention(hidden_dim, exploration_c).to(device)
        elif decoder_type in ('pointer_glimpse', 'glimpse'):
            self.pointer = Attention(hidden_dim, exploration_c).to(device)
        elif decoder_type == 'glimpse_only':
            self.pointer = GlimpseOnlyAttention(hidden_dim, exploration_c).to(device)
        else:
            raise ValueError("decoder_type must be 'pointer', 'pointer_glimpse' or 'glimpse_only'")
        self.policy = policy

    def set_temperature(self, temperature):
        self.pointer.set_temperature(temperature)

    def choose_server_id(self, mask, user, static_server_seq, tmp_server_capacity, server_active, graph=None):
        """
        Select the server for one user at one step.
        """
        server_seq = torch.cat((static_server_seq, tmp_server_capacity, server_active), dim=-1)
        server_encoder_outputs = self.server_encoder(server_seq, graph)

        # get a pointer distribution over the encoder outputs using attention
        # (batch_size, server_len)
        probs = self.pointer(user, server_encoder_outputs, mask)
        # (batch_size, server_len)

        if self.policy == 'sample':
            # (batch_size, 1)
            idx = torch.multinomial(probs, num_samples=1)
            prob = torch.gather(probs, dim=1, index=idx)
        elif self.policy == 'greedy':
            prob, idx = torch.topk(probs, k=1, dim=-1)
        else:
            raise NotImplementedError

        prob = prob.squeeze(1)
        idx = idx.squeeze(1)

        return prob, idx

    def forward(self, env: DynamicEUAEnv, user_input_seq_with_stay, server_input_seq, masks, graph=None,
                has_user_num_per_sec=None):
        user_input_seq = user_input_seq_with_stay[:, :, :-1]
        batch_size = user_input_seq.size(0)
        num_users = user_input_seq.size(1)
        server_len = server_input_seq.size(1)
        total_sec = self.total_sec

        # arrivals per second:
        #   [T]     the whole batch shares one arrival table (legacy / single sample)
        #   [B, T]  each sample has its own arrival table (required when batch > 1)
        if has_user_num_per_sec is None:
            counts = torch.as_tensor(env.get_user_num_per_sec_list(), dtype=torch.long, device=self.device)
        else:
            counts = torch.as_tensor(has_user_num_per_sec, dtype=torch.long, device=self.device)
        if counts.dim() == 1:
            counts = counts.unsqueeze(0).expand(batch_size, total_sec)
        counts = counts.reshape(batch_size, total_sec).contiguous()
        if not torch.equal(counts.sum(dim=1), torch.full((batch_size,), num_users,
                                                         dtype=torch.long, device=self.device)):
            raise ValueError("The arrival schedule and the user sequence disagree on the number of users.")

        # server assignment matrix (+1 so that index -1 can be stored)
        server_allocate_mat = torch.zeros(batch_size, server_len + 1, dtype=torch.long, device=self.device)

        # server information consists of three parts
        static_server_seq = server_input_seq[:, :, :2]
        tmp_server_capacity = server_input_seq[:, :, 2:].clone()

        user_encoder_outputs = self.user_encoder(user_input_seq)

        action_probs = []
        action_idx = []

        # user pointer and exit queue per sample
        pointers = torch.full((batch_size,), -1, dtype=torch.long, device=self.device)
        batch_range = torch.arange(batch_size, device=self.device)
        indicators = []

        # one priority queue per batch element: (exit time, user index, server index)
        exit_queue = env.get_exit_queue(batch_size)

        # loop over the seconds
        for current_time in range(total_sec):
            # release the users that leave before this second
            if current_time > 0:
                server_allocate_mat, tmp_server_capacity = env.release_users(current_time, user_input_seq_with_stay,
                                                                             server_allocate_mat, tmp_server_capacity,
                                                                             exit_queue)

            lengths = counts[:, current_time]
            max_user_len = int(lengths.max().item())
            if max_user_len == 0:
                continue

            # allocation of this second for every sample; positions without an arrival
            # remain -1
            user_allocate_list = -torch.ones(batch_size, max_user_len, dtype=torch.long, device=self.device)
            user_positions = torch.zeros(batch_size, max_user_len, 2, device=self.device)

            # assign users within this time step one by one; samples with fewer arrivals
            # are masked by active
            for user_i in range(max_user_len):
                active = user_i < lengths
                pointers = pointers + active.long()
                user_index = pointers.clamp(min=0, max=num_users - 1)

                mask = masks[batch_range, user_index]
                user_code = user_encoder_outputs[batch_range, user_index, :].unsqueeze(1)
                # choose the server based on the current user and all servers
                prob, idx = self.choose_server_id(mask, user_code, static_server_seq, tmp_server_capacity,
                                                  server_allocate_mat[:, :-1].unsqueeze(-1) > 0, graph)
                # samples without an arrival do not contribute to the log-prob (log 1 = 0)
                prob = torch.where(active, prob, torch.ones_like(prob))
                # record the chosen probability and index
                action_probs.append(prob)
                action_idx.append(idx)
                # update server capacity (only for active samples)
                tmp_server_capacity, idx = env.update_server_capacity(
                    idx, tmp_server_capacity, user_input_seq[batch_range, user_index, 2:], active)

                # actual allocation (idx becomes -1 if the capacity is insufficient)
                rows = batch_range[active]
                user_allocate_list[rows, user_i] = idx[active]
                user_positions[batch_range, user_i, :] = user_input_seq_with_stay[batch_range, user_index, :2]
                # increment the count of the chosen server in the allocation matrix
                # (-1 falls into the last (cloud) column)
                server_allocate_mat[batch_range, idx] += 1
                # record the exit time in the priority queue
                exit_time = current_time + user_input_seq_with_stay[batch_range, user_index, -1]
                exit_queue = env.push_exit_queue(exit_queue, exit_time, pointers, idx)

            # rewards of this second
            reward = env.calc_rewards(user_positions, user_allocate_list, lengths,
                                      server_allocate_mat > 0, server_len, server_input_seq.clone(), batch_size,
                                      tmp_server_capacity)
            # samples with no arrival in this second do not accumulate the reward
            # (consistent with skipping empty seconds in the old implementation)
            arrives = (lengths > 0).to(reward[0].dtype)
            reward = [r * arrives for r in reward]
            if len(indicators) == 0:
                indicators = reward
            else:
                indicators = [indicators[j] + reward[j] for j in range(len(indicators))]

        if len(indicators) == 0:
            raise ValueError("No user arrives in the whole episode; check the arrival schedule.")
        # average over the billing intervals
        indicators = [indicators[j] / total_sec for j in range(len(indicators))]

        action_probs = torch.stack(action_probs)
        action_idx = torch.stack(action_idx, dim=-1)

        return -env.get_reward(*indicators[:4]), action_probs, action_idx, indicators
