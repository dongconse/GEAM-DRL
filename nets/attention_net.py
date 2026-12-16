import torch
import torch.nn as nn
import torch.nn.functional as F
from my_env.deua_env import DynamicEUAEnv


class GNN(nn.Module):
    """单层 MGDN：全连接服务器图上的加权 mean 聚合（论文 Eq. 4-6）。

    y_j = W_e · concat(e_j, h_N(j)),  h_N(j) = Σ_k ew_jk·e_k / Σ_k ew_jk
    其中 ew_jk = 1/(dis_jk+1)，且不含自环。
    输入 features: [B, M, in_dim]；g: [M, M] 行归一化边权。
    这里用稠密矩阵乘实现，天然支持 batch，不依赖 DGL。
    """

    def __init__(self, in_dim, hidden_dim, n_layers=1):
        super(GNN, self).__init__()
        self.n_layers = n_layers
        # first layer keeps the original parameter name `linear`, so 1-layer checkpoints
        # remain loadable after adding the depth ablation.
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
        input_dim,      # 用户特征维度
        hidden_dim=256, # 嵌入维度
        num_layers=3,   # 自注意力层数L
        num_heads=8,     # 注意力头数
        ff_dim=512       # 前馈网络维度
    ):
        super(UserEncoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        # 初始嵌入层
        self.embedding = nn.Linear(input_dim, hidden_dim)

        # 多层自注意力+前馈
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

        # 特征增强层（FEL）
        self.fel = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 自适应特征融合层（AFFL）
        self.aff_weights = nn.Parameter(torch.ones(num_layers) / num_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # 特征组合层（FCL）
        self.fcl = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, user_features):
        """
        user_features: [batch, num_users, input_dim]
        return: [batch, num_users, hidden_dim]
        """
        # 初始嵌入
        x = self.embedding(user_features)  # [B, N, H]

        # 多层自注意力 + 前馈
        layer_outputs = []
        for attn, ffn in zip(self.attn_layers, self.ffn_layers):
            # 自注意力（need_weights=False 走内存高效/FlashAttention 路径，降低大 batch 显存）
            attn_out, _ = attn(x, x, x, need_weights=False)
            x = x + attn_out  # 残差
            x = F.layer_norm(x, normalized_shape=[self.hidden_dim])

            # 前馈
            ffn_out = ffn(x)
            x = x + ffn_out  # 残差
            x = F.layer_norm(x, normalized_shape=[self.hidden_dim])

            layer_outputs.append(x)

        # 特征增强层（FEL）
        fel_out = self.fel(x)

        # 自适应特征融合（AFFL）
        aff_out = sum(w * self.layer_norm(out) for w, out in zip(self.aff_weights, layer_outputs))

        # 特征组合层（FCL）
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

        # Glimpse 模块（生成上下文向量）
        self.W_q = nn.Linear(hidden_dim, glimpse_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, glimpse_dim, bias=False)
        self.W_v = nn.Linear(hidden_dim, glimpse_dim, bias=False)

        # Pointer 模块（计算匹配分数）
        self.W1 = nn.Linear(glimpse_dim, hidden_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def set_temperature(self, temperature):
        """τ：softmax(score/τ)。τ 越小策略越尖锐。"""
        self.temperature = float(temperature)

    def glimpse(self, user_emb, server_embs):
        """Glimpse：生成用户上下文向量"""
        q = self.W_q(user_emb)          # [B, 1, G]
        k = self.W_k(server_embs)      # [B, M, G]
        v = self.W_v(server_embs)      # [B, M, G]

        attn_score = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.glimpse_dim, dtype=torch.float32))
        attn_weight = F.softmax(attn_score, dim=-1)
        context = torch.matmul(attn_weight, v)  # [B, 1, G]
        return context

    def pointer(self, context, server_embs, mask):
        """Pointer：计算用户-服务器匹配概率"""
        # 计算兼容性分数
        score = self.v(torch.tanh(self.W1(context) + self.W2(server_embs))).squeeze(-1)
        # 掩码：超出覆盖范围的服务器设为 -inf
        score = score.masked_fill(~mask, -1e10)
        # 带温度的 softmax
        prob = F.softmax(score / self.temperature, dim=-1)
        return prob

    def forward(self, user_emb, server_embs, mask):
        """
        输入：
            user_emb: 当前用户嵌入 [B, 1, H]
            server_embs: 所有服务器嵌入 [B, M, H]
            mask: 有效服务器掩码 [B, M]（True=在覆盖范围内）
        输出：
            分配概率 [B, M]
        """
        context = self.glimpse(user_emb, server_embs)
        prob = self.pointer(context, server_embs, mask)
        return prob


class PointerAttention(nn.Module):
    """论文 §4.4 的 pointer-only 解码器（不使用 glimpse）。

        score_j = v^T · tanh(W1 · x_i + W2 · y_j)
        p_j     = softmax(score_j / tau),  masked by coverage

    x_i 是当前用户 embedding，y_j 是所有服务器 embedding。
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
        # user_emb: [B, 1, H]；server_embs: [B, M, H]
        score = self.v(torch.tanh(self.W1(user_emb) + self.W2(server_embs))).squeeze(-1)
        # 超出覆盖范围的服务器设为 -inf
        score = score.masked_fill(~mask, -1e10)
        return F.softmax(score / self.temperature, dim=-1)


class GlimpseOnlyAttention(nn.Module):
    """Glimpse-only 消融：直接用 glimpse 注意力权重作为分配概率（无 pointer）。"""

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
        # user_emb: [B, 1, H]；server_embs: [B, M, H]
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
        # 论文 §4.2 使用单层线性用户编码器；'attention' 保留旧的 MHA 版本用于消融
        if user_encoder_type == 'linear':
            self.user_encoder = nn.Linear(user_input_dim, hidden_dim).to(device)
        elif user_encoder_type == 'attention':
            self.user_encoder = UserEncoder(user_input_dim, hidden_dim).to(device)
        else:
            raise ValueError("user_encoder_type must be 'linear' or 'attention'")
        self.server_encoder = ServerEncoder(server_input_dim + 1, hidden_dim, server_embedding_type,
                                            gnn_layers=gnn_layers).to(device)

        # 论文 §4.4 主模型是 pointer-only；其余用于 Table 5 消融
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
        每一步根据用户和所有服务器，输出要选择的服务器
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

        # 每秒到达人数：
        #   [T]    整批共用同一条到达表（兼容旧调用 / 单样本）
        #   [B, T] 每个样本自己的到达表（batch>1 时必须使用）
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

        # 记录真实分配情况
        # 服务器分配矩阵，加一是为了给index为-1的来赋值
        server_allocate_mat = torch.zeros(batch_size, server_len + 1, dtype=torch.long, device=self.device)

        # 服务器信息由三部分组成
        static_server_seq = server_input_seq[:, :, :2]
        tmp_server_capacity = server_input_seq[:, :, 2:].clone()

        user_encoder_outputs = self.user_encoder(user_input_seq)

        action_probs = []
        action_idx = []

        # 每个样本维护自己的用户指针和退出队列
        pointers = torch.full((batch_size,), -1, dtype=torch.long, device=self.device)
        batch_range = torch.arange(batch_size, device=self.device)
        indicators = []

        # 每个 batch 元素一个优先队列，元素是 (退出时间, 用户索引, 服务器索引)
        exit_queue = env.get_exit_queue(batch_size)

        # 以总秒数作为循环
        for current_time in range(total_sec):
            # 在进入这一秒之前，先把这一秒要退出的用户减掉
            if current_time > 0:
                server_allocate_mat, tmp_server_capacity = env.release_users(current_time, user_input_seq_with_stay,
                                                                             server_allocate_mat, tmp_server_capacity,
                                                                             exit_queue)

            lengths = counts[:, current_time]
            max_user_len = int(lengths.max().item())
            if max_user_len == 0:
                continue

            # 记录这一秒内每个样本的分配情况；未到达的位置保持 -1
            user_allocate_list = -torch.ones(batch_size, max_user_len, dtype=torch.long, device=self.device)
            user_positions = torch.zeros(batch_size, max_user_len, 2, device=self.device)

            # 本时间步内逐用户分配；各样本到达人数不同，用 active 掩掉已经分配完的样本
            for user_i in range(max_user_len):
                active = user_i < lengths
                pointers = pointers + active.long()
                user_index = pointers.clamp(min=0, max=num_users - 1)

                mask = masks[batch_range, user_index]
                user_code = user_encoder_outputs[batch_range, user_index, :].unsqueeze(1)
                # 根据当前用户和所有服务器，输出要选择的服务器
                prob, idx = self.choose_server_id(mask, user_code, static_server_seq, tmp_server_capacity,
                                                  server_allocate_mat[:, :-1].unsqueeze(-1) > 0, graph)
                # 没有用户到达的样本不参与 log-prob（log 1 = 0）
                prob = torch.where(active, prob, torch.ones_like(prob))
                # 记录选择的概率和索引
                action_probs.append(prob)
                action_idx.append(idx)
                # 更新服务器容量（只对 active 样本生效）
                tmp_server_capacity, idx = env.update_server_capacity(
                    idx, tmp_server_capacity, user_input_seq[batch_range, user_index, 2:], active)

                # 真实分配情况（如果容量不够，idx会更新成-1）
                rows = batch_range[active]
                user_allocate_list[rows, user_i] = idx[active]
                user_positions[batch_range, user_i, :] = user_input_seq_with_stay[batch_range, user_index, :2]
                # 给分配了的服务器在服务器分配矩阵中加一（-1 落到最后一列云端占位）
                server_allocate_mat[batch_range, idx] += 1
                # 记录该用户退出的时间，放到优先队列里
                exit_time = current_time + user_input_seq_with_stay[batch_range, user_index, -1]
                exit_queue = env.push_exit_queue(exit_queue, exit_time, pointers, idx)

            # 一秒内的用户分配完毕，计算这一秒的奖励
            reward = env.calc_rewards(user_positions, user_allocate_list, lengths,
                                      server_allocate_mat > 0, server_len, server_input_seq.clone(), batch_size,
                                      tmp_server_capacity)
            # 这一秒没有用户到达的样本不累计奖励（与旧实现“跳过空秒”一致）
            arrives = (lengths > 0).to(reward[0].dtype)
            reward = [r * arrives for r in reward]
            if len(indicators) == 0:
                indicators = reward
            else:
                indicators = [indicators[j] + reward[j] for j in range(len(indicators))]

        if len(indicators) == 0:
            raise ValueError("No user arrives in the whole episode; check the arrival schedule.")
        # 计算总奖励
        indicators = [indicators[j] / total_sec for j in range(len(indicators))]

        action_probs = torch.stack(action_probs)
        action_idx = torch.stack(action_idx, dim=-1)

        return -env.get_reward(*indicators[:4]), action_probs, action_idx, indicators
