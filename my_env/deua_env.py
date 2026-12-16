import numpy as np
import torch

from util.utils import PriorityQueue


def can_allocate(workload: torch.Tensor, capacity: torch.Tensor):
    """Check whether the workload fits into the remaining capacity.

    :param workload: (batch, 4)
    :param capacity: (batch, 4)
    :return: (batch,) bool tensor
    """
    # (batch, 4)
    bools = capacity >= workload
    # (batch,) bool values
    return torch.all(bools, dim=1)


class DynamicEUAEnv:

    def __init__(self, user_num_per_sec, total_sec, capacity_reward_rate, user_stay_batch_same):
        self.user_num_per_sec = user_num_per_sec
        self.total_sec = total_sec
        self.capacity_reward_rate = capacity_reward_rate
        self.user_stay_batch_same = user_stay_batch_same

    def get_exit_queue(self, batch_size):
        # return one priority queue when all samples of the batch share the same timing
        if self.user_stay_batch_same:
            return PriorityQueue()
        else:
            return [PriorityQueue() for _ in range(batch_size)]

    def push_exit_queue(self, exit_queue, exit_time, i, idx):
        # i is the user's index in its own sample: int or (batch,) tensor
        if self.user_stay_batch_same:
            # all samples share the same timing, push directly
            user_idx = int(i[0].item()) if torch.is_tensor(i) else int(i)
            exit_queue.push((exit_time[0].item(), user_idx, idx))
        else:
            # Only two GPU->CPU synchronizations per batch instead of two .item() per
            # sample; otherwise batch=32 means 64 syncs per step and tens of thousands
            # over 1000 steps.
            exit_times = exit_time.detach().cpu().tolist()
            server_ids = idx.detach().cpu().tolist()
            user_indices = i.tolist() if torch.is_tensor(i) else [int(i)] * len(server_ids)
            for j, (t, server_id) in enumerate(zip(exit_times, server_ids)):
                # push unless the assigned server is -1 (cloud / unallocated)
                if server_id != -1:
                    exit_queue[j].push((t, user_indices[j], server_id))
        return exit_queue

    def release_users(self, current_time, user_input_seq_with_stay,
                      server_allocate_mat, tmp_server_capacity, exit_queue):
        batch_size = user_input_seq_with_stay.size(0)
        if self.user_stay_batch_same:
            batch_range = torch.arange(batch_size)
            # all samples share the same timing, handle directly
            while not exit_queue.is_empty() and exit_queue.top()[0] <= current_time:
                _, user_idx, server_idx = exit_queue.pop()
                # decrement the server allocation matrix
                server_allocate_mat[batch_range, server_idx] -= 1
                # the last column of server_allocate_mat is the cloud placeholder
                # restore server capacity
                tmp_server_capacity = torch.cat(
                    (tmp_server_capacity, torch.zeros(batch_size, 1, 4, device=tmp_server_capacity.device)), dim=1)
                tmp_server_capacity[batch_range, server_idx] += user_input_seq_with_stay[batch_range, user_idx, 2:-1]
                tmp_server_capacity = tmp_server_capacity[:, :-1]
        else:
            for j in range(batch_size):
                while not exit_queue[j].is_empty() and exit_queue[j].top()[0] <= current_time:
                    _, user_idx, server_idx = exit_queue[j].pop()
                    # decrement the server allocation matrix
                    server_allocate_mat[j, server_idx] -= 1
                    # the last column of server_allocate_mat is the cloud placeholder
                    # restore server capacity
                    tmp_server_capacity[j, server_idx] += user_input_seq_with_stay[j, user_idx, 2:-1]
        return server_allocate_mat, tmp_server_capacity

    def get_user_num_per_sec_list(self):
        # Randomly assign user_num users to total_sec time slots using a uniform
        # distribution. The schedule is shared within a batch to save computation.
        user_time_periods = np.random.randint(0, self.total_sec, self.total_sec * self.user_num_per_sec)
        # count the number of users in each time slot
        user_num_per_sec = np.bincount(user_time_periods, minlength=self.total_sec)
        return user_num_per_sec

    @staticmethod
    def update_server_capacity(server_id, tmp_server_capacity, user_workload, active=None):
        batch_size = server_id.size(0)
        # gather the servers selected by all users of the batch
        index_tensor = server_id.unsqueeze(-1).unsqueeze(-1).expand(batch_size, 1, 4)  # 4 resource dimensions
        j_th_server_capacity = torch.gather(tmp_server_capacity, dim=1, index=index_tensor).squeeze(1)
        # (batch_size,) bool tensor
        can_be_allocated = can_allocate(user_workload, j_th_server_capacity)
        # do not deduct capacity for samples without an arrival at this step
        if active is not None:
            can_be_allocated = can_be_allocated & active.to(device=can_be_allocated.device, dtype=torch.bool)
        # no deduction if the allocation is infeasible
        mask = can_be_allocated.unsqueeze(-1).expand(batch_size, 4)
        # map batch index to server_id when indexing
        batch_range = torch.arange(batch_size)
        # subtract the workload from the selected servers
        tmp_server_capacity[batch_range, server_id] -= user_workload * mask
        # record the allocation: keep server_id if feasible, otherwise -1
        server_id = torch.where(can_be_allocated, server_id, torch.full_like(server_id, -1))
        return tmp_server_capacity, server_id

    @staticmethod
    def calc_user_experience_by_distance(distance):
        return 1 + 1 / ((distance + 1) ** 2)

    def calc_rewards(self, current_user_positions, user_allocate_list, user_len, server_allocate_mat, server_len,
                     original_servers, batch_size, tmp_server_capacity):
        # user_allocate_list is (batch_size, n_max), where n_max is the maximum number
        # of arrivals in the batch at this time step. Samples may have different arrival
        # counts, so padded positions are masked by valid_user.
        if torch.is_tensor(user_len):
            lengths = user_len.to(device=user_allocate_list.device, dtype=torch.long)
            if lengths.dim() == 0:
                lengths = lengths.expand(batch_size)
        else:
            lengths = torch.full((batch_size,), int(user_len), dtype=torch.long,
                                 device=user_allocate_list.device)
        n_max = user_allocate_list.size(1)
        valid_user = torch.arange(n_max, device=user_allocate_list.device).unsqueeze(0) \
            < lengths.unsqueeze(1)
        allocated = (user_allocate_list != -1) & valid_user
        # number of allocated users (not -1), per batch element
        user_allocate_num = torch.sum(allocated, dim=1)
        user_allocated_props = user_allocate_num.float() / lengths.clamp_min(1).float()
        # server usage ratio
        server_used_num = torch.sum(server_allocate_mat[:, :-1], dim=1)
        server_used_props = server_used_num.float() / server_len
        # server leasing cost
        # cost = sum of the costs of all active servers,
        # and each server's cost is the sum of its resources
        server_allocated_flag = server_allocate_mat[:, :-1].unsqueeze(-1).expand(batch_size, server_len, 4)
        # (batch_size, server_len, 4)
        original_servers_capacity = original_servers[:, :, 2:]
        used_original_server = original_servers_capacity.masked_fill(~server_allocated_flag.bool(), value=0)
        cost = self.calc_cost(used_original_server)

        # user experience: distance between each user and its assigned server
        original_servers_position = original_servers[:, :, :2]  # (batch_size, server_len, 2)
        # append a cloud placeholder at index -1 with coordinates (0, 0); it is not used
        original_servers_position = torch.cat((original_servers_position,
                                               torch.zeros(batch_size, 1, 2, device=original_servers.device)), dim=1)
        # mask out users assigned to -1 (cloud) so that they do not contribute
        mask = allocated
        current_user_positions = current_user_positions.masked_fill(~mask.view(batch_size, -1, 1).repeat(1, 1, 2),
                                                                    torch.inf)
        # get the server coordinates of the servers assigned to each user
        # convert negative indices: -1 -> num_servers
        user_allocate_list = user_allocate_list.remainder(server_len + 1)
        # (batch_size, user_len, 2)
        user_allocated_server_position = torch.gather(original_servers_position, 1,
                                                      user_allocate_list.view(batch_size, -1, 1).repeat(1, 1, 2))
        # (batch_size, user_len, 2)
        distances = torch.norm(current_user_positions - user_allocated_server_position, dim=2)
        experience = self.calc_user_experience_by_distance(distances)
        experience[~mask] = 0

        # use the actual number of arrivals of each sample as the denominator
        # (padding would lower the mean)
        user_experience = experience.sum(dim=1) / lengths.clamp_min(1).float()

        # resource utilization of the used servers
        # (batch_size, server_len, 4)
        servers_remain_capacity = tmp_server_capacity.masked_fill(~server_allocated_flag.bool(), value=0)
        # sum over servers for each resource dimension -> (batch_size, 4)
        sum_all_capacity = torch.sum(used_original_server, dim=1)
        sum_remain_capacity = torch.sum(servers_remain_capacity, dim=1)
        # resource utilization per dimension.
        # If no user is successfully assigned to an edge server in this slot,
        # sum_all_capacity is 0 and the division produces NaN, which would contaminate
        # all parameters through backpropagation. In that case the remaining ratio is
        # set to 1 (utilization 0) instead of 0/eps (which would be utilization 1).
        has_capacity = sum_all_capacity > 0
        denominator = torch.where(has_capacity, sum_all_capacity, torch.ones_like(sum_all_capacity))
        every_capacity_remain_props = torch.div(sum_remain_capacity, denominator)
        every_capacity_remain_props = torch.where(has_capacity, every_capacity_remain_props,
                                                  torch.ones_like(every_capacity_remain_props))
        mean_capacity_remain_props = torch.mean(every_capacity_remain_props, dim=1)
        capacity_used_props = torch.clamp(1 - mean_capacity_remain_props, 0.0, 1.0)
        return user_allocated_props, cost, capacity_used_props, user_experience, server_used_props

    def get_reward(self, user_allocated_props, server_used_props, capacity_used_props, user_experience):
        return (1 - self.capacity_reward_rate) * user_experience + self.capacity_reward_rate * capacity_used_props

    @staticmethod
    def calc_cost(used_original_server):
        # server leasing cost = sum of the costs of all active servers,
        # where each server's cost is the sum of its resources
        # (batch_size, server_len)
        every_server_cost = torch.sum(used_original_server, dim=2) / 100
        # (batch_size)
        all_server_cost = torch.sum(every_server_cost, dim=1)
        return all_server_cost
