import torch
import torch.nn as nn
import math

class PhaseConfidenceGating(nn.Module):
    """
    将连续积分的相位 \theta 转换为三个关键帧 (prev, curr, next) 的置信度权重。
    使用平滑的余弦窗口 (Hanning-like) 来确保物理意义上的非负、平滑过渡，并且和为1。
    """
    def __init__(self):
        super().__init__()

    def forward(self, theta):
        """
        :param theta: Tensor of shape (B, 1), 累积相位，通常在 [-1, 2] 范围内浮动
                      -1 对应 prev
                       0 对应 curr
                       1 对应 next
        :return: c_prev, c_curr, c_next, shape are all (B, 1)
        """
        # 使用周期为 2 的平滑激活 (距离超过 1 时权重为 0)
        # c(d) = 0.5 * (1 + cos(pi * d)) if |d| <= 1 else 0
        def calc_c(target_theta):
            d = torch.clamp(theta - target_theta, -1.0, 1.0)
            return 0.5 * (1.0 + torch.cos(math.pi * d))

        c_prev = calc_c(-1.0)
        c_curr = calc_c(0.0)
        c_next = calc_c(1.0)

        # 归一化以防止在边界处出现不稳定性 (可选，主要为了严格和为1)
        total_c = c_prev + c_curr + c_next + 1e-6
        return c_prev / total_c, c_curr / total_c, c_next / total_c


class SpatialPopulationCoding(nn.Module):
    """
    群体编码 (Population Coding)：
    将低维坐标 (x, y) 映射到高维网格中，模拟海马体的位置细胞 (Place Cells)。
    满足极其低廉的计算成本，无需复杂的网络。
    """
    def __init__(self, grid_size=10, min_val=-200, max_val=200, sigma=40.0):
        """
        :param grid_size: 分辨率 (默认10x10=100维的特征)
        """
        super().__init__()
        self.grid_size = grid_size
        self.min_val = min_val
        self.max_val = max_val
        self.sigma = sigma
        self.out_channels = grid_size * grid_size
        
        # 在物理空间中生成感受野中心 [grid_size, grid_size, 2]
        steps = torch.linspace(min_val, max_val, grid_size)
        grid_y, grid_x = torch.meshgrid(steps, steps, indexing='ij')
        centers = torch.stack([grid_x, grid_y], dim=-1).view(-1, 2)  # [100, 2]
        
        # 注册为无需梯度的 buffer
        self.register_buffer('centers', centers)

    def forward(self, pos):
        """
        :param pos: (B, 2) 当前预测的物理坐标
        :return: (B, grid_size * grid_size) 的高维群体激活
        """
        # pos: [B, 1, 2]
        pos_expanded = pos.unsqueeze(1)
        # centers: [1, N, 2]
        centers_expanded = self.centers.unsqueeze(0)
        
        # 计算高斯响应 exp(-||P - C||^2 / (2 * sigma^2))
        dist_sq = torch.sum((pos_expanded - centers_expanded) ** 2, dim=-1) # [B, N]
        activity = torch.exp(-dist_sq / (2 * self.sigma ** 2))
        return activity


class DualStreamQueryGenerator(nn.Module):
    """
    双流 Query 融合模块 (Dual-Stream Attention):
    管理自下而上的 Trial Map (Q_env) 和 自上而下的动态期望 (Q_int)。
    """
    def __init__(self, ae_out_channels, int_out_channels, query_dim):
        super().__init__()
        # TODO: 这里可以是 repVGG 或简单的 Linear
        # 注意我们在代码规范中，突触间使用单层 Linear (符合 AC 约束)
        self.linear_env = nn.Linear(ae_out_channels, query_dim, bias=False)
        self.linear_int = nn.Linear(int_out_channels, query_dim, bias=False)

    def forward(self, ae_features, e_int):
        """
        :param ae_features: (B, ae_out_channels) 从 Trial_map_AE 输出的稳态特征
        :param e_int: (B, int_out_channels) 置信度调制后的群体编码预期特征
        :return: (B, query_dim) 最终相加的 Query
        """
        q_env = self.linear_env(ae_features)
        q_int = self.linear_int(e_int)
        
        # 零额外 MAC 操作的点对点加法融合双流
        q_total = q_env + q_int
        return q_total, q_env, q_int
