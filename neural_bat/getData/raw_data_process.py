from torch.utils.data import Dataset, DataLoader, Subset


import os


import torch


import math


import numpy as np


import h5py


from scipy.signal import convolve2d


from urllib.error import URLError


import matplotlib.pyplot as plt


import matplotlib.patches as patches


import matplotlib.gridspec as gridspec


import stork


import logging


from scipy import signal


import hydra


from omegaconf import DictConfig


from hydra.utils import to_absolute_path


from pathlib import Path


import torch.nn.functional as F


import copy


logger = logging.getLogger(__name__)


FEEDBACK_FUTURE_POSITION_KEY = "position_feedback_target"


FEEDBACK_FUTURE_VELOCITY_KEY = "velocity_feedback_target"


FeedBack_MODEL_OLDVersion =False


def _as_future_index_tensor(indices, device=None):
    return torch.as_tensor(indices, dtype=torch.long, device=device)


def build_same_trial_future_indices(total_len, horizon, time_segments=None, end_inclusive=False):
    """Build per-time future indices without crossing trial boundaries.

    The returned index has length ``total_len``. For each timestep t it points to
    min(t + horizon, trial_end - 1). If ``time_segments`` is omitted, the whole
    sequence is treated as one continuous segment.
    """
    total_len = int(total_len)
    horizon = max(0, int(horizon or 0))
    if total_len <= 0:
        return torch.empty(0, dtype=torch.long)

    future_idx = torch.arange(total_len, dtype=torch.long)
    if horizon == 0:
        return future_idx

    if time_segments is None:
        future_idx = torch.clamp(future_idx + horizon, max=total_len - 1)
        return future_idx

    segments = np.asarray(time_segments, dtype=int).reshape(-1, 2)
    covered = torch.zeros(total_len, dtype=torch.bool)
    for start, end in segments:
        start = max(0, int(start))
        end = int(end) + (1 if end_inclusive else 0)
        end = min(total_len, end)
        if end <= start:
            continue
        current = torch.arange(start, end, dtype=torch.long)
        future_idx[start:end] = torch.clamp(current + horizon, max=end - 1)
        covered[start:end] = True

    if not covered.all():
        # Keep uncovered inactive gaps local instead of leaking across segments.
        uncovered = (~covered).nonzero(as_tuple=False).flatten()
        future_idx[uncovered] = uncovered
    return future_idx


def add_feedback_future_targets(
    labels,
    horizon,
    time_segments=None,
    end_inclusive=False,
    position_key="position",
    velocity_key="velocity",
    position_target_key=FEEDBACK_FUTURE_POSITION_KEY,
    velocity_target_key=FEEDBACK_FUTURE_VELOCITY_KEY,
):
    """Add future feedback targets to a continuous label dict before windowing.

    The original ``position`` / ``velocity`` labels are left untouched so the
    feedback encoder can still receive the current cursor history as input.
    """
    horizon = max(0, int(horizon or 0))
    if horizon <= 0 or not isinstance(labels, dict) or position_key not in labels:
        return labels

    position = labels[position_key]
    position_tensor = position if isinstance(position, torch.Tensor) else torch.as_tensor(position)
    total_len = int(position_tensor.shape[0])
    future_idx_cpu = build_same_trial_future_indices(
        total_len,
        horizon,
        time_segments=time_segments,
        end_inclusive=end_inclusive,
    )
    future_idx = _as_future_index_tensor(
        future_idx_cpu,
        device=position_tensor.device,
    )

    labels[position_target_key] = position_tensor.index_select(0, future_idx)
    segment_count = 1 if time_segments is None else len(np.asarray(time_segments).reshape(-1, 2))
    logger.info(
        "trial_map_feedback_future_horizon=%d enabled: added %s"
        " before windowing (total_len=%d, segments=%d, end_inclusive=%s)",
        horizon,
        position_target_key,
        total_len,
        segment_count,
        end_inclusive,
    )
    if velocity_key in labels:
        velocity = labels[velocity_key]
        velocity_tensor = velocity if isinstance(velocity, torch.Tensor) else torch.as_tensor(velocity)
        velocity_idx = future_idx.to(device=velocity_tensor.device)
        labels[velocity_target_key] = velocity_tensor.index_select(0, velocity_idx)
        logger.info(
            "trial_map_feedback_future_horizon=%d enabled: added %s"
            " before windowing",
            horizon,
            velocity_target_key,
        )
    return labels


class MultiTaskDataset(Dataset):
    def __init__(self, input, labels, derive_v2_aux=False):
        """
        Args:
            input: Tensor, shape=(N, input_dim)
            labels: List[Dict], length=N.
                    例如: [{'velocity': tensor(...), 'position': tensor(...)}, ...]
            derive_v2_aux: 是否在 __getitem__ 中从 position 推导
                           position_prev / position_next / delta_theta。
                           仅 V2 预测编码模型需要，默认关闭。
        """
        self.input = input
        self.labels = labels
        self.derive_v2_aux = derive_v2_aux

        return

    def __len__(self):
        return len(self.input)

    @staticmethod
    def _derive_v2_aux_labels(y, eps=0.1 * math.sqrt(2)):
        """从 position 标签推导预测编码 V2 所需的辅助标签。

        当 labels 中存在 "position" 时，(T, 2) 时间序列上每个 timestep
        内生生成 position_prev / position_next / delta_theta 的真值。
        这些辅助标签已与 position 保持相同的 z-score 归一化，delta_theta 为弧度。

        eps: 速度阈值，帧间位移 ||(dx, dy)|| < eps 时 d_theta 置零，
             避免低速噪声导致 atan2 角度剧烈抖动。
        """
        pos = y["position"]  # [T, 2]
        if isinstance(pos, torch.Tensor):
            T = pos.shape[0]
            p_prev = torch.roll(pos, shifts=4, dims=0)
            p_prev[0] = pos[0]
            p_next = torch.roll(pos, shifts=-4, dims=0)
            p_next[-1] = pos[-1]

            dx = p_next[:, 0] - pos[:, 0]
            dy = p_next[:, 1] - pos[:, 1]
            displacement = torch.sqrt(dx ** 2 + dy ** 2)  # [T]
            theta = torch.atan2(dy, dx)
            d_theta = torch.diff(theta, dim=0, prepend=theta[:1])
            d_theta = (d_theta + math.pi) % (2 * math.pi) - math.pi
            d_theta[displacement < eps] = 0.0

            y["position_prev"] = p_prev
            y["position_next"] = p_next
            y["delta_theta"] = d_theta.unsqueeze(-1)  # [T, 1]
        return y

    def __getitem__(self, idx):
        x = self.input[idx]  # 获取第 idx 个输入样本
        y = self.labels[idx]  # 获取第 idx 个标签字典
        if isinstance(x, dict) and (
            (
                hasattr(self, "pos_mean")
                and hasattr(self, "pos_std")
                and self.pos_mean is not None
                and self.pos_std is not None
            )
            or (
                hasattr(self, "velocity_mean")
                and hasattr(self, "velocity_std")
                and self.velocity_mean is not None
                and self.velocity_std is not None
            )
        ):
            x = x.copy()
            if (
                getattr(self, "pos_mean", None) is not None
                and getattr(self, "pos_std", None) is not None
            ):
                x["pos_mean"] = torch.as_tensor(self.pos_mean, dtype=torch.float32).clone()
                x["pos_std"] = torch.as_tensor(self.pos_std, dtype=torch.float32).clone()
                x["pos_shift"] = torch.as_tensor(
                    getattr(self, "pos_shift", (0, 0)),  # 默认不加 shift；(0,35) 偏移仅 MAZE 显式设置
                    dtype=torch.float32,
                ).clone()
            if (
                getattr(self, "velocity_mean", None) is not None
                and getattr(self, "velocity_std", None) is not None
            ):
                x["velocity_mean"] = torch.as_tensor(
                    self.velocity_mean, dtype=torch.float32
                ).clone()
                x["velocity_std"] = torch.as_tensor(
                    self.velocity_std, dtype=torch.float32
                ).clone()
        if self.derive_v2_aux and isinstance(y, dict) and "position" in y:
            y = self._derive_v2_aux_labels(y.copy())
        return x, y

        # # 每次获取数据时，创建一个字典副本来避免修改原始数据
        # x_out = x.copy()
        #
        # # 动态应用 Barrier/Target 抹零增强
        # if self.augment_Flag_Barrier_Target_Mask:
        #     # 例如：有 50% 的概率执行此增强
        #     import random
        #     if random.random() < 0.5:
        #         x_out["barrier_pos"] = torch.zeros_like(x_out["barrier_pos"])
        #         x_out["target_pos"] = torch.zeros_like(x_out["target_pos"])
        #
        # return x_out, y

    def plot_sample(self, idx, y_offset=35):
        """
        可视化第 idx 个样本的障碍物(Barrier)、目标(Target)以及轨迹(Position)。
        依赖本文件中已经存在的 get_show_trial_map 函数。
        """
        import torch
        import copy

        x, y = self[idx]
        barrier_pos = x.get("barrier_pos", None)
        target_pos = x.get("target_pos", None)
        position = y.get("position", None)

        if barrier_pos is None or target_pos is None:
            print(f"Sample {idx} lacks 'barrier_pos' or 'target_pos' in input.")
            return

        if position is None:
            print(f"Sample {idx} lacks 'position' in labels. Plotting environment only.")
            position = torch.zeros((0, 2))

        barrier_to_plot = barrier_pos.clone() if isinstance(barrier_pos, torch.Tensor) else copy.deepcopy(barrier_pos)
        target_to_plot = target_pos.clone() if isinstance(target_pos, torch.Tensor) else copy.deepcopy(target_pos)
        pos_to_plot = position.clone() if isinstance(position, torch.Tensor) else copy.deepcopy(position)

        if hasattr(self, 'pos_mean') and hasattr(self, 'pos_std'):
            device = barrier_to_plot.device if isinstance(barrier_to_plot, torch.Tensor) else torch.device('cpu')
            mean = torch.tensor(self.pos_mean, device=device)
            std = torch.tensor(self.pos_std, device=device)

            if mean.dim() == 1 and mean.shape[0] >= 2:
                mean_x, mean_y = mean[0], mean[1]
                std_x, std_y = std[0], std[1]
            else:
                mean_x, mean_y = mean, mean
                std_x, std_y = std, std

            # # 逆归一化 barrier [N, 4] 或 [T, N, 4] -> cx, cy, half_w, half_h
            # if isinstance(barrier_to_plot, torch.Tensor):
            #     valid_mask_b = (barrier_to_plot.abs().sum(dim=-1, keepdim=True) > 0)
            #     barrier_to_plot[..., 0] = barrier_to_plot[..., 0] * std_x + mean_x
            #     barrier_to_plot[..., 1] = barrier_to_plot[..., 1] * std_y + mean_y
            #     barrier_to_plot[..., 2] = barrier_to_plot[..., 2] * std_x
            #     barrier_to_plot[..., 3] = barrier_to_plot[..., 3] * std_y
            #     barrier_to_plot = barrier_to_plot * valid_mask_b.float()
            #
            # # 逆归一化 target [M, 2] 或 [T, M, 2]
            # if isinstance(target_to_plot, torch.Tensor):
            #     valid_mask_t = (target_to_plot.abs().sum(dim=-1, keepdim=True) > 0)
            #     target_to_plot[..., 0] = target_to_plot[..., 0] * std_x + mean_x
            #     target_to_plot[..., 1] = target_to_plot[..., 1] * std_y + mean_y
            #     target_to_plot = target_to_plot * valid_mask_t.float()

            # 逆归一化 position [T, 2]
            if isinstance(pos_to_plot, torch.Tensor) and pos_to_plot.numel() > 0:
                pos_to_plot[..., 0] = pos_to_plot[..., 0] * std_x + mean_x
                pos_to_plot[..., 1] = pos_to_plot[..., 1] * std_y + mean_y + y_offset

        # 由于绘图函数期望的是2D的坐标点集，如果输入包含时间维度（3D），则取第一帧环境数据
        if isinstance(barrier_to_plot, torch.Tensor) and barrier_to_plot.ndim == 3:
            barrier_to_plot = barrier_to_plot[0]
        if isinstance(target_to_plot, torch.Tensor) and target_to_plot.ndim == 3:
            target_to_plot = target_to_plot[0]

        # 调用下方全局已有的单样本绘图函数
        get_show_trial_map(pos_to_plot, barrier_to_plot, target_to_plot, title=f"Sample {idx} Environment")

    def add_detailed(self, pos_mean, pos_std, pos_shift,
                     canvas_mode="fixed", canvas_n_sigma=4.0, canvas_target_px=3.0,
                     cursor_interp=1, velocity_mean=None, velocity_std=None):
        """
        为数据集添加详细的归一化参数。

        canvas_mode: "fixed" -> 旧的固定 ±200 画布（MAZE 默认）；
                     "sigma" -> 自适应物理画布，范围 = mean ± canvas_n_sigma*std；
                     "normalized" -> 共享 z-score 画布，范围 = ±canvas_n_sigma。
        canvas_n_sigma: sigma/normalized 模式下画布半宽（以 std 或 z-score 为单位）。
        canvas_target_px: sigma/normalized 模式下 target/cursor 方块的像素半径（恒定）。
        cursor_interp: cursor 相邻时间步之间的插值补点数（1=不插值，保持旧行为）。
        """
        self.pos_mean = pos_mean
        self.pos_std = pos_std
        self.pos_shift = pos_shift
        self.canvas_mode = canvas_mode
        self.canvas_n_sigma = canvas_n_sigma
        self.canvas_target_px = canvas_target_px
        self.cursor_interp = cursor_interp
        self.velocity_mean = velocity_mean
        self.velocity_std = velocity_std

    def add_data_augmentation(self,
                augment_Flag_Barrier_Target_Mask=False,
                augment_Flag_Target_Add=False,
                augment_Flag_Synthetic_Trajectory=False,
                augment_Flag_Train_BarrierTargetMask_only=False,
                              ):
        """
        执行数据增强方法。根据设置的标志位，调用相应的数据增强函数。
        """
        self.augment_Flag_Barrier_Target_Mask = augment_Flag_Barrier_Target_Mask
        self.augment_Flag_Target_Add = augment_Flag_Target_Add
        self.augment_Flag_Synthetic_Trajectory = augment_Flag_Synthetic_Trajectory
        self.augment_Flag_Train_BarrierTargetMask_only = augment_Flag_Train_BarrierTargetMask_only

        if self.augment_Flag_Train_BarrierTargetMask_only:
            print("Applying Barrier/Target Mask ONLY: Masking out all barrier and target information in the original dataset.")
            for x in self.input:
                if "barrier_pos" in x:
                    x["barrier_pos"] = torch.zeros_like(x["barrier_pos"])
                if "target_pos" in x:
                    x["target_pos"] = torch.zeros_like(x["target_pos"])
                    
        if self.augment_Flag_Target_Add:
            self.augment_Target_Add()
        if self.augment_Flag_Synthetic_Trajectory:
            self.augment_Synthetic_Trajectory()
        if self.augment_Flag_Barrier_Target_Mask:
            self.augment_Barrier_Target_Mask()

        # self.plot_sample(4)

        return

    def augment_Barrier_Target_Mask(self):
        """
        数据增强：为每个样本复制一个拷贝，并且移除拷贝中的barrier和target信息（即将对应位置的值设为0），以增加模型对环境中障碍物和目标缺失的鲁棒性。
        """
        assert "barrier_pos" in self.input[0] and "target_pos" in self.input[0], "Input must contain 'barrier_pos' and 'target_pos' for this augmentation."
        print("Applying Barrier/Target Mask Augmentation: Creating copies of samples with barrier and target information masked out.")
        import copy
        new_inputs = []
        new_labels = []

        for x, y in zip(self.input, self.labels):
            # x_copy = copy.deepcopy(x)
            x_copy = x.copy()
            x_copy["barrier_pos"] = torch.zeros_like(x_copy["barrier_pos"])
            x_copy["target_pos"] = torch.zeros_like(x_copy["target_pos"])

            new_inputs.append(x_copy)
            new_labels.append(y.copy())

        self.input.extend(new_inputs)
        self.labels.extend(new_labels)
        if hasattr(self, 'data'):
            self.data.extend(new_inputs)

    def augment_Target_Add(self):
        """
        数据增强：为每个样本复制一个拷贝，并且在拷贝中添加一些合成的目标（例如在障碍物附近随机生成一些目标），以增加模型对环境中目标数量变化的鲁棒性。
        """
        assert "barrier_pos" in self.input[0] and "target_pos" in self.input[0], "Input must contain 'barrier_pos' and 'target_pos' for this augmentation."
        print("Applying Target Add Augmentation: Creating copies of samples with additional synthetic targets added to the environment.")
        import copy
        import torch
        new_inputs = []
        new_labels = []
        target_add = self.augment_Flag_Target_Add

        x_min, x_max = -200.0, 200.0
        y_min, y_max = -200.0, 200.0
        add_near = target_add // 2

        # 首先找到数据集中原始 target_pos 的最大尺寸 M
        max_M = 0
        for x in self.input:
            t = x["target_pos"]
            if t.ndim > 0:
                current_m = t.shape[1] if t.ndim == 3 else t.shape[0]
                if current_m > max_M:
                    max_M = current_m
                    
        # 统一填充到一个最大尺寸，保证所有 batch shape 一致
        unified_max_M = max_M + target_add

        for x, y in zip(self.input, self.labels):
            # x_copy = copy.deepcopy(x)
            x_copy = x.copy()
            barrier_pos = x_copy["barrier_pos"]  # [T, 9, 4] 或 [9, 4]
            target_pos = x_copy["target_pos"]    # [T, 3, 2] 或 [3, 2]

            # 填充原始 x 的 target_pos 到 unified_max_M，防止 batch 报错
            device = target_pos.device if hasattr(target_pos, 'device') else torch.device('cpu')
            
            # 如果没有target_pos，也必须填充补0
            if target_pos.ndim == 0 or target_pos.shape[0] == 0 or target_pos.sum() == 0:
                if target_pos.ndim == 3:
                    T = target_pos.shape[0]
                    x["target_pos"] = torch.zeros((T, unified_max_M, 2), device=device, dtype=target_pos.dtype)
                elif target_pos.ndim == 2:
                    x["target_pos"] = torch.zeros((unified_max_M, 2), device=device, dtype=target_pos.dtype)
                elif target_pos.ndim == 1: # Maybe shape [0]
                    x["target_pos"] = torch.zeros((unified_max_M, 2), device=device, dtype=target_pos.dtype)
                continue

            has_time_dim = (target_pos.ndim == 3)

            # Pad 原始样本 x["target_pos"] 到 unified_max_M
            if has_time_dim:
                T, M, _ = target_pos.shape
                pad_target_pos = torch.zeros((T, unified_max_M, 2), device=device, dtype=target_pos.dtype)
                pad_target_pos[:, :M, :] = target_pos
                x["target_pos"] = pad_target_pos
            else:
                M = target_pos.shape[0]
                pad_target_pos = torch.zeros((unified_max_M, 2), device=device, dtype=target_pos.dtype)
                pad_target_pos[:M, :] = target_pos
                x["target_pos"] = pad_target_pos

            if has_time_dim:
                new_target_pos = torch.zeros((T, unified_max_M, 2), device=device, dtype=target_pos.dtype)
                new_target_pos[:, :M, :] = target_pos
                base_target_pos = target_pos[0]
                base_barrier_pos = barrier_pos[0] if barrier_pos.ndim == 3 else barrier_pos
            else:
                M = target_pos.shape[0]
                new_target_pos = torch.zeros((unified_max_M, 2), device=device, dtype=target_pos.dtype)
                new_target_pos[:M, :] = target_pos
                base_target_pos = target_pos
                base_barrier_pos = barrier_pos

            # 筛选出有效的目标作为中心点 (由于预处理可能是 Padding 补充过 0)
            valid_targets = base_target_pos[base_target_pos.abs().sum(dim=-1) > 0]

            # 处理解归一化相关参数 (如果数据集已经添加了归一化参数)
            # if hasattr(self, 'pos_mean') and hasattr(self, 'pos_std') and hasattr(self, 'pos_shift'):
            #     mean = torch.tensor(self.pos_mean, device=device)
            #     std = torch.tensor(self.pos_std, device=device)
            #     shift = torch.tensor(self.pos_shift, device=device)
            #     if mean.dim() == 1 and mean.shape[0] >= 2:
            #         mean_x, mean_y = mean[0], mean[1]
            #         std_x, std_y = std[0], std[1]
            #     else:
            #         mean_x, mean_y = mean, mean
            #         std_x, std_y = std, std
            #
            #     # 逆归一化边界范围 (-200 到 200 相当于归一化前真实的物理范围)
            #     # 等效于要计算生成物理点后的归一化值，所以这里的半径 r 需要归一化空间下的缩放
            #     # 半径 40.0 在归一化尺度下大致为 40.0 / std
            #     r_scale_x = 40.0 / std_x
            #     r_scale_y = 40.0 / std_y
            #     scale_safe_x = 5.0 / std_x
            #     scale_safe_y = 5.0 / std_y
            #
            #     # 计算归一化后的随机生成范围（对应物理上的 -200 到 200）
            #     x_min_norm = (-200.0 - mean_x) / std_x
            #     x_max_norm = (200.0 - mean_x) / std_x
            #     y_min_norm = (-200.0 - mean_y) / std_y
            #     y_max_norm = (200.0 - mean_y) / std_y
            # else:
            #     r_scale_x = r_scale_y = 40.0
            #     scale_safe_x = scale_safe_y = 5.0
            #     x_min_norm, x_max_norm = x_min, x_max
            #     y_min_norm, y_max_norm = y_min, y_max
            r_scale_x = r_scale_y = 40.0
            scale_safe_x = scale_safe_y = 5.0
            x_min_norm, x_max_norm = x_min, x_max
            y_min_norm, y_max_norm = y_min, y_max

            added_count = 0
            attempts = 0
            max_attempts = 100  # 防止因障碍物铺满等原因造成的死循环

            while added_count < target_add and attempts < max_attempts:
                attempts += 1

                # 决定生成策略 (一半在周围，一半在全局)
                if added_count < add_near and len(valid_targets) > 0:
                    base_target = valid_targets[torch.randint(0, len(valid_targets), (1,)).item()]
                    r = torch.rand(1, device=device)
                    theta = torch.rand(1, device=device) * 2 * torch.pi
                    tx = base_target[0] + r * r_scale_x * torch.cos(theta)
                    ty = base_target[1] + r * r_scale_y * torch.sin(theta)
                else:
                    tx = torch.rand(1, device=device) * (x_max_norm - x_min_norm) + x_min_norm
                    ty = torch.rand(1, device=device) * (y_max_norm - y_min_norm) + y_min_norm

                # 约束在边界内
                tx = tx.clamp(min(x_min_norm, x_max_norm), max(x_min_norm, x_max_norm))
                ty = ty.clamp(min(y_min_norm, y_max_norm), max(y_min_norm, y_max_norm))

                # 检查是否与障碍物重叠
                conflict = False
                if base_barrier_pos.ndim == 2:
                    for i in range(base_barrier_pos.shape[0]):
                        bx, by, bw, bh = base_barrier_pos[i]
                        if bw == 0 and bh == 0: continue # 无效障碍物
                        if (bx - bw - scale_safe_x <= tx <= bx + bw + scale_safe_x) and \
                           (by - bh - scale_safe_y <= ty <= by + bh + scale_safe_y):
                            conflict = True
                            break

                if not conflict:
                    if has_time_dim:
                        new_target_pos[:, M + added_count, 0] = tx
                        new_target_pos[:, M + added_count, 1] = ty
                    else:
                        new_target_pos[M + added_count, 0] = tx
                        new_target_pos[M + added_count, 1] = ty
                    added_count += 1

            # 统一输出形状为 unified_max_M，无论实际上添加了几个，未满的部分保持 0 即可
            # 这样 PyTorch DataLoader 的 collete 才能将它们 stack 起来
            x_copy["target_pos"] = new_target_pos

            new_inputs.append(x_copy)
            # new_labels.append(copy.deepcopy(y))
            new_labels.append(y.copy())

        self.input.extend(new_inputs)
        self.labels.extend(new_labels)
        if hasattr(self, 'data'):
            self.data.extend(new_inputs)





    def augment_Synthetic_Trajectory(self):
        """
        数据增强：生成包含自动避障的、通往随机目标的新轨迹，并保持其他相关特征一致。
        """
        print("Applying Synthetic Trajectory Augmentation...")
        import random
        from scipy.interpolate import interp1d
        
        new_inputs = []
        new_labels = []
        
        # 内部寻路类或函数可以直接调用 generate_binary_map，但为了简化，由于我们没有 target_pos_all 提供给 generate_binary_map
        # 我们可以直接简单的写一个 BFS 寻路在二维 numpy 数组上
        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])
            
        def get_binary_map(barriers, x_range=(-200, 200), y_range=(-200, 200), res=5.0):
            # 分辨率粗一点以提升 A* 性能，例如 res=5.0
            w = int((x_range[1] - x_range[0]) / res)
            h = int((y_range[1] - y_range[0]) / res)
            grid = np.zeros((w, h), dtype=np.uint8)
            
            def to_px(x, y):
                c = int((x - x_range[0]) / res)
                r = int((y - y_range[0]) / res)
                return max(0, min(w-1, c)), max(0, min(h-1, r))
                
            for b in barriers:
                if b.sum() == 0: continue
                # b 是 [x, y, w/2, h/2]
                cx, cy = b[0], b[1]
                hw, hh = b[2], b[3]
                c1, r1 = to_px(cx - hw, cy - hh)
                c2, r2 = to_px(cx + hw, cy + hh)
                grid[c1:c2+1, r1:r2+1] = 1
            return grid, res, x_range, y_range
            
        for x, y in zip(self.input, self.labels):
            if "position" not in y or x["target_pos"].abs().sum() == 0:
                continue
                
            x_copy = x.copy()
            y_copy = y.copy()
            
            pos = y["position"]  # [T, 2]
            T = pos.shape[0]
            
            # Position is normalized, we need to unnormalize it to physical space for A*
            std_x, std_y = 1.0, 1.0
            mean_x, mean_y = 0.0, 0.0
            if hasattr(self, 'pos_mean') and hasattr(self, 'pos_std'):
                # Handle possible Tensor types for mean/std
                _mean = self.pos_mean.cpu().numpy() if isinstance(self.pos_mean, torch.Tensor) else self.pos_mean
                _std = self.pos_std.cpu().numpy() if isinstance(self.pos_std, torch.Tensor) else self.pos_std
                
                _mean = np.atleast_1d(_mean)
                _std = np.atleast_1d(_std)
                
                mean_x = float(_mean[0])
                mean_y = float(_mean[1]) if len(_mean) > 1 else float(_mean[0])
                std_x = float(_std[0])
                std_y = float(_std[1]) if len(_std) > 1 else float(_std[0])
            
            start_pos_norm = pos[0].cpu().numpy()
            start_pos = np.array([start_pos_norm[0] * std_x + mean_x, start_pos_norm[1] * std_y + mean_y])
            
            # Select random target
            targets = x["target_pos"]
            if targets.ndim == 3:
                targets = targets[0] # 取第一帧
            valid_targets = targets[targets.abs().sum(dim=-1) > 0]
            if len(valid_targets) == 0:
                continue
            target_pt = valid_targets[random.randint(0, len(valid_targets)-1)].cpu().numpy()
            
            # Get barriers
            barriers = x["barrier_pos"]
            if barriers.ndim == 3:
                barriers = barriers[0]
            
            grid, res, x_range, y_range = get_binary_map(barriers.cpu().numpy())
            w, h = grid.shape
            
            def to_px(x, y):
                c = int((x - x_range[0]) / res)
                r = int((y - y_range[0]) / res)
                return max(0, min(w-1, c)), max(0, min(h-1, r))
            def to_coord(c, r):
                return x_range[0] + c*res + res/2, y_range[0] + r*res + res/2
                
            start_px = to_px(*start_pos)
            end_px = to_px(*target_pt)
            
            # A* Search
            queue = [(0, start_px)]
            came_from = {start_px: None}
            cost_so_far = {start_px: 0}
            
            found = False
            while queue:
                queue.sort(key=lambda item: item[0])
                current_cost, current = queue.pop(0)
                
                if current == end_px:
                    found = True
                    break
                    
                for dx, dy in [(0,1),(1,0),(0,-1),(-1,0), (1,1),(1,-1),(-1,1),(-1,-1)]:
                    nxt = (current[0]+dx, current[1]+dy)
                    if 0 <= nxt[0] < w and 0 <= nxt[1] < h and grid[nxt[0], nxt[1]] == 0:
                        new_cost = cost_so_far[current] + (1 if dx==0 or dy==0 else 1.414)
                        if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                            cost_so_far[nxt] = new_cost
                            priority = new_cost + heuristic(end_px, nxt)
                            queue.append((priority, nxt))
                            came_from[nxt] = current
                            
            path = []
            if found:
                curr = end_px
                while current != start_px and curr is not None:
                    path.append(to_coord(*curr))
                    curr = came_from[curr]
                path.append(to_coord(*start_px))
                path.reverse()
            else:
                # If no path, simple interpolation
                path = [start_pos, target_pt]
                
            path = np.array(path)

            # Resample path to T points
            if len(path) == 1:
                new_pos = np.repeat(path, T, axis=0)
            else:
                # 移除距离过近的重复点，防止样条插值时报错
                diffs = np.sum(np.diff(path, axis=0) ** 2, axis=1)
                keep_idx = np.insert(diffs > 1e-5, 0, True)
                path = path[keep_idx]

                if len(path) <= 3:
                    # 如果点太少（<=3），退回使用线性插值
                    distances = np.cumsum(np.sqrt(np.sum(np.diff(path, axis=0) ** 2, axis=1)))
                    distances = np.insert(distances, 0, 0)
                    if distances[-1] == 0:
                        new_pos = np.repeat(path[:1], T, axis=0)
                    else:
                        distances /= distances[-1]
                        f = interp1d(distances, path, axis=0, kind='linear')
                        alpha = np.linspace(0, 1, T)
                        new_pos = f(alpha)
                else:
                    # 使用 B-Spline 进行曲线平滑
                    from scipy.interpolate import splprep, splev

                    try:
                        # s 是平滑因子 (smoothing condition)。
                        # s=0 会强制曲线穿过 A* 的每一个网格点（保留台阶感）。
                        # s 越大，曲线越圆润，但可能会轻微偏离原始 A* 路径。
                        # 由于物理坐标范围是 -200 到 200，s 设在 100.0 左右通常能得到很好的平滑切角效果。
                        # k=3 表示三次样条曲线。
                        tck, u = splprep([path[:, 0], path[:, 1]], s=150.0, k=3)

                        # 生成 T 个时间步的平滑坐标
                        u_new = np.linspace(0, 1.0, T)
                        new_x, new_y = splev(u_new, tck)
                        new_pos = np.column_stack((new_x, new_y))

                    except Exception as e:
                        # 降级方案：如果极端情况下样条拟合失败（例如所有点严格共线），退回线性插值
                        distances = np.cumsum(np.sqrt(np.sum(np.diff(path, axis=0) ** 2, axis=1)))
                        distances = np.insert(distances, 0, 0)
                        distances /= distances[-1]
                        f = interp1d(distances, path, axis=0, kind='linear')
                        alpha = np.linspace(0, 1, T)
                        new_pos = f(alpha)
                    
            # Normalize the physical path back to dataset format
            # new_pos = new_pos - torch.tensor(self.pos_shift)
            new_pos = new_pos - self.pos_shift
            new_pos[:, 0] = (new_pos[:, 0] - mean_x) / std_x
            new_pos[:, 1] = (new_pos[:, 1] - mean_y) / std_y
                    
            new_pos_tensor = torch.tensor(new_pos, dtype=pos.dtype, device=pos.device)
            
            # Calculate velocity
            new_vel = torch.zeros_like(new_pos_tensor)
            new_vel[1:] = (new_pos_tensor[1:] - new_pos_tensor[:-1]) / 0.004 # Assuming dt=0.004
            new_vel[0] = new_vel[1]
            
            # Spikes zero
            if "spikes" in x_copy:
                x_copy["spikes"] = torch.zeros_like(x_copy["spikes"])
                
            y_copy["position"] = new_pos_tensor
            y_copy["velocity"] = new_vel
            
            new_inputs.append(x_copy)
            new_labels.append(y_copy)
            
        self.input.extend(new_inputs)
        self.labels.extend(new_labels)
        if hasattr(self, 'data'):
            self.data.extend(new_inputs)


class MultiTaskDataWapper():
    def __init__(
            self,
            dataset,
            mark_targetFlag=True,
            multi_channel_map=False,
            remove_barrier_channel=False,
            normalize_ae_input_env=False,
            feedback_velocity_history=False,
    ):
        """
        Args:
            dataset: MultiTaskDataset 实例
            batch_size: 批量大小
            shuffle: 是否打乱数据
            num_workers: 数据加载的子进程数
            multi_channel_map: Bool, 是否使用多通道地图（默认3通道）
                   True:  [B, 3, H, W] (0:Barrier, 1:Target, 2:Cursor)
                   False: [B, H, W]    (叠加模式)
            remove_barrier_channel: Bool, 多通道地图下是否移除 Barrier 通道。
                   True: [B, 2, H, W] (0:Target, 1:Cursor)
            normalize_ae_input_env: Bool, 是否对喂给AE的barrier和target坐标使用position的方法进行归一化
        """
        self.mark_targetFlag = mark_targetFlag
        self.multi_channel_map = bool(multi_channel_map)
        self.remove_barrier_channel = bool(remove_barrier_channel)
        if self.remove_barrier_channel and not self.multi_channel_map:
            raise ValueError(
                "remove_barrier_channel=True requires multi_channel_map=True."
            )
        self.feedback_map_channels = (
            2 if self.remove_barrier_channel else 3
        ) if self.multi_channel_map else 1
        self.barrier_channel = (
            None if self.remove_barrier_channel else 0
        ) if self.multi_channel_map else 0
        self.target_channel = (
            0 if self.remove_barrier_channel else 1
        ) if self.multi_channel_map else 0
        self.cursor_channel = (
            1 if self.remove_barrier_channel else 2
        ) if self.multi_channel_map else 0
        self.normalize_ae_input_env = normalize_ae_input_env
        self.feedback_velocity_history = bool(feedback_velocity_history)
        # 坐标网格不可变，由 barrier/target/cursor 栅格化共同复用；
        # 按设备和画布尺寸缓存，避免每个时间步重复分配 H x W 张量。
        self._coordinate_grid_cache = {}
        if ((hasattr(dataset, "pos_mean") and
              hasattr(dataset, "pos_std"))):
            self.trial_map_pos_mean = dataset.pos_mean
            self.trial_map_pos_std = dataset.pos_std
            self.trial_map_pos_shift = torch.as_tensor(dataset.pos_shift, dtype=torch.float32).clone().detach()
        elif (isinstance(dataset,list) and
              (hasattr(dataset[0], "pos_mean") and
                hasattr(dataset[0], "pos_std"))):
            self.trial_map_pos_mean = dataset[0].pos_mean
            self.trial_map_pos_std = dataset[0].pos_std
            self.trial_map_pos_shift = torch.as_tensor(dataset[0].pos_shift, dtype=torch.float32).clone().detach()
        elif hasattr(dataset, "datasets") and len(getattr(dataset, "datasets", [])) > 0:
            first_dataset = dataset.datasets[0]
            if hasattr(first_dataset, "pos_mean") and hasattr(first_dataset, "pos_std"):
                self.trial_map_pos_mean = first_dataset.pos_mean
                self.trial_map_pos_std = first_dataset.pos_std
                self.trial_map_pos_shift = torch.as_tensor(
                    getattr(first_dataset, "pos_shift", (0, 0)), dtype=torch.float32
                ).clone().detach()  # 默认不加 shift；(0,35) 偏移仅 MAZE 显式设置
            else:
                self.trial_map_pos_mean = None
                self.trial_map_pos_std = None
                self.trial_map_pos_shift = None
        else:
            self.trial_map_pos_mean = None
            self.trial_map_pos_std = None
            self.trial_map_pos_shift = None

        # 解析 canvas 配置（与 pos_* 同源，缺省则按 fixed，保证 MAZE 等旧路径不受影响）
        self.trial_map_canvas_mode = "fixed"
        self.trial_map_canvas_n_sigma = 4.0
        self.trial_map_canvas_target_px = 3.0
        self.trial_map_cursor_interp = 1
        _canvas_src = None
        for _cand in (
            dataset,
            dataset[0] if isinstance(dataset, list) and len(dataset) > 0 else None,
            getattr(dataset, "datasets", [None])[0] if len(getattr(dataset, "datasets", [])) > 0 else None,
        ):
            if _cand is not None and hasattr(_cand, "canvas_mode"):
                _canvas_src = _cand
                break
        if _canvas_src is not None:
            self.trial_map_canvas_mode = getattr(_canvas_src, "canvas_mode", "fixed")
            self.trial_map_canvas_n_sigma = float(getattr(_canvas_src, "canvas_n_sigma", 4.0))
            self.trial_map_canvas_target_px = float(getattr(_canvas_src, "canvas_target_px", 3.0))
            self.trial_map_cursor_interp = int(getattr(_canvas_src, "cursor_interp", 1))
        self.trial_map_canvas_mode = str(self.trial_map_canvas_mode).lower()
        if self.trial_map_canvas_mode not in ("fixed", "sigma", "normalized"):
            raise ValueError(
                "canvas_mode must be one of 'fixed', 'sigma', or 'normalized', "
                f"got {self.trial_map_canvas_mode!r}."
            )
        if self.trial_map_canvas_mode == "normalized":
            self.trial_map_canvas_target_px = float(getattr(_canvas_src, "canvas_target_px", 1.0))

        if self.trial_map_pos_mean is not None or self.trial_map_canvas_mode == "normalized":
            self.trial_map = True
            self.trial_map_height = 400
            self.trial_map_width = 400

            if self.trial_map_canvas_mode == "normalized":
                half = float(self.trial_map_canvas_n_sigma)
                if half <= 0:
                    raise ValueError("trial_map_canvas_n_sigma must be positive in normalized canvas mode.")
                self.x_min, self.x_max = -half, half
                self.y_min, self.y_max = -half, half
                self.resolution_x = (self.x_max - self.x_min) / self.trial_map_width
                self.resolution_y = (self.y_max - self.y_min) / self.trial_map_height
                self.trial_map_target_scale = self.trial_map_canvas_target_px * self.resolution_x
            elif self.trial_map_canvas_mode == "sigma":
                # 自适应画布：范围 = mean ± N*std（标量，x/y 各向同性）。
                # 代入像素映射后 std 被约掉 -> z-score 落在 [-N, N] 恰好铺满画布。
                _mean = float(torch.as_tensor(self.trial_map_pos_mean, dtype=torch.float32).mean())
                _std = float(torch.as_tensor(self.trial_map_pos_std, dtype=torch.float32).mean())
                _half = self.trial_map_canvas_n_sigma * _std
                if _half <= 0:
                    # std 退化时回退到 fixed，避免除零
                    self.trial_map_canvas_mode = "fixed"
                    self.x_min, self.x_max = -self.trial_map_width / 2, self.trial_map_width / 2
                    self.y_min, self.y_max = -self.trial_map_height / 2, self.trial_map_height / 2
                    self.resolution_x = (self.x_max - self.x_min) / self.trial_map_width
                    self.resolution_y = (self.y_max - self.y_min) / self.trial_map_height
                    self.trial_map_target_scale = 1
                else:
                    self.x_min, self.x_max = _mean - _half, _mean + _half
                    self.y_min, self.y_max = _mean - _half, _mean + _half
                    self.resolution_x = (self.x_max - self.x_min) / self.trial_map_width
                    self.resolution_y = (self.y_max - self.y_min) / self.trial_map_height
                    # 方块半边长正比 resolution -> 像素 footprint 恒为 canvas_target_px
                    self.trial_map_target_scale = self.trial_map_canvas_target_px * self.resolution_x
            else:
                # Fixed physical range (-200, 200) as requested（旧行为，MAZE 默认）
                self.trial_map_target_scale = 1
                self.x_min, self.x_max = -self.trial_map_width / 2, self.trial_map_width / 2
                self.y_min, self.y_max = -self.trial_map_height / 2, self.trial_map_height / 2
                self.resolution_x = (self.x_max - self.x_min) / self.trial_map_width
                self.resolution_y = (self.y_max - self.y_min) / self.trial_map_height

    @staticmethod
    def _as_stat_tensor(value, device):
        if value is None:
            return None
        return torch.as_tensor(value, dtype=torch.float32, device=device)

    def _get_coordinate_grid(self, height, width, device):
        """返回栅格化所需的缓存整数坐标网格 (y_grid, x_grid)。"""
        device = torch.device(device)
        cache = getattr(self, "_coordinate_grid_cache", None)
        if cache is None:
            # 兼容从旧版本序列化对象恢复、尚未包含缓存属性的 wrapper。
            cache = {}
            self._coordinate_grid_cache = cache
        cache_key = (device.type, device.index, int(height), int(width))
        grids = cache.get(cache_key)
        if grids is None:
            grids = torch.meshgrid(
                torch.arange(height, device=device),
                torch.arange(width, device=device),
                indexing="ij",
            )
            cache[cache_key] = grids
        return grids

    def _resolve_position_stats(self, device, pos_mean=None, pos_std=None, pos_shift=None):
        mean = pos_mean if pos_mean is not None else self.trial_map_pos_mean
        std = pos_std if pos_std is not None else self.trial_map_pos_std
        shift = pos_shift if pos_shift is not None else self.trial_map_pos_shift
        mean = self._as_stat_tensor(mean, device)
        std = self._as_stat_tensor(std, device)
        shift = self._as_stat_tensor(shift, device)
        return mean, std, shift

    def _requires_position_stats(self):
        return self.trial_map_canvas_mode in ("sigma", "normalized") or getattr(
            self, "normalize_ae_input_env", False
        )

    def _normalize_env_for_canvas(self, barrier_pos, target_pos, key_frame_pos=None,
                                  pos_mean=None, pos_std=None, pos_shift=None):
        if self.trial_map_canvas_mode != "normalized":
            return barrier_pos, target_pos, key_frame_pos

        has_env = (
            (barrier_pos is not None and barrier_pos.abs().sum() > 0)
            or (target_pos is not None and target_pos.abs().sum() > 0)
            or (key_frame_pos is not None and key_frame_pos.abs().sum() > 0)
        )
        mean, std, pos_shift = self._resolve_position_stats(
            barrier_pos.device,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )
        if mean is None or std is None:
            if has_env:
                raise ValueError(
                    "Position stats are required before drawing environment "
                    "features in normalized canvas mode."
                )
            return barrier_pos, target_pos, key_frame_pos
        if pos_shift is None:
            pos_shift = torch.zeros(2, device=barrier_pos.device)

        batch_size = barrier_pos.shape[0]
        prefer_batch = pos_mean is not None or pos_std is not None
        shift_prefer_batch = pos_shift is not None
        mean_x, mean_y = self._xy_from_stat(mean, batch_size, prefer_batch=prefer_batch, for_env=True)
        std_x, std_y = self._xy_from_stat(std, batch_size, prefer_batch=prefer_batch, for_env=True)
        shift_x, shift_y = self._xy_from_stat(pos_shift, batch_size, prefer_batch=shift_prefer_batch, for_env=True)

        eps = torch.finfo(barrier_pos.dtype).eps if barrier_pos.dtype.is_floating_point else 1e-6
        std_x = torch.clamp(std_x, min=eps)
        std_y = torch.clamp(std_y, min=eps)

        barrier_norm = barrier_pos.clone()
        valid_mask_b = barrier_norm.abs().sum(dim=-1, keepdim=True) > 0
        barrier_norm[..., 0] = (barrier_norm[..., 0] - shift_x - mean_x) / std_x
        barrier_norm[..., 1] = (barrier_norm[..., 1] - shift_y - mean_y) / std_y
        barrier_norm[..., 2] = barrier_norm[..., 2] / std_x
        barrier_norm[..., 3] = barrier_norm[..., 3] / std_y
        barrier_norm = barrier_norm * valid_mask_b.float()

        target_norm = target_pos.clone()
        valid_mask_t = target_norm.abs().sum(dim=-1, keepdim=True) > 0
        target_norm[..., 0] = (target_norm[..., 0] - shift_x - mean_x) / std_x
        target_norm[..., 1] = (target_norm[..., 1] - shift_y - mean_y) / std_y
        target_norm = target_norm * valid_mask_t.float()

        key_frame_norm = key_frame_pos
        if key_frame_pos is not None:
            key_frame_norm = key_frame_pos.clone()
            valid_mask_k = key_frame_norm.abs().sum(dim=-1, keepdim=True) > 0
            key_frame_norm[..., 0] = (key_frame_norm[..., 0] - shift_x - mean_x) / std_x
            key_frame_norm[..., 1] = (key_frame_norm[..., 1] - shift_y - mean_y) / std_y
            key_frame_norm = key_frame_norm * valid_mask_k.float()

        return barrier_norm, target_norm, key_frame_norm

    @staticmethod
    def _xy_from_stat(stat, batch_size, prefer_batch=False, for_env=False):
        if stat is None:
            return None, None

        if stat.dim() == 0:
            x_stat = y_stat = stat
        elif stat.dim() == 1:
            if stat.numel() == 1:
                x_stat = y_stat = stat.reshape(())
            elif stat.numel() == batch_size and prefer_batch:
                x_stat = y_stat = stat
            elif stat.numel() >= 2:
                x_stat, y_stat = stat[0], stat[1]
            else:
                x_stat = y_stat = stat.reshape(-1)[0]
        else:
            if stat.shape[0] == batch_size and stat.shape[-1] >= 2:
                x_stat = stat[..., 0]
                y_stat = stat[..., 1]
            elif stat.shape[0] == batch_size:
                x_stat = y_stat = stat.reshape(batch_size, -1)[:, 0]
            else:
                flat = stat.reshape(-1)
                x_stat = flat[0]
                y_stat = flat[1] if flat.numel() > 1 else flat[0]

        if for_env and torch.is_tensor(x_stat) and x_stat.dim() == 1:
            x_stat = x_stat.view(batch_size, 1)
            y_stat = y_stat.view(batch_size, 1)
        return x_stat, y_stat

    def preprocess(self, x):

        # 如果不需要生成 map，直接返回原始迭代器
        if not getattr(self, 'trial_map', False):
            return x
        else:
            # 返回包装后的迭代器
            trial_map = self.get_trial_map(x["barrier_pos"], x["target_pos"])
            return trial_map

    # 坐标转换辅助函数
    def to_pixel(self, x, y):
        # 映射: x -> col, y -> row
        # 这里采用 origin='lower' 的方式，即 y_min 对应 row 0
        c = int((x - self.x_min) / self.resolution_x)
        r = int((y - self.y_min) / self.resolution_y)
        return c, r

    # Helper function to mark points
    def mark_barrier(self, pos_tensor, barrier_map):
        if pos_tensor.ndim != 3 or pos_tensor.shape[2] < 4:
            return barrier_map

        device = barrier_map.device
        B, N = pos_tensor.shape[:2]
        H, W = self.trial_map_height, self.trial_map_width

        # Extract coordinates
        cx = pos_tensor[:, :, 0]
        cy = pos_tensor[:, :, 1]
        half_w = pos_tensor[:, :, 2]
        half_h = pos_tensor[:, :, 3]

        # Check for padding (assuming all-zeros is padding)
        valid_mask = (pos_tensor.abs().sum(dim=-1) > 0)

        # Calculate boundaries (physical coords)
        x_start = cx - half_w
        x_end = cx + half_w
        y_start = cy - half_h
        y_end = cy + half_h

        # Convert to pixel coords
        c_start = ((x_start - self.x_min) / self.resolution_x).long().clamp(0, W)
        c_end = ((x_end - self.x_min) / self.resolution_x).long().clamp(0, W)
        r_start = ((y_start - self.y_min) / self.resolution_y).long().clamp(0, H)
        r_end = ((y_end - self.y_min) / self.resolution_y).long().clamp(0, H)

        # 向量化优化：使用meshgrid和广播避免循环
        # 创建坐标网格 [H, W]
        y_grid, x_grid = self._get_coordinate_grid(H, W, device)
        # 扩展维度以支持广播 [1, 1, H, W]
        y_grid = y_grid.unsqueeze(0).unsqueeze(0)
        x_grid = x_grid.unsqueeze(0).unsqueeze(0)
        
        # 扩展边界到 [B, N, 1, 1] 以支持广播
        c_start_exp = c_start.unsqueeze(-1).unsqueeze(-1)
        c_end_exp = c_end.unsqueeze(-1).unsqueeze(-1)
        r_start_exp = r_start.unsqueeze(-1).unsqueeze(-1)
        r_end_exp = r_end.unsqueeze(-1).unsqueeze(-1)
        valid_mask_exp = valid_mask.unsqueeze(-1).unsqueeze(-1)
        
        # 向量化判断：每个像素是否在某个barrier内 [B, N, H, W]
        in_barrier = (
            (x_grid >= c_start_exp) & (x_grid < c_end_exp) &
            (y_grid >= r_start_exp) & (y_grid < r_end_exp) &
            valid_mask_exp
        )
        
        # 对所有barrier求并集（any操作） [B, H, W]
        barrier_mask = in_barrier.any(dim=1)
        
        # 一次性更新barrier_map
        barrier_map.masked_fill_(barrier_mask, 1.0)

        # barrier_map=-barrier_map

        return barrier_map

    def mark_target(self, target_tensor, target_map):
        if target_tensor.ndim != 3 or target_tensor.shape[2] < 2:
            return target_map

        device = target_map.device
        B, N = target_tensor.shape[:2]
        H, W = self.trial_map_height, self.trial_map_width

        # Extract coordinates
        cx = target_tensor[:, :, 0]
        cy = target_tensor[:, :, 1]

        # Check for padding
        valid_mask = (target_tensor.abs().sum(dim=-1) > 0)

        # Calculate boundaries
        scale = self.trial_map_target_scale
        x_start = cx - scale
        x_end = cx + scale
        y_start = cy - scale
        y_end = cy + scale

        # Convert to pixel coords
        c_start = ((x_start - self.x_min) / self.resolution_x).long().clamp(0, W)
        c_end = ((x_end - self.x_min) / self.resolution_x).long().clamp(0, W)
        r_start = ((y_start - self.y_min) / self.resolution_y).long().clamp(0, H)
        r_end = ((y_end - self.y_min) / self.resolution_y).long().clamp(0, H)

        # 向量化优化：使用meshgrid和广播避免循环
        # 创建坐标网格 [H, W]
        y_grid, x_grid = self._get_coordinate_grid(H, W, device)
        # 扩展维度以支持广播 [1, 1, H, W]
        y_grid = y_grid.unsqueeze(0).unsqueeze(0)
        x_grid = x_grid.unsqueeze(0).unsqueeze(0)

        # 扩展边界到 [B, N, 1, 1] 以支持广播
        c_start_exp = c_start.unsqueeze(-1).unsqueeze(-1)
        c_end_exp = c_end.unsqueeze(-1).unsqueeze(-1)
        r_start_exp = r_start.unsqueeze(-1).unsqueeze(-1)
        r_end_exp = r_end.unsqueeze(-1).unsqueeze(-1)
        valid_mask_exp = valid_mask.unsqueeze(-1).unsqueeze(-1)

        # 向量化判断：每个像素是否在某个target内 [B, N, H, W]
        in_target = (
            (x_grid >= c_start_exp) & (x_grid < c_end_exp) &
            (y_grid >= r_start_exp) & (y_grid < r_end_exp) &
            valid_mask_exp
        )

        # 对所有target求并集（any操作） [B, H, W]
        target_mask = in_target.any(dim=1)

        # 一次性更新target_map
        target_map.masked_fill_(target_mask, 1.0)

        return target_map

    def get_trial_map(self, barrier_pos, target_pos, key_frame_pos=None, target_add=False,
                      pos_mean=None, pos_std=None, pos_shift=None):
        if isinstance(target_add, int) and target_add > 0:
            target_pos = self._add_synthetic_targets(
                barrier_pos,
                target_pos,
                target_add,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )

        barrier_pos, target_pos, key_frame_pos = self._normalize_env_for_canvas(
            barrier_pos,
            target_pos,
            key_frame_pos=key_frame_pos,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )

        batch_size = barrier_pos.shape[0]

        if self.multi_channel_map:
            if key_frame_pos is not None:
                # 方案四：初始化 4 通道 [B, 4, H, W]  (barrier、target、position、keyFrame)
                trial_map = torch.zeros((batch_size, 4, self.trial_map_height, self.trial_map_width),
                                        device=barrier_pos.device)
                self.mark_barrier(barrier_pos, trial_map[:, 0, ...])
                if self.mark_targetFlag:
                    self.mark_target(target_pos, trial_map[:, 1, ...])
                    self.mark_target(key_frame_pos, trial_map[:, 3, ...])
            else:
                # 方案一：初始化 3 通道 [B, 3, H, W]
                trial_map = torch.zeros((batch_size, 3, self.trial_map_height, self.trial_map_width),
                                        device=barrier_pos.device)
    
                # Channel 0: Barrier
                # 传入切片 [:, 0, ...]，其形状为 [B, H, W]，兼容原函数
                self.mark_barrier(barrier_pos, trial_map[:, 0, ...])
    
                if self.mark_targetFlag:
                    # Channel 1: Target
                    self.mark_target(target_pos, trial_map[:, 1, ...])

        else:
            # 原始方案：初始化单通道 [B, H, W]
            trial_map = torch.zeros((batch_size, 1, self.trial_map_height, self.trial_map_width),
                                    device=barrier_pos.device)

            self.mark_barrier(barrier_pos, trial_map[:, 0, ...])

            if self.mark_targetFlag:
                self.mark_target(target_pos, trial_map[:, 0, ...])
                if key_frame_pos is not None:
                    self.mark_target(key_frame_pos, trial_map[:, 0, ...])
        if self.remove_barrier_channel:
            # 多通道布局固定为 [barrier, target, cursor, ...]，直接移除首通道。
            trial_map = trial_map[:, 1:, ...]
        return trial_map

    def update_position(self, trial_map, position, accumulate=False, pos_mean=None, pos_std=None, pos_shift=None,
                        prev_position=None, interp=None):
        """
        Args:
            trial_map: 当前的地图 [B, H, W]
            position: 需要叠加的位置 [B, 2]
            accumulate: Bool, 默认为False。
                        若为False: 保持二值图模式 (将区域置为1.0)
                        若为True:  叠加模式 (将区域的值 +1.0)
            prev_position: 上一时间步的位置 [B, 2]，用于在两步之间插值补点防止轨迹变虚线；
                           为 None 时只画当前点（旧行为）。某样本若为 NaN 表示 trial 刚重置，
                           该样本退化为只画当前点（不跨 trial 连线）。
            interp: 相邻两步之间的插值补点数。None 时取 self.trial_map_cursor_interp（默认 1）。
                    <=1 等价于不插值（旧行为）。
        """
        device = trial_map.device
        B = trial_map.shape[0]
        H, W = self.trial_map_height, self.trial_map_width

        # Apply position shift
        shift_prefer_batch = pos_shift is not None
        mean, std, pos_shift = self._resolve_position_stats(
            device,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )
        if self.trial_map_canvas_mode != "normalized" and (mean is None or std is None):
            raise ValueError("Position stats are required before updating a trial map.")
        if pos_shift is None:
            pos_shift = torch.zeros(2, device=device)
        curr_pos = position[:, :2]

        # 以下统计量与具体位置无关，预先计算一次（供 _mark 复用）
        # 注意：这里保留了你提供的原始逻辑。
        # 如果 self.trial_map_pos_std 是向量，建议检查是否需要改为 [0] 和 [1] 索引以防广播错误
        prefer_batch = pos_mean is not None or pos_std is not None
        if self.trial_map_canvas_mode == "normalized":
            mean_x = mean_y = torch.zeros(B, device=device)
            std_x = std_y = torch.ones(B, device=device)
            shift_x = shift_y = torch.zeros(B, device=device)
        else:
            mean_x, mean_y = self._xy_from_stat(mean, B, prefer_batch=prefer_batch)
            std_x, std_y = self._xy_from_stat(std, B, prefer_batch=prefer_batch)
            shift_x, shift_y = self._xy_from_stat(pos_shift, B, prefer_batch=shift_prefer_batch)
        scale = self.trial_map_target_scale

        # 坐标网格 [1, H, W]，与位置无关，预先创建
        y_grid, x_grid = self._get_coordinate_grid(H, W, device)
        y_grid = y_grid.unsqueeze(0)
        x_grid = x_grid.unsqueeze(0)

        # 确定目标操作层
        if self.multi_channel_map:
            # 多通道模式下只更新 Cursor 通道。
            target_layer = trial_map[:, self.cursor_channel, ...]
        else:
            # 原始方案：操作整个 map
            target_layer = trial_map[:, 0, ...]

        def _mark(pos2):
            """在 pos2([B,2], z-score 空间) 处画一个 target_scale 大小的方块。"""
            cx = pos2[:, 0] * std_x + mean_x + shift_x
            cy = pos2[:, 1] * std_y + mean_y + shift_y

            # Calculate physical boundaries
            x_start = cx - scale
            x_end = cx + scale
            y_start = cy - scale
            y_end = cy + scale

            # Convert to pixel coordinates（Bottom-Up：y越大 r越大）
            c_start = ((x_start - self.x_min) / self.resolution_x).long().clamp(0, W)
            c_end = torch.maximum(((x_end - self.x_min) / self.resolution_x).long(), c_start + 1).clamp(0, W)
            r_start = ((y_start - self.y_min) / self.resolution_y).long().clamp(0, H)
            r_end = torch.maximum(((y_end - self.y_min) / self.resolution_y).long(), r_start + 1).clamp(0, H)

            in_position = (
                (x_grid >= c_start.unsqueeze(-1).unsqueeze(-1)) & (x_grid < c_end.unsqueeze(-1).unsqueeze(-1)) &
                (y_grid >= r_start.unsqueeze(-1).unsqueeze(-1)) & (y_grid < r_end.unsqueeze(-1).unsqueeze(-1))
            )

            if accumulate:
                target_layer.add_(in_position.to(target_layer.dtype))  # 原地加，避免在闭包内 rebind 名字
            else:
                target_layer.masked_fill_(in_position, 1.0)

        # 决定要画哪些位置（可选在相邻两步之间插值补点）
        if interp is None:
            interp = getattr(self, "trial_map_cursor_interp", 1)
        if prev_position is None or interp is None or interp <= 1:
            _mark(curr_pos)
        else:
            prev2 = prev_position[:, :2]
            # prev 为 NaN（trial 刚重置）的样本退化为只画当前点，不跨 trial 连线
            nan_mask = torch.isnan(prev2).any(dim=-1, keepdim=True)
            prev2 = torch.where(nan_mask, curr_pos, prev2)
            # 从 prev(不含) 线性插到 current(含)，填满相邻两步之间的空隙
            for k in range(1, int(interp) + 1):
                t = float(k) / int(interp)
                _mark(prev2 + (curr_pos - prev2) * t)

        return trial_map

    def init_pred(self, batchsize, output_size, device):
        pred = torch.zeros(batchsize, output_size).to(device)
        if self.trial_map_canvas_mode == "normalized":
            return pred
        pos_shift = self.trial_map_pos_shift.to(device)
        pred = ((pred - pos_shift) - self.trial_map_pos_mean) / self.trial_map_pos_std

        return pred

    def mask_barrier(self, barrier_pos, trial_map):
        batch_size = barrier_pos.shape[0]

        barrier_map = torch.zeros(
            (batch_size, self.trial_map_height, self.trial_map_width),
            device=barrier_pos.device
        )

        # Draw Barriers (Points)
        barrier_map = self.mark_barrier(barrier_pos, barrier_map)

        # 确定目标操作层
        if self.multi_channel_map:
            # 多通道模式下只更新 Cursor 通道。
            # 使用 Ellipsis (...) 自动适配维度
            target_layer = trial_map[:, self.cursor_channel, ...]
        else:
            # 原始方案：操作整个 map
            target_layer = trial_map[:, 0, ...]

        target_layer -= barrier_map
        # target_layer.clamp_(min=0.0)  # 把 -1 变回 0

        return trial_map

    def reach_detect(self, current_pos, target_pos, reach_th):
        """
        检测哪些 trial 的当前位置到达了任意一个 target 的范围内。

        Args:
            current_pos: Tensor (batch_size, 2) - 当前光标位置
            target_pos:  Tensor (batch_size, 3, 2) - 每个trial最多3个目标
            reach_th:    float - 判定到达的距离阈值

        Returns:
            reach_mask:  Tensor (batch_size,) - 布尔值，True表示该trial已reach
            min_dist:    Tensor (batch_size,) - 离最近有效target的距离
        """

        # 1. 维度对齐用于广播 (Broadcasting)
        # current_pos: [B, 2] -> [B, 1, 2]
        # target_pos:  [B, 3, 2]
        cx = current_pos[:, 0]
        cy = current_pos[:, 1]
        real_cx = cx * self.trial_map_pos_std + self.trial_map_pos_mean
        real_cy = cy * self.trial_map_pos_std + self.trial_map_pos_mean
        # 重新组合成一个新的张量 [B, 2]
        curr_transformed = torch.stack([real_cx, real_cy], dim=1)
        curr_expanded = curr_transformed.unsqueeze(1)

        # 2. 计算与所有3个target的欧氏距离
        # diff: [B, 3, 2]
        diff = curr_expanded - target_pos
        # dists: [B, 3] (3个距离值)
        dists = torch.norm(diff, dim=-1)

        # 3. 处理 Padding (无效目标)
        # 假设 (0,0) 是无效目标填充。如果光标就在原点附近，不应误判为 reach。
        # 判断 target 是否全为 0: [B, 3]
        invalid_mask = (target_pos.abs().sum(dim=-1) == 0)

        # 将无效目标的距离设为无穷大 (Infinity)，这样取 min 时就不会选中它们
        dists = dists.masked_fill(invalid_mask, float('inf'))

        # 4. 找到最近目标的距离
        # min_dist: [B]
        min_dist, min_indices = torch.min(dists, dim=1)

        # 5. 判定是否低于阈值
        # 注意：如果所有target都无效(inf)，这里会返回 False，符合预期
        reach_mask = min_dist < reach_th

        return reach_mask

    def check_barrier_collision(self, trial_map):
        """
        检测输入地图中，轨迹（光标或当前位置）是否与障碍物发生了重叠（碰撞）。
        
        Args:
            trial_map: 渲染好的地图张量。
                       multi_channel_map=True 时通常为 [B, 3, H, W]；移除 barrier 后为 [B, 2, H, W]。
                       如果是单通道 ([B, 1, H, W])，需要此前绘制采用叠加模式 (accumulate=True) 导致像素值 > 1。

        Returns:
            collision_mask: Tensor (batch_size,) - 布尔值张量，True 表示该 trial 发生了碰撞。
        """
        if self.remove_barrier_channel:
            return torch.zeros(
                trial_map.shape[0], dtype=torch.bool, device=trial_map.device
            )

        if self.multi_channel_map:
            barrier_layer = trial_map[:, self.barrier_channel, ...]
            cursor_layer = trial_map[:, self.cursor_channel, ...]
            
            # 同时具有值 (>0) 即认为在同一像素发生碰撞
            overlap = (barrier_layer > 0) & (cursor_layer > 0)
        else:
            # 单通道模式下：假设在更新位置时对 trial_map 使用了叠加模式(accumulate=True)
            # 重叠像素值至少会叠加到 > 1.5 (例如 1.0_barrier + 1.0_cursor = 2.0)
            layer = trial_map[:, 0, ...]
            overlap = layer > 1.5
            
        # overlap的形状是 [B, H, W]
        # 展平 H 和 W 维度，判断该 trial 内部是否有真值 (碰撞像素)
        # 调用两次 any() 可以把后面的两个空间维度拍平
        collision_mask = overlap.any(dim=-1).any(dim=-1)

        return collision_mask

    def _normalize_ae_env_features(self, barrier_pos, target_pos, pos_mean=None, pos_std=None, pos_shift=None):
        shift_prefer_batch = pos_shift is not None
        mean, std, pos_shift = self._resolve_position_stats(
            barrier_pos.device,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )
        if not getattr(self, 'normalize_ae_input_env', False) or mean is None or std is None:
            return barrier_pos, target_pos
        if pos_shift is None:
            pos_shift = torch.zeros(2, device=barrier_pos.device)
            
        barrier_pos_norm = barrier_pos.clone()
        target_pos_norm = target_pos.clone()
        device = barrier_pos.device
        
        batch_size = barrier_pos.shape[0]
        prefer_batch = pos_mean is not None or pos_std is not None
        mean_x, mean_y = self._xy_from_stat(mean, batch_size, prefer_batch=prefer_batch, for_env=True)
        std_x, std_y = self._xy_from_stat(std, batch_size, prefer_batch=prefer_batch, for_env=True)
        shift_x, shift_y = self._xy_from_stat(pos_shift, batch_size, prefer_batch=shift_prefer_batch, for_env=True)
            
        # barrier: [B, N, 4] -> cx, cy, half_w, half_h
        # 保持全 0 填充 (Padding) 不变
        valid_mask_b = (barrier_pos_norm.abs().sum(dim=-1, keepdim=True) > 0)
        barrier_pos_norm[..., 0] = (barrier_pos_norm[..., 0] - shift_x - mean_x) / std_x
        if not FeedBack_MODEL_OLDVersion:
            barrier_pos_norm[..., 1] = (barrier_pos_norm[..., 1] - shift_y - mean_y) / std_y
        else:
            barrier_pos_norm[..., 1] = (barrier_pos_norm[..., 1] - mean_y) / std_y
        barrier_pos_norm[..., 2] = barrier_pos_norm[..., 2] / std_x
        barrier_pos_norm[..., 3] = barrier_pos_norm[..., 3] / std_y
        barrier_pos_norm = barrier_pos_norm * valid_mask_b.float()
        
        # target: [B, N, 2] -> cx, cy
        valid_mask_t = (target_pos_norm.abs().sum(dim=-1, keepdim=True) > 0)
        if target_pos_norm.shape[-1] >= 2:
            target_pos_norm[..., 0] = (target_pos_norm[..., 0] - shift_x - mean_x) / std_x
            if not FeedBack_MODEL_OLDVersion:
                target_pos_norm[..., 1] = (target_pos_norm[..., 1] - shift_y - mean_y) / std_y
            else:
                target_pos_norm[..., 1] = (target_pos_norm[..., 1] - mean_y) / std_y
        target_pos_norm = target_pos_norm * valid_mask_t.float()
        
        return barrier_pos_norm, target_pos_norm

    def _add_synthetic_targets(
            self,
            barrier_pos,
            target_pos,
            target_add,
            pos_mean=None,
            pos_std=None,
            pos_shift=None,
    ):
        if not isinstance(target_add, int) or target_add <= 0:
            return target_pos

        batch_size, original_target_count, _ = target_pos.shape
        device = target_pos.device
        target_add = int(target_add)

        # 只给前一半 batch 添加目标，保持原有增强比例。
        augmented_batch_size = (batch_size + 1) // 2
        if augmented_batch_size == 0:
            return target_pos

        sampling_barrier = barrier_pos
        sampling_targets = target_pos
        normalized_canvas = self.trial_map_canvas_mode == "normalized"
        if normalized_canvas:
            # 在统一的 normalized canvas 内采样和做碰撞检测，再反变换回
            # raw 坐标；随后 map/detail 的既有归一化路径只执行一次。
            sampling_barrier, sampling_targets, _ = self._normalize_env_for_canvas(
                barrier_pos,
                target_pos,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
            mean, std, resolved_shift = self._resolve_position_stats(
                device,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
            if mean is None or std is None:
                raise ValueError(
                    "Position stats are required for synthetic targets in "
                    "normalized canvas mode."
                )
            if resolved_shift is None:
                resolved_shift = torch.zeros(2, device=device)
            prefer_batch = pos_mean is not None or pos_std is not None
            shift_prefer_batch = pos_shift is not None
            mean_x, mean_y = self._xy_from_stat(
                mean, batch_size, prefer_batch=prefer_batch, for_env=True
            )
            std_x, std_y = self._xy_from_stat(
                std, batch_size, prefer_batch=prefer_batch, for_env=True
            )
            shift_x, shift_y = self._xy_from_stat(
                resolved_shift,
                batch_size,
                prefer_batch=shift_prefer_batch,
                for_env=True,
            )
            eps = (
                torch.finfo(target_pos.dtype).eps
                if target_pos.dtype.is_floating_point else 1e-6
            )
            std_x = torch.clamp(std_x, min=eps)
            std_y = torch.clamp(std_y, min=eps)
        else:
            mean_x = mean_y = std_x = std_y = shift_x = shift_y = None

        new_targets = target_pos.new_zeros(
            (batch_size, original_target_count + target_add, 2)
        )
        new_targets[:, :original_target_count, :] = target_pos

        add_near = target_add // 2
        x_min, x_max = -200.0, 200.0
        y_min, y_max = -200.0, 200.0
        if hasattr(self, "x_min"):
            x_min, x_max = self.x_min, self.x_max
            y_min, y_max = self.y_min, self.y_max
        near_radius = (
            0.1 * min(x_max - x_min, y_max - y_min)
            if normalized_canvas else 40.0
        )

        def _batch_stat(value, batch_index):
            flat = torch.as_tensor(value, device=device).reshape(-1)
            return flat[batch_index] if flat.numel() == batch_size else flat[0]

        for batch_index in range(augmented_batch_size):
            valid_targets = sampling_targets[batch_index][
                sampling_targets[batch_index].abs().sum(dim=-1) > 0
            ]
            added_count = 0
            attempts = 0
            max_attempts = max(100, target_add * 50)
            while added_count < target_add and attempts < max_attempts:
                attempts += 1
                if added_count < add_near:
                    if len(valid_targets) > 0:
                        selected = torch.randint(
                            0, len(valid_targets), (1,), device=device
                        ).item()
                        base_target = valid_targets[selected]
                    else:
                        base_target = target_pos.new_zeros(2)
                    radius = torch.rand(1, device=device) * near_radius
                    theta = torch.rand(1, device=device) * 2 * torch.pi
                    target_x = base_target[0] + radius * torch.cos(theta)
                    target_y = base_target[1] + radius * torch.sin(theta)
                else:
                    target_x = torch.rand(1, device=device) * (x_max - x_min) + x_min
                    target_y = torch.rand(1, device=device) * (y_max - y_min) + y_min

                target_x = target_x.clamp(x_min, x_max)
                target_y = target_y.clamp(y_min, y_max)

                conflict = False
                for barrier_index in range(sampling_barrier.shape[1]):
                    bx, by, bw, bh = sampling_barrier[batch_index, barrier_index]
                    if bw == 0 and bh == 0:
                        continue
                    scale = getattr(self, "trial_map_target_scale", 5.0)
                    if (
                        bx - bw - scale <= target_x <= bx + bw + scale
                        and by - bh - scale <= target_y <= by + bh + scale
                    ):
                        conflict = True
                        break

                if conflict:
                    continue

                if normalized_canvas:
                    raw_x = (
                        target_x * _batch_stat(std_x, batch_index)
                        + _batch_stat(shift_x, batch_index)
                        + _batch_stat(mean_x, batch_index)
                    )
                    raw_y = (
                        target_y * _batch_stat(std_y, batch_index)
                        + _batch_stat(shift_y, batch_index)
                        + _batch_stat(mean_y, batch_index)
                    )
                else:
                    raw_x, raw_y = target_x, target_y
                new_targets[
                    batch_index, original_target_count + added_count, 0
                ] = raw_x
                new_targets[
                    batch_index, original_target_count + added_count, 1
                ] = raw_y
                added_count += 1

            if added_count != target_add:
                raise RuntimeError(
                    "Unable to place all synthetic targets without barrier "
                    f"collisions: requested={target_add}, placed={added_count}."
                )

        return new_targets
    @staticmethod
    def _write_flat_features(trial_detail, channel_idx, value, slot_len=None):
        batch_size = trial_detail.shape[0]
        max_len = trial_detail.shape[-1] if slot_len is None else min(slot_len, trial_detail.shape[-1])
        flat = value.reshape(batch_size, -1)
        copy_len = min(max_len, flat.shape[1])
        if copy_len > 0:
            trial_detail[:, channel_idx, :copy_len] = flat[:, :copy_len]

    def prepare_AE_input(self, barrier_pos, target_pos, len=36, target_add=False,
                         pos_mean=None, pos_std=None, pos_shift=None):
        batch_size = barrier_pos.shape[0]
        # barrier最小就是（4，9）
        assert len>=36, "AE input length should be at least 36"
        
        if isinstance(target_add, int) and target_add > 0:
            target_pos = self._add_synthetic_targets(
                barrier_pos,
                target_pos,
                target_add,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
            
        barrier_pos, target_pos = self._normalize_ae_env_features(
            barrier_pos,
            target_pos,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )

        trial_detail = torch.zeros((batch_size, 3, len),
                                device=barrier_pos.device)

        self._write_flat_features(trial_detail, 0, barrier_pos, slot_len=36)

        self._write_flat_features(trial_detail, 1, target_pos, slot_len=len)

        # # target_pos复制填充
        # target_flat = target_pos.reshape(batch_size, -1)
        # target_len = target_flat.shape[1]
        # if target_len > 0:
        #     repeats = (len + target_len - 1) // target_len
        #     trial_detail[:, 1, :] = target_flat.repeat(1, repeats)[:, :len]

        return trial_detail

    def upadta_AE_input(self, trial_detail, position, velocity=None):
        batch_size = trial_detail.shape[0]
        seq_len = trial_detail.shape[2]
        seq_width = trial_detail.shape[1]

        # trial_detail=trial_detail.detach()
        # Avoid in-place modification of the input tensor for autograd safety
        next_trial_detail = trial_detail.clone().detach()

        if seq_width==3:

            # 左移 (Shift Left): 舍弃最左边2个，整体左移
            next_trial_detail[:, 2, :-2] = trial_detail[:, 2, 2:]

            # 追加到末尾
            next_trial_detail[:, 2, -2:] = position[:, :2]
        elif seq_width==4:
            # 左移 (Shift Left): 舍弃最左边2个，整体左移
            next_trial_detail[:, 2:, :-1] = trial_detail[:, 2:, 1:]

            # 追加到末尾
            next_trial_detail[:, 2:, -1] = position[:, :2]
        elif seq_width==6:
            next_trial_detail[:, 2:4, :-1] = trial_detail[:, 2:4, 1:]
            next_trial_detail[:, 2:4, -1] = position[:, :2]
            next_trial_detail[:, 4:6, :-1] = trial_detail[:, 4:6, 1:]
            if velocity is None:
                velocity = torch.zeros_like(position[:, :2])
            next_trial_detail[:, 4:6, -1] = velocity[:, :2]
        else:
            raise NotImplementedError

        return next_trial_detail


    def prepare_AE_inputV4(self, barrier_pos, target_pos, len=36, target_add=False,
                           pos_mean=None, pos_std=None, pos_shift=None):
        batch_size = barrier_pos.shape[0]
        # barrier最小就是（4，9）
        assert len>=36, "AE input length should be at least 36"
        
        if isinstance(target_add, int) and target_add > 0:
            target_pos = self._add_synthetic_targets(
                barrier_pos,
                target_pos,
                target_add,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )

        barrier_pos, target_pos = self._normalize_ae_env_features(
            barrier_pos,
            target_pos,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )

        seq_width = 6 if self.feedback_velocity_history else 4
        trial_detail = torch.zeros((batch_size, seq_width, len),
                                device=barrier_pos.device)

        self._write_flat_features(trial_detail, 0, barrier_pos, slot_len=36)

        # target_pos复制填充
        target_flat = target_pos.reshape(batch_size, -1)
        target_len = target_flat.shape[1]
        if target_len > 0:
            # 计算需要重复的次数
            repeats = (len + target_len - 1) // target_len
            # 重复并截取到指定长度
            trial_detail[:, 1, :] = target_flat.repeat(1, repeats)[:, :len]

        return trial_detail

    def upadta_AE_inputV4(self, trial_detail, position, velocity=None):
        seq_width = trial_detail.shape[1]

        # trial_detail=trial_detail.detach()
        # Avoid in-place modification of the input tensor for autograd safety
        next_trial_detail = trial_detail.clone().detach()

        if seq_width == 4:
            # 左移 (Shift Left): 舍弃最左边2个，整体左移
            next_trial_detail[:, 2:, :-1] = trial_detail[:, 2:, 1:]

            # 追加到末尾
            next_trial_detail[:, 2:, -1] = position[:, :2]
        elif seq_width == 6:
            next_trial_detail[:, 2:4, :-1] = trial_detail[:, 2:4, 1:]
            next_trial_detail[:, 2:4, -1] = position[:, :2]
            next_trial_detail[:, 4:6, :-1] = trial_detail[:, 4:6, 1:]
            if velocity is None:
                velocity = torch.zeros_like(position[:, :2])
            next_trial_detail[:, 4:6, -1] = velocity[:, :2]
        else:
            raise NotImplementedError

        return next_trial_detail

    def rebuild_trial_map_from_detail(self, trial_detail, pos_mean=None, pos_std=None, pos_shift=None):
        """
        从 trial_detail 重建 trial_map。
        解析 barrier_pos, target_pos 以及 trajectory (包含的多个历史 position)。
        如果进行了归一化，则在绘制前自动进行逆归一化。
        """
        batch_size = trial_detail.shape[0]
        seq_width = trial_detail.shape[1]
        seq_len = trial_detail.shape[2]
        device = trial_detail.device

        # 1. 提取并还原 barrier_pos [B, 9, 4]
        barrier_flat = trial_detail[:, 0, :36]
        barrier_pos = barrier_flat.reshape(batch_size, 9, 4).clone()

        # 2. 提取并还原 target_pos 与 trajectory (轨迹)
        if seq_width == 3:
            # V1: 提取整行并重塑，忽略超出部分或零填充
            target_flat = trial_detail[:, 1, :]
            target_pos = target_flat.reshape(batch_size, -1, 2).clone()
            
            # channel 2 包含了所有的 x, y，排列方式是 [B, seq_len]
            # 我们将其 reshape 为 [B, seq_len // 2, 2] 提取多步历史轨迹
            traj_len = seq_len // 2
            trajectory = trial_detail[:, 2, :traj_len*2].reshape(batch_size, traj_len, 2).clone()
            
        elif seq_width == 4:
            # V4: target被复制铺满了整行，直接提取整行重塑
            target_flat = trial_detail[:, 1, :]
            target_pos = target_flat.reshape(batch_size, -1, 2).clone()
            
            # V4 的 position 是分离在两行里的：[B, 2, L] (channel 2 是 x，channel 3 是 y)
            # 我们转置为 [B, L, 2] 获取多步历史轨迹
            trajectory = trial_detail[:, 2:, :].permute(0, 2, 1).clone()
        elif seq_width == 6:
            # V5: target和key_frame被铺满，包含6行
            target_flat = trial_detail[:, 1, :]
            target_pos = target_flat.reshape(batch_size, -1, 2).clone()
            
            trajectory = trial_detail[:, 2:4, :].permute(0, 2, 1).clone()
            
            kf_flat = trial_detail[:, 4:6, :].permute(0, 2, 1).reshape(batch_size, -1, 2)
            key_frame_pos = kf_flat.clone()
        else:
            raise NotImplementedError("Unknown trial_detail sequence width.")

        # 3. 逆归一化 (如果在 prepare 时归一化过)
        shift_prefer_batch = pos_shift is not None
        mean, std, pos_shift_resolved = self._resolve_position_stats(
            device,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )
        if pos_shift_resolved is None:
            pos_shift_resolved = torch.zeros(2, device=device)
        if getattr(self, 'normalize_ae_input_env', False) and mean is not None and std is not None:
            prefer_batch = pos_mean is not None or pos_std is not None
            mean_x, mean_y = self._xy_from_stat(mean, batch_size, prefer_batch=prefer_batch, for_env=True)
            std_x, std_y = self._xy_from_stat(std, batch_size, prefer_batch=prefer_batch, for_env=True)
            shift_x, shift_y = self._xy_from_stat(
                pos_shift_resolved, batch_size, prefer_batch=shift_prefer_batch, for_env=True
            )

            # 逆归一化 barrier
            valid_mask_b = (barrier_pos.abs().sum(dim=-1, keepdim=True) > 0)
            barrier_pos[..., 0] = barrier_pos[..., 0] * std_x + mean_x + shift_x
            barrier_pos[..., 1] = barrier_pos[..., 1] * std_y + mean_y + shift_y
            barrier_pos[..., 2] = barrier_pos[..., 2] * std_x
            barrier_pos[..., 3] = barrier_pos[..., 3] * std_y
            barrier_pos = barrier_pos * valid_mask_b.float()

            # 逆归一化 target
            valid_mask_t = (target_pos.abs().sum(dim=-1, keepdim=True) > 0)
            target_pos[..., 0] = target_pos[..., 0] * std_x + mean_x + shift_x
            target_pos[..., 1] = target_pos[..., 1] * std_y + mean_y + shift_y
            target_pos = target_pos * valid_mask_t.float()
            
            if seq_width == 6:
                # 逆归一化 key_frame
                valid_mask_k = (key_frame_pos.abs().sum(dim=-1, keepdim=True) > 0)
                key_frame_pos[..., 0] = key_frame_pos[..., 0] * std_x + mean_x + shift_x
                key_frame_pos[..., 1] = key_frame_pos[..., 1] * std_y + mean_y + shift_y
                key_frame_pos = key_frame_pos * valid_mask_k.float()

        # 4. 生成底图 trial_map
        if seq_width == 6:
            rebuilt_map = self.get_trial_map(
                barrier_pos,
                target_pos,
                key_frame_pos=key_frame_pos,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
        else:
            rebuilt_map = self.get_trial_map(
                barrier_pos,
                target_pos,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )

        # 5. 将保存的 trajectory 轨迹所有点都画到图上
        # trajectory shape: [B, T, 2]
        T = trajectory.shape[1]
        for t in range(T):
            current_pos = trajectory[:, t, :].clone()
            
            valid_pos_mask = (current_pos.abs().sum(dim=-1) > 0)
            
            if valid_pos_mask.any():
                # 为了防止被判断为 padding (全0) 的位置被 update_position 画在原点，
                # 给失效的点赋一个非常远的坐标（如 9999），使其在画布外安全抛弃。
                current_pos[~valid_pos_mask] = 9999.0
                
                # 画出所有记录过的光标点
                rebuilt_map = self.update_position(
                    rebuilt_map,
                    current_pos,
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    pos_shift=pos_shift,
                )

        return rebuilt_map

    def reconstruct_trial_map_with_positions(self, trial_detail, position_list):
        """
        从 trial_detail 提取环境（barrier, target），忽略其包含的 position，
        使用提供的 position_list 绘制轨迹，并根据点在 list 中的位置改变颜色（亮度）。
        """
        batch_size = trial_detail.shape[0]
        seq_width = trial_detail.shape[1]
        device = trial_detail.device

        # 1. 提取并还原 barrier_pos [B, 9, 4]
        barrier_flat = trial_detail[:, 0, :36]
        barrier_pos = barrier_flat.reshape(batch_size, 9, 4).clone()

        # 2. 提取并还原 target_pos
        if seq_width == 3 or seq_width == 4:
            target_flat = trial_detail[:, 1, :]
            target_pos = target_flat.reshape(batch_size, -1, 2).clone()
            key_frame_pos = None
        elif seq_width == 6:
            target_flat = trial_detail[:, 1, :]
            target_pos = target_flat.reshape(batch_size, -1, 2).clone()
            
            kf_flat = trial_detail[:, 4:6, :].permute(0, 2, 1).reshape(batch_size, -1, 2)
            key_frame_pos = kf_flat.clone()
        else:
            raise NotImplementedError("Unknown trial_detail sequence width.")

        # 3. 逆归一化环境
        if getattr(self, 'normalize_ae_input_env', False) and self.trial_map_pos_mean is not None:
            mean = self.trial_map_pos_mean.to(device)
            std = self.trial_map_pos_std.to(device)
            
            if mean.dim() == 1 and mean.shape[0] >= 2:
                mean_x, mean_y = mean[0], mean[1]
                std_x, std_y = std[0], std[1]
            else:
                mean_x, mean_y = mean, mean
                std_x, std_y = std, std

            valid_mask_b = (barrier_pos.abs().sum(dim=-1, keepdim=True) > 0)
            barrier_pos[..., 0] = barrier_pos[..., 0] * std_x + mean_x
            barrier_pos[..., 1] = barrier_pos[..., 1] * std_y + mean_y
            barrier_pos[..., 2] = barrier_pos[..., 2] * std_x
            barrier_pos[..., 3] = barrier_pos[..., 3] * std_y
            barrier_pos = barrier_pos * valid_mask_b.float()

            valid_mask_t = (target_pos.abs().sum(dim=-1, keepdim=True) > 0)
            target_pos[..., 0] = target_pos[..., 0] * std_x + mean_x
            target_pos[..., 1] = target_pos[..., 1] * std_y + mean_y
            target_pos = target_pos * valid_mask_t.float()
            
            if seq_width == 6:
                valid_mask_k = (key_frame_pos.abs().sum(dim=-1, keepdim=True) > 0)
                key_frame_pos[..., 0] = key_frame_pos[..., 0] * std_x + mean_x
                key_frame_pos[..., 1] = key_frame_pos[..., 1] * std_y + mean_y
                key_frame_pos = key_frame_pos * valid_mask_k.float()

        # 4. 生成底图
        if seq_width == 6:
            rebuilt_map = self.get_trial_map(barrier_pos, target_pos, key_frame_pos=key_frame_pos)
        else:
            rebuilt_map = self.get_trial_map(barrier_pos, target_pos)

        # 5. 画 position_list
        is_list = isinstance(position_list, list)
        T = len(position_list) if is_list else position_list.shape[1]

        H, W = self.trial_map_height, self.trial_map_width
        pos_shift = self.trial_map_pos_shift.to(device)

        y_grid, x_grid = self._get_coordinate_grid(H, W, device)
        y_grid = y_grid.unsqueeze(0)
        x_grid = x_grid.unsqueeze(0)

        for t in range(T):
            if is_list:
                current_pos = position_list[t].clone()
            else:
                current_pos = position_list[:, t, :].clone()
            
            valid_pos_mask = (current_pos.abs().sum(dim=-1) > 0)
            
            if not valid_pos_mask.any():
                continue
                
            current_pos[~valid_pos_mask] = 9999.0
            
            cx = current_pos[:, 0]
            cy = current_pos[:, 1]
            cx = cx * self.trial_map_pos_std + self.trial_map_pos_mean
            cx = cx + pos_shift[0]
            
            cy = cy * self.trial_map_pos_std + self.trial_map_pos_mean
            cy = cy + pos_shift[1]
            
            scale = self.trial_map_target_scale
            x_start = cx - scale
            x_end = cx + scale
            y_start = cy - scale
            y_end = cy + scale
            
            c_start = ((x_start - self.x_min) / self.resolution_x).long().clamp(0, W)
            c_end_raw = ((x_end - self.x_min) / self.resolution_x).long()
            c_end = torch.maximum(c_end_raw, c_start + 1).clamp(0, W)
            
            r_start = ((y_start - self.y_min) / self.resolution_y).long().clamp(0, H)
            r_end_raw = ((y_end - self.y_min) / self.resolution_y).long()
            r_end = torch.maximum(r_end_raw, r_start + 1).clamp(0, H)
            
            c_start_exp = c_start.unsqueeze(-1).unsqueeze(-1)
            c_end_exp = c_end.unsqueeze(-1).unsqueeze(-1)
            r_start_exp = r_start.unsqueeze(-1).unsqueeze(-1)
            r_end_exp = r_end.unsqueeze(-1).unsqueeze(-1)
            
            in_position = (
                    (x_grid >= c_start_exp) & (x_grid < c_end_exp) &
                    (y_grid >= r_start_exp) & (y_grid < r_end_exp)
            )
            
            # 使用列表索引决定颜色渐变系数: 从 0.0 开始, 到 1.0 结束
            alpha = t / max(1, T - 1)
            
            dtype = rebuilt_map.dtype
            if self.multi_channel_map:
                # 定义渐变: 从 黄色 (1, 1, 0) 一直渐变到 蓝色 (0, 0, 1)
                # 这样初始的动作就是黄色的，结束的地方就是纯蓝色的，以此类推呈现平滑的颜色转移
                color_r = 1.0 - alpha
                color_g = 1.0 - alpha
                color_b = alpha
                
                rebuilt_map[:, 0, ...] = torch.where(in_position, torch.tensor(color_r, device=device, dtype=dtype), rebuilt_map[:, 0, ...])
                rebuilt_map[:, 1, ...] = torch.where(in_position, torch.tensor(color_g, device=device, dtype=dtype), rebuilt_map[:, 1, ...])
                rebuilt_map[:, 2, ...] = torch.where(in_position, torch.tensor(color_b, device=device, dtype=dtype), rebuilt_map[:, 2, ...])
            else:
                # 如果是单通道底图（覆盖模式），只做亮度的从暗到亮的变化
                color_value = 0.2 + 0.8 * alpha
                rebuilt_map[:, 0, ...] = torch.where(in_position, torch.tensor(color_value, device=device, dtype=dtype), rebuilt_map[:, 0, ...])

        return rebuilt_map

    def prepare_AE_inputV5(self, barrier_pos, target_pos, key_frame_pos, len=36, target_add=False,
                           pos_mean=None, pos_std=None, pos_shift=None):
        batch_size = barrier_pos.shape[0]
        # barrier最小就是（4，9）
        assert len >= 36, "AE input length should be at least 36"

        if isinstance(target_add, int) and target_add > 0:
            target_pos = self._add_synthetic_targets(
                barrier_pos,
                target_pos,
                target_add,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )

        barrier_pos, target_pos = self._normalize_ae_env_features(
            barrier_pos,
            target_pos,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )

        trial_detail = torch.zeros((batch_size, 6, len),
                                   device=barrier_pos.device)

        self._write_flat_features(trial_detail, 0, barrier_pos, slot_len=36)

        # target_pos复制填充 (按batch内最长非零长度)
        max_target_len = 0
        target_flat_list = []
        for i in range(batch_size):
            t_pos = target_pos[i]
            valid_mask = (t_pos.abs().sum(dim=-1) > 0)
            valid_targets = t_pos[valid_mask]
            
            # 如果全零，加入一个0填充避免错误
            if valid_targets.shape[0] == 0:
                valid_targets = torch.zeros((1, 2), device=target_pos.device)
                
            max_target_len = max(max_target_len, valid_targets.numel())
            target_flat_list.append(valid_targets.reshape(-1))
            
        for i in range(batch_size):
            t_flat = target_flat_list[i]
            if max_target_len > 0:
                t_flat = torch.nn.functional.pad(t_flat, (0, max_target_len - t_flat.numel()))
                repeats = (len + max_target_len - 1) // max_target_len
                trial_detail[i, 1, :] = t_flat.repeat(repeats)[:len]

        # key_frame_pos 处理（归一化）
        if key_frame_pos is not None:
            mean, std, pos_shift_resolved = self._resolve_position_stats(
                key_frame_pos.device,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
            if getattr(self, 'normalize_ae_input_env', False) and mean is not None and std is not None:
                device = key_frame_pos.device
                if pos_shift_resolved is None:
                    pos_shift_resolved = torch.zeros(2, device=device)
                batch_size = key_frame_pos.shape[0]
                prefer_batch = pos_mean is not None or pos_std is not None
                shift_prefer_batch = pos_shift is not None
                mean_x, mean_y = self._xy_from_stat(mean, batch_size, prefer_batch=prefer_batch, for_env=True)
                std_x, std_y = self._xy_from_stat(std, batch_size, prefer_batch=prefer_batch, for_env=True)
                shift_x, shift_y = self._xy_from_stat(
                    pos_shift_resolved, batch_size, prefer_batch=shift_prefer_batch, for_env=True
                )
                
                valid_mask = (key_frame_pos.abs().sum(dim=-1, keepdim=True) > 0)
                norm_key_frame_pos = key_frame_pos.clone()
                norm_key_frame_pos[..., 0] = (norm_key_frame_pos[..., 0] - shift_x - mean_x) / std_x
                norm_key_frame_pos[..., 1] = (norm_key_frame_pos[..., 1] - shift_y - mean_y) / std_y
                key_frame_pos = norm_key_frame_pos * valid_mask.float()
            
            # 按batch内最长非零长度
            max_kf_len = 0
            kf_flat_list = []
            for i in range(batch_size):
                kf_pos = key_frame_pos[i]
                valid_mask = (kf_pos.abs().sum(dim=-1) > 0)
                valid_kfs = kf_pos[valid_mask]
                
                if valid_kfs.shape[0] == 0:
                    valid_kfs = torch.zeros((1, 2), device=key_frame_pos.device)
                    
                max_kf_len = max(max_kf_len, valid_kfs.numel())
                kf_flat_list.append(valid_kfs.reshape(-1))
                
            for i in range(batch_size):
                k_flat = kf_flat_list[i]
                if max_kf_len > 0:
                    k_flat = torch.nn.functional.pad(k_flat, (0, max_kf_len - k_flat.numel()))
                    repeats = (len + max_kf_len - 1) // max_kf_len
                    # 放入两行(例如第4,5行, trial_detail[i, 4]为x, [i, 5]为y)
                    repeated = k_flat.repeat(repeats)[:len]
                    # 由于是x,y交替，我们可以把x和y分别放入第4行和第5行，或者像V4轨迹那样：
                    # 这里用户说“新建2行用于放置KeyFrame坐标”
                    # 假设把重复后的x放在第4行，y放在第5行
                    # 或者像 V4 第2、第3行那样：第4行为连续x, 第5行为连续y？
                    # 直接把平展打平的数据放入一行即可？不，用户说“新建2行”。
                    # 所以先把 repeated view成 (-1, 2)，然后提 x 和 y
                    # 或者如果是扁平的 [x0, y0, x1, y1...]，可以直接取偶数位和奇数位
                    pass
                    repeated_2d = k_flat.repeat(repeats*2)[:len*2].view(-1, 2)
                    trial_detail[i, 4, :] = repeated_2d[:len, 0]
                    trial_detail[i, 5, :] = repeated_2d[:len, 1]

        return trial_detail

    def upadta_AE_inputV5(self, trial_detail, position):
        batch_size = trial_detail.shape[0]
        seq_len = trial_detail.shape[2]

        # trial_detail=trial_detail.detach()
        # Avoid in-place modification of the input tensor for autograd safety
        next_trial_detail = trial_detail.clone().detach()

        # 左移 (Shift Left): 舍弃最左边2个，整体左移 - 注意对于V5(位置依然是通道2和3)
        next_trial_detail[:, 2:4, :-1] = trial_detail[:, 2:4, 1:]

        # 追加到末尾
        next_trial_detail[:, 2:4, -1] = position[:, :2]

        return next_trial_detail


def get_show_trial_map(position, barrier_pos, target_pos, title="Single Trial Environment"):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np

    if isinstance(position, torch.Tensor):
        position = position.detach().cpu().numpy()
    if isinstance(barrier_pos, torch.Tensor):
        barrier_pos = barrier_pos.detach().cpu().numpy()
    if isinstance(target_pos, torch.Tensor):
        target_pos = target_pos.detach().cpu().numpy()

    # 统一转换成二维以便迭代
    if barrier_pos.ndim == 1:
        barrier_pos = barrier_pos[np.newaxis, :]
    if target_pos.ndim == 1:
        target_pos = target_pos[np.newaxis, :]

    fig, ax = plt.subplots(figsize=(6, 6))

    if barrier_pos.ndim == 2:
        for b in barrier_pos:
            if len(b) >= 4:
                cx, cy, hw, hh = b[:4]
                if hw == 0 and hh == 0: continue
                ax.add_patch(patches.Rectangle((cx - hw, cy - hh), hw * 2, hh * 2, facecolor='gray', alpha=0.5))

    if target_pos.ndim == 2:
        for t in target_pos:
            if len(t) >= 2:
                tx, ty = t[:2]
                if np.abs(tx) < 1e-5 and np.abs(ty) < 1e-5: continue
                # 如果坐标是NaN或者很大的数
                if np.isnan(tx) or np.isnan(ty): continue
                ax.add_patch(patches.Circle((tx, ty), radius=5, color='green', alpha=0.8, zorder=4))
    
    # Debug: Text on plot if empty
    if len(target_pos) == 0 or (len(target_pos) > 0 and (np.abs(target_pos[0][:2]) < 1e-5).all()):
        ax.text(0, 180, f"Debug Target: {target_pos.shape}", color='red')

    if position.ndim == 1:
        ax.scatter(position[0], position[1], color='red', marker='*', s=100, label="Cursor")
    elif position.ndim == 2 and position.shape[0] > 0:
        # 使用颜色渐变绘制散点以表示时间变化
        T = position.shape[0]
        time_steps = np.linspace(0, 1, T)
        
        # 为了轨迹连贯，底层依然画一条淡淡的灰色线条
        ax.plot(position[:, 0], position[:, 1], color='gray', linestyle='-', linewidth=1, alpha=0.3)
        
        # 根据时间添加渐变色散点 mapping
        sc = ax.scatter(position[:, 0], position[:, 1], c=time_steps, cmap='plasma', s=15, alpha=0.8)
        cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Time Progression')

        # 将起点和终点特殊标记
        ax.scatter(position[0, 0], position[0, 1], color='blue', marker='o', s=60, label="Start", zorder=5)
        ax.scatter(position[-1, 0], position[-1, 1], color='red', marker='*', s=100, label="End", zorder=5)

    ax.set_xlim([-200, 200])
    ax.set_ylim([-200, 200])
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.legend(loc='upper right')
    plt.grid()
    plt.show()


def convert_dict_labels_to_list(labels):
    """
    将标签字典转换为列表。
    检查字典中每个值的形状是否一致（第0维长度相同）。
    返回一个列表，列表长度为原本字典中值的长度。
    列表中的每个元素是一个字典，包含该索引对应的所有键值对。
    """
    if not isinstance(labels, dict):
        return labels

    keys = list(labels.keys())
    if not keys:
        return []

    # 获取第0维的长度
    length = len(labels[keys[0]])

    # 检查所有值的第0维长度是否一致
    for key in keys[1:]:
        if len(labels[key]) != length:
            raise ValueError(f"Key '{key}' has length {len(labels[key])}, but expected {length}.")

    # 转换为列表
    labels_list = []
    for i in range(length):
        item = {key: labels[key][i] for key in keys}
        labels_list.append(item)

    return labels_list


def preprocess_neural_data(spike_train, fs_original=250, bin_width=None, smooth_tau=0.020,
                           time_segments=None):
    """
    对神经脉冲数据进行预处理：直接平滑 (不分箱)，保持原始长度。

    参数:
    spike_train: (N, C) 数组，原始脉冲序列 (0或1)。
    fs_original: 原始采样率 (Hz)，默认为 250。
    bin_width: (已弃用) 目标分箱宽度。为了保持接口兼容保留，但不使用。
    smooth_tau: 低通滤波时间常数 (秒)，默认为 0.020 (20ms)。
    time_segments: 可选，形状为 (num_trials, 2)，每行是闭区间 [start, end]。
                   传入时会在每个 trial 起点重置滤波状态，避免跨 trial 平滑残留。

    返回:
    smoothed_rates: (N, C) 数组，预处理后的平滑发放率，长度与输入一致。
    """
    # 平滑逻辑已统一到 keyframe_smoothing.smooth_spike_train；这里保持原有
    # MAZE 语义（闭区间 trial、y0=alpha*x0 的零初值、换算为 Hz、gap 置零、
    # float64 输出），仅委托计算。bin_width 保持弃用（不影响结果）。
    try:
        from .keyframe_smoothing import smooth_spike_train
    except ImportError:
        from neural_bat.getData.keyframe_smoothing import smooth_spike_train

    alpha = 1 - np.exp(-(1.0 / fs_original) / smooth_tau)
    print(f"正在进行平滑 (Smoothing)... 时间常数: {smooth_tau}s, Alpha: {alpha:.4f}, 原始采样率: {fs_original}Hz")

    return smooth_spike_train(
        spike_train,
        fs_original=fs_original,
        smooth_tau=smooth_tau,
        time_segments=time_segments,
        scope="per_trial" if time_segments is not None else "whole",
        end_inclusive=True,
        init_mode="zero",
        to_hz=True,
        gap_fill="zero",
        out_dtype=np.float64,
    )


def plot_trial_map_trajectory(position, barrier_pos, target_pos, segments, trial_index_for_show=0, title="Trial Map Trajectory", figsize=(8, 8), dpi=100, key_frame_pos=None, pos_offset=(0, 35), auto_lim=False, xlim=None, ylim=None, auto_lim_scope="all"):
    """
    绘制每个trial的地图（包括障碍物、目标）以及该trial的运动轨迹。

    参数:
    position: (Total_T, D) 整个数据的轨迹位置，通常为 (x, y)
    barrier_pos: pd.Series 或 list, 长度为 trial数。每个元素包含该trial的障碍物信息。
                 每个障碍物通常是 [x, y, w/2, h/2]。
    target_pos: pd.Series 或 list, 长度为 trial数。每个元素包含该trial的目标信息。
                每个目标通常是 [x, y]。
    segments: (N_trials, 2) 分段信息，每行是 [start_index, end_index]
    trial_index_for_show: 要显示的trial索引，可以是单个int或int列表

    坐标范围控制（优先级从高到低）：
    xlim, ylim: 显式统一范围 (min, max)。若给出则所有 trial 强制使用该范围（含 pos_offset 后的坐标系），
                最优先，覆盖 auto_lim。可只给其一，另一个回退到 auto_lim / 固定范围。
    auto_lim:   True 时按数据自适应计算一个正方 box，所有 trial 共用（x/y 跨度一致）。
    auto_lim_scope: auto_lim 的取值范围来源，"all"=基于整个 position（默认，旧行为），
                    "shown"=仅基于本次显示的 trial 轨迹（让所显示的 trial 恰好铺满画面）。
    若 xlim/ylim 与 auto_lim 均未提供，则回退到固定范围 (-200, 200)（MAZE 像素空间）。

    注意：无论上述如何取值，最终会强制 xlim == ylim 且关于 0 对称，即取形如 (-H, H) 的正方形范围，
    使坐标原点 (0,0) 位于图像正中心，同时 H 覆盖原区间、不裁剪任一轴上的原始内容。
    """

    # helper
    def to_numpy(data):
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], torch.Tensor):
            # 处理 tensor 列表的情况
            try:
                return np.stack([d.detach().cpu().numpy() for d in data])
            except:
                # 形状不一致的情况
                return np.array([d.detach().cpu().numpy() for d in data], dtype=object)
        return np.array(data)

    pos_data = to_numpy(position)
    length, num_dims = pos_data.shape

    if num_dims < 2:
        print("Position data must be at least 2D to plot trajectory map.")
        return

    if isinstance(trial_index_for_show, int):
        trials_to_show = [trial_index_for_show]
    else:
        trials_to_show = trial_index_for_show

    # ===== 统一坐标范围（所有 trial 共用同一 x/y 范围）=====
    # 优先级：显式 xlim/ylim > auto_lim（自适应正方 box）> 固定 (-200, 200)。
    global_xlim = global_ylim = None
    if auto_lim:
        # 选取用于计算范围的点集：整个 position 或仅本次显示的 trial 轨迹
        if str(auto_lim_scope).lower() == "shown":
            segs = []
            for i in trials_to_show:
                if i >= len(segments):
                    continue
                start, end = int(segments[i][0]), int(segments[i][1])
                if start >= length:
                    continue
                real_end = min(end + 1, length)
                if real_end > start:
                    segs.append(pos_data[start:real_end, :2])
            box_pts = np.concatenate(segs, axis=0) if segs else pos_data[:, :2]
        else:
            box_pts = pos_data[:, :2]

        px = box_pts[:, 0] + pos_offset[0]
        py = box_pts[:, 1] + pos_offset[1]
        xmin, xmax = float(px.min()), float(px.max())
        ymin, ymax = float(py.min()), float(py.max())
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        half = max(xmax - xmin, ymax - ymin) / 2
        half = half * 1.1 + 1e-6  # 留 10% 边距，并防止退化为 0
        global_xlim = (cx - half, cx + half)
        global_ylim = (cy - half, cy + half)

    # 显式 xlim/ylim 覆盖 auto_lim / 固定范围
    final_xlim = tuple(xlim) if xlim is not None else global_xlim
    final_ylim = tuple(ylim) if ylim is not None else global_ylim

    # ===== 强制 xlim == ylim，且原点 (0,0) 居中 =====
    # 先各自解析出实际区间（None 回退到固定的 (-200, 200)），取并集统一 x/y，
    # 再以 0 为中心取对称区间 (-H, H)，使坐标原点 (0,0) 位于图像正中心，
    # 且 H 覆盖原区间、不裁剪任一轴上的原始内容。
    _rx = final_xlim if final_xlim is not None else (-200.0, 200.0)
    _ry = final_ylim if final_ylim is not None else (-200.0, 200.0)
    _half = max(abs(_rx[0]), abs(_rx[1]), abs(_ry[0]), abs(_ry[1]))
    final_xlim = final_ylim = (-_half, _half)

    for i in trials_to_show:
        if i >= len(segments):
            continue

        # 1. 获取当前trial的轨迹数据
        start, end = segments[i]
        start, end = int(start), int(end)

        # 边界检查
        if start >= length:
            continue
        real_end = min(end + 1, length)

        p_seg = pos_data[start:real_end]
        if len(p_seg) == 0:
            continue

        # 2. 获取当前trial的障碍物和目标信息
        # 判断 barrier_pos 是否是按时间步展开的 (Time-aligned) 还是按 Trial 组织的
        try:
            # 检查 barrier_pos 是否与 pos_data 长度一致 (Time-aligned)
            if hasattr(barrier_pos, '__len__') and len(barrier_pos) == length:
                cur_barriers = barrier_pos[start]
            else:
                cur_barriers = barrier_pos.iloc[i] if hasattr(barrier_pos, 'iloc') else barrier_pos[i]

            # 同理检查 target_pos
            if hasattr(target_pos, '__len__') and len(target_pos) == length:
                cur_targets = target_pos[start:real_end]
            else:
                cur_targets = target_pos.iloc[i] if hasattr(target_pos, 'iloc') else target_pos[i]
        except IndexError:
            print(f"Trial {i}: Barrier/Target info missing.")
            cur_barriers = []
            cur_targets = []
        
        cur_barriers = to_numpy(cur_barriers)
        cur_targets = to_numpy(cur_targets)

        # 创建画板
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        # 3. 绘制障碍物
        # 格式: [x, y, w/2, h/2] -> Rectangle center at (x,y), width=w, height=h
        # Matplotlib Rectangle takes (left, bottom), width, height
        # left = x - w/2, bottom = y - h/2, width = 2*w/2, height = 2*h/2

        # 障碍物可能是一个列表的列表，或者是一个numpy数组
        # 需要做一些兼容性处理
        barrier_list = []
        if isinstance(cur_barriers, (np.ndarray, list)):
            barrier_list = cur_barriers

        if len(barrier_list) > 0:
            # 如果是一维数组且长度为4，可能只有一个障碍物
            if isinstance(barrier_list, np.ndarray) and barrier_list.ndim == 1 and len(barrier_list) == 4:
                barrier_list = [barrier_list]

            for b in barrier_list:
                if len(b) >= 4:
                    cx, cy, half_w, half_h = b[:4]
                    
                    # 强制转换为 float，避免 Tensor 类型导致的绘图问题
                    cx, cy, half_w, half_h = float(cx), float(cy), float(half_w), float(half_h)

                    x_left = cx - half_w
                    y_bottom = cy - half_h
                    width = 2 * half_w
                    height = 2 * half_h

                    rect = patches.Rectangle(
                        (x_left, y_bottom), width, height,
                        linewidth=1.5, edgecolor='red', facecolor='none', hatch='//', alpha=0.7,
                        label='Barrier'  # Label trick to handle duplicate labels later
                    )
                    ax.add_patch(rect)

        # 4. 绘制目标
        # 格式: [x, y]
        target_list = []
        if isinstance(cur_targets, (np.ndarray, list)):
            target_list = cur_targets

        if len(target_list) > 0:
            # 如果是一维数组且长度为2，可能只有一个目标
            is_single = False
            if isinstance(target_list, np.ndarray) and target_list.ndim == 1 and len(target_list) >= 2:
                is_single = True
            elif isinstance(target_list, list) and len(target_list) >= 2 and isinstance(target_list[0], (int, float)):
                # list of numbers
                is_single = True

            if is_single:
                tx, ty = target_list[:2]
                if np.isfinite([tx, ty]).all() and (abs(float(tx)) + abs(float(ty)) > 1e-4):
                    ax.scatter(tx, ty, s=150, c='green', marker='*', label='Target', zorder=5)
            else:
                # Multiple targets
                t_arr = np.array(target_list)
                if t_arr.ndim >= 3 and t_arr.shape[-1] >= 2:
                    t_arr = t_arr.reshape(-1, t_arr.shape[-1])
                if t_arr.ndim == 2 and t_arr.shape[1] >= 2:
                    t_arr = t_arr[:, :2]
                    valid_mask = np.isfinite(t_arr).all(axis=1) & (np.abs(t_arr).sum(axis=1) > 1e-4)
                    t_arr = t_arr[valid_mask]
                    if len(t_arr) > 0:
                        t_arr = np.unique(t_arr, axis=0)
                        ax.scatter(t_arr[:, 0], t_arr[:, 1], s=150, c='green', marker='*', label='Target', zorder=5)

        # 5. 绘制关键帧 (Key Frames)
        if key_frame_pos is not None:
            cur_keyframes = None
            if hasattr(key_frame_pos, '__len__') and len(key_frame_pos) == length:
                cur_keyframes = key_frame_pos[start]
            else:
                try:
                    cur_keyframes = key_frame_pos.iloc[i] if hasattr(key_frame_pos, 'iloc') else key_frame_pos[i]
                except IndexError:
                    pass
            cur_keyframes = to_numpy(cur_keyframes)
            
            if cur_keyframes is not None and len(cur_keyframes) > 0:
                # 过滤掉全 0 或者接近 0 的 padding 数据
                try:
                    kf_valid = cur_keyframes[(np.abs(cur_keyframes).sum(axis=1) > 1e-4)]
                    # 同时过滤 NaN（auto_k 补齐的填充帧）
                    kf_valid = kf_valid[~np.isnan(kf_valid).any(axis=1)]
                    if len(kf_valid) > 0:
                        kf_x = kf_valid[:, 0] + pos_offset[0]
                        kf_y = kf_valid[:, 1] + pos_offset[1]
                        ax.scatter(kf_x, kf_y, s=120, c='purple', marker='X', label='Key Frames', zorder=6)
                except Exception as e:
                    print(f"Error plotting key frames for trial {i}: {e}")

        # 6. 绘制轨迹 (并加上偏移量)
        p_seg_x = p_seg[:, 0] + pos_offset[0]
        p_seg_y = p_seg[:, 1] + pos_offset[1]
        
        ax.plot(p_seg_x, p_seg_y, c='blue', alpha=0.8, linewidth=1.5, label='Trajectory')

        # 标记起点和终点
        ax.scatter(p_seg_x[0], p_seg_y[0], c='black', marker='o', s=50, label='Start', zorder=6)
        ax.scatter(p_seg_x[-1], p_seg_y[-1], c='magenta', marker='s', s=50, label='End', zorder=6)

        # 设置图表属性
        ax.set_title(f"{title} - Trial {i}")
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")

        # 设置坐标范围（所有 trial 共用同一正方形范围，且 xlim == ylim）
        ax.set_xlim(*final_xlim)
        ax.set_ylim(*final_ylim)

        ax.grid(True, linestyle='--', alpha=0.3)
        # ax.set_aspect('equal', adjustable='datalim')  # 保持比例
        ax.set_aspect('equal', adjustable='box')  # 保持比例，同时尊重xlim/ylim

        # 处理图例（去重）
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        if by_label:
            ax.legend(by_label.values(), by_label.keys(), loc='best')

        plt.tight_layout()
        plt.show()


def find_mismatch_batches(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    找到在batch维度(维度0)上a和b不相同的batch索引

    参数:
        a, b: 维度相同的tensor，假设第一个维度是batch维度

    返回:
        mismatch_indices: 包含不匹配batch索引的tensor
    """
    # 检查维度是否一致
    if a.shape != b.shape:
        raise ValueError(f"Tensors have different shapes: {a.shape} vs {b.shape}")

    # 方法1: 使用torch.ne()进行元素级比较，然后any()在batch内聚合
    # 这可以并行处理整个tensor
    mismatch_mask = torch.any(a != b, dim=tuple(range(1, a.dim())))

    # 方法2: 更高效的方法 - 使用torch.sum()和比较
    # 对于大tensor，这个方法有时更快
    # mismatch_mask = (a - b).abs().sum(dim=tuple(range(1, a.dim()))) > 0

    # 获取不匹配的batch索引
    mismatch_indices = torch.where(mismatch_mask)[0]

    return mismatch_indices
