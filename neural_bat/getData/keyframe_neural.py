import numpy as np
import torch
from .raw_data_process import MultiTaskDataset


def _safe_standardize_tensor(value, mean, std):
    if torch.is_tensor(std):
        zero_mask = torch.isclose(std, torch.zeros_like(std))
        safe_std = torch.where(zero_mask, torch.ones_like(std), std)
        return (value - mean) / safe_std
    elif std == 0:
        return value - mean
    return (value - mean) / std


def _normalize_predict_value_keys(predict_value):
    if predict_value is None:
        return set()
    if isinstance(predict_value, str):
        return {predict_value}
    try:
        return {str(value) for value in list(predict_value)}
    except TypeError:
        return {str(predict_value)}


_KEYFRAME_CURRENT_LABEL_FIELDS = {
    "key_frame_pos": ("position", "key_frame_current"),
    "key_frame_velocity": ("velocity", "key_frame_velocity_current"),
    "key_frame_acceleration": ("acceleration", "key_frame_acceleration_current"),
}


_KEYFRAME_ROLLING_LABEL_FIELDS = {
    "rolling_spatial_coords": ("position", "rolling_spatial_coords"),
    "rolling_velocity_coords": ("velocity", "rolling_velocity_coords"),
    "rolling_acceleration_coords": ("acceleration", "rolling_acceleration_coords"),
}


def _as_time_major_two_dim(value, total_len=None, name="value"):
    if isinstance(value, torch.Tensor):
        tensor = value.detach().clone().float()
    else:
        tensor = torch.as_tensor(value, dtype=torch.float32)

    if tensor.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(tensor.shape)}")
    if tensor.shape[1] == 2:
        out = tensor.contiguous()
    elif tensor.shape[0] == 2:
        out = tensor.T.contiguous()
    else:
        raise ValueError(f"{name} must have a coordinate dimension of 2, got {tuple(tensor.shape)}")

    if total_len is not None and out.shape[0] != int(total_len):
        raise ValueError(f"{name} length {out.shape[0]} does not match expected {int(total_len)}")
    return out


_KEYFRAME_CURRENT_ALIASES = {
    "key_frame_vel": "key_frame_velocity",
    "key_frame_acc": "key_frame_acceleration",
}


_KEYFRAME_ROLLING_ALIASES = {
    "rolling_vel_coords": "rolling_velocity_coords",
    "rolling_acc_coords": "rolling_acceleration_coords",
}


def normalize_predict_value_keys(predict_value):
    """复用 foundation 的 predict_value 归一化，保证字符串/list/None 的语义一致。"""
    return _normalize_predict_value_keys(predict_value)


def normalize_time_segments(time_segments, total_len=None, end_inclusive=False):
    """把各 loader 的 trial 片段统一转换为右开区间 [start, end)。

    C05/POYO 当前的 segment end 按闭区间使用，因此调用方应传
    end_inclusive=True；RTT 已经是右开区间，保持默认 False。
    """
    segments = np.asarray(time_segments, dtype=int).reshape(-1, 2).copy()
    if segments.size == 0:
        return segments
    if end_inclusive:
        segments[:, 1] += 1
    if total_len is not None:
        total_len = int(total_len)
        segments[:, 0] = np.clip(segments[:, 0], 0, total_len)
        segments[:, 1] = np.clip(segments[:, 1], 0, total_len)
    return segments[segments[:, 1] > segments[:, 0]]


def _as_tensor_float(value):
    """复制输入并转为 float tensor，避免后续对原始数据做原地修改。"""
    if isinstance(value, torch.Tensor):
        return value.detach().clone().float()
    return torch.as_tensor(value, dtype=torch.float32)


def _target_by_time(target_pos, total_len):
    """把 RTT 等数据源中的 target 坐标统一对齐为逐时刻 [T, 2]。"""
    target_tensor = _as_tensor_float(target_pos)
    if target_tensor.ndim != 2:
        raise ValueError(f"target_pos must be 2D, got shape {tuple(target_tensor.shape)}")
    if target_tensor.shape[0] == total_len and target_tensor.shape[1] >= 2:
        return target_tensor[:, :2].contiguous()
    if target_tensor.shape[1] == total_len and target_tensor.shape[0] >= 2:
        return target_tensor[:2].T.contiguous()
    if target_tensor.shape[0] == 2:
        return target_tensor.T.contiguous()[:total_len]
    if target_tensor.shape[1] == 2:
        return target_tensor.contiguous()[:total_len]
    raise ValueError(f"target_pos must have a coordinate dimension of 2, got {tuple(target_tensor.shape)}")


def build_non_maze_trial_environment(
    total_len,
    time_segments=None,
    target_pos=None,
    barrier_slots=9,
    target_slots=3,
    end_inclusive=False,
):
    """为非 MAZE 数据构造 trial_map 兼容的环境字段。

    非 MAZE 数据没有障碍物地图，因此 barrier_pos 固定为全零 [T, 9, 4]。
    target_pos 只有 RTT 有真实坐标；C05/POYO 传入 None 时保持全零 [T, 3, 2]。
    若给定 time_segments，则只在有效 trial 片段内填 target，避免尾部 padding
    或无效区间被误当作真实目标。
    """
    total_len = int(total_len)
    barrier_slots = max(1, int(barrier_slots))
    target_slots = max(1, int(target_slots))
    barrier_pos = torch.zeros(total_len, barrier_slots, 4, dtype=torch.float32)
    aligned_target_pos = torch.zeros(total_len, target_slots, 2, dtype=torch.float32)

    if target_pos is None or total_len <= 0:
        return barrier_pos, aligned_target_pos

    # slot 0 承载真实 target，其余 slot 保持 0，用来兼容 MAZE 的多目标接口形状。
    target_by_time = _target_by_time(target_pos, total_len)
    if target_by_time.shape[0] < total_len:
        pad_len = total_len - int(target_by_time.shape[0])
        target_by_time = torch.cat(
            [target_by_time, torch.zeros(pad_len, 2, dtype=target_by_time.dtype)],
            dim=0,
        )
    target_by_time = target_by_time[:total_len]

    if time_segments is None:
        aligned_target_pos[:, 0, :] = target_by_time
        return barrier_pos, aligned_target_pos

    for start, end in normalize_time_segments(
        time_segments,
        total_len=total_len,
        end_inclusive=end_inclusive,
    ):
        start = int(start)
        end = int(end)
        if end <= start:
            continue
        aligned_target_pos[start:end, 0, :] = target_by_time[start:end]

    return barrier_pos, aligned_target_pos


def convert_dict_to_list(value):
    """把 time-major dict-of-tensor 转成 MultiTaskDataset 需要的 list-of-dict。"""
    if not isinstance(value, dict):
        return value

    keys = list(value.keys())
    if not keys:
        return []
    length = len(value[keys[0]])
    for key in keys[1:]:
        if len(value[key]) != length:
            raise ValueError(f"Key '{key}' has length {len(value[key])}, but expected {length}.")

    return [{key: value[key][idx] for key in keys} for idx in range(length)]


def clone_to_dtype(value, dtype):
    """复制单个字段并转换 dtype，避免 Dataset 内部引用外部可变张量。"""
    if isinstance(value, torch.Tensor):
        return value.clone().to(dtype=dtype)
    return torch.as_tensor(value, dtype=dtype)


def clone_input_to_dtype(data, dtype):
    """递归处理 tensor/list/dict 三种输入形态，保持旧 tensor 路径兼容。"""
    if isinstance(data, list):
        processed = []
        for sample in data:
            if isinstance(sample, dict):
                processed.append({
                    key: clone_to_dtype(value, dtype)
                    for key, value in sample.items()
                })
            else:
                processed.append(clone_to_dtype(sample, dtype))
        return processed
    if isinstance(data, dict):
        return {
            key: clone_to_dtype(value, dtype)
            for key, value in data.items()
        }
    return clone_to_dtype(data, dtype)


def wrap_trial_map_inputs(spikes, barrier_pos, target_pos, extra_fields=None):
    """把 spikes 与环境字段包装成 trial_map 模型使用的统一 dict 输入。"""
    wrapped = {
        "spikes": spikes,
        "barrier_pos": barrier_pos,
        "target_pos": target_pos,
    }
    if extra_fields:
        wrapped.update(extra_fields)
    return wrapped


def repeat_env_if_needed(env_tensor, expected_len):
    """对 mix-trial 等重复采样场景补齐环境字段长度。

    有些 loader 会把同一段数据拼接两遍增强样本，此时环境字段也需要同步重复。
    其他长度不匹配通常意味着索引链路有问题，直接报错更安全。
    """
    if env_tensor.shape[0] == expected_len:
        return env_tensor
    if env_tensor.shape[0] * 2 == expected_len:
        return torch.cat((env_tensor, env_tensor), dim=0)
    raise ValueError(
        f"Environment length {env_tensor.shape[0]} does not match input length {expected_len}."
    )


def slice_time_major(data, start, end):
    """对 tensor 或 dict 的所有 time-major 字段做相同时间切片。"""
    if isinstance(data, dict):
        return {key: slice_time_major(value, start, end) for key, value in data.items()}
    return data[int(start):int(end)]


def add_sample_axis(data):
    """给单个连续测试片段补 batch 维，dict 中每个字段同步处理。"""
    if isinstance(data, dict):
        return {key: add_sample_axis(value) for key, value in data.items()}
    return data.unsqueeze(0)


def stack_sequence(values):
    """堆叠 tensor 序列；若元素是 dict，则逐字段堆叠。"""
    if not values:
        return []
    first = values[0]
    if isinstance(first, dict):
        return {
            key: stack_sequence([value[key] for value in values])
            for key in first.keys()
        }
    return torch.stack(values)


def cat_sequence(values, dim=0):
    """拼接 tensor 序列；若元素是 dict，则逐字段拼接。"""
    if not values:
        return []
    first = values[0]
    if isinstance(first, dict):
        return {
            key: cat_sequence([value[key] for value in values], dim=dim)
            for key in first.keys()
        }
    return torch.cat(values, dim=dim)


def add_keyframe_fields(dst, source_dataset, allowed_keys, label_stats=None):
    """从数据集对象复制关键帧字段到 labels 或 trial_map extra inputs。

    source_dataset 需要已经运行 generate_key_frame_fields_from_neural()。
    当前关键帧位置/速度/加速度使用“当前关键帧”字段；rolling 字段会展平为
    [T, 4]，与 foundation/MAZE 输出链路保持一致。label_stats 用于在基础
    label 已经 z-score 后，同步标准化 key_frame_* 字段。
    """
    if not isinstance(dst, dict):
        return

    allowed_keys = set(allowed_keys or [])
    for out_key, (base_key, attr_name) in _KEYFRAME_CURRENT_LABEL_FIELDS.items():
        aliases = {alias for alias, canonical in _KEYFRAME_CURRENT_ALIASES.items() if canonical == out_key}
        if out_key not in allowed_keys and not (allowed_keys & aliases):
            continue
        if not hasattr(source_dataset, attr_name):
            continue
        # NaN/Inf 一律置零，保持与 foundation 关键帧 fallback 行为一致。
        value = torch.nan_to_num(
            getattr(source_dataset, attr_name).clone().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if label_stats is not None and base_key in label_stats:
            mean, std = label_stats[base_key]
            value = _safe_standardize_tensor(value, mean, std)
        dst[out_key] = value
        for alias in aliases:
            if alias in allowed_keys:
                dst[alias] = value

    for out_key, (base_key, attr_name) in _KEYFRAME_ROLLING_LABEL_FIELDS.items():
        aliases = {alias for alias, canonical in _KEYFRAME_ROLLING_ALIASES.items() if canonical == out_key}
        if out_key not in allowed_keys and not (allowed_keys & aliases):
            continue
        if not hasattr(source_dataset, attr_name):
            continue
        # rolling_* 原始形状通常是 [T, horizon, 2]；模型侧约定展平成 [T, horizon*2]。
        value = torch.nan_to_num(
            getattr(source_dataset, attr_name).clone().float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if label_stats is not None and base_key in label_stats:
            mean, std = label_stats[base_key]
            value = _safe_standardize_tensor(value, mean, std)
        value = value.reshape(value.shape[0], -1)
        dst[out_key] = value
        for alias in aliases:
            if alias in allowed_keys:
                dst[alias] = value

    if "temporal_confidence" in allowed_keys and hasattr(source_dataset, "temporal_confidence"):
        # temporal_confidence 是每个时间点一个标量，统一补成 [T, 1]。
        dst["temporal_confidence"] = torch.nan_to_num(
            source_dataset.temporal_confidence.clone().float().reshape(-1, 1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )


def build_trial_map_extra_fields(
    source_dataset,
    indices,
    expected_len,
    predict_value,
    enabled=False,
    label_stats=None,
    truncate_len=None,
):
    """为 trial_map 输入侧构造可选关键帧反馈字段。

    labels 侧的 key_frame_* 用于监督；trial_map 输入侧的这些字段用于把关键帧
    信息一并作为反馈输入。indices 是当前 train/val/test 切分后的时间索引。
    """
    if not enabled:
        return {}

    full_fields = {}
    input_keys = normalize_predict_value_keys(predict_value) | {
        "key_frame_pos",
        "rolling_spatial_coords",
        "temporal_confidence",
    }
    add_keyframe_fields(
        full_fields,
        source_dataset,
        input_keys,
        label_stats=label_stats,
    )

    split_fields = {}
    for key, value in full_fields.items():
        split_value = value[indices]
        if truncate_len is not None:
            split_value = split_value[:truncate_len]
        split_fields[key] = repeat_env_if_needed(split_value, expected_len)
    return split_fields


def to_multitask_dataset(
    data,
    labels,
    dtype=torch.float32,
    derive_v2_aux=False,
    trial_map=False,
    pos_mean=None,
    pos_std=None,
    pos_shift=(0, 0),  # 默认不加 shift；(0,35) 偏移仅 MAZE 显式传入
    canvas_mode="fixed",       # "fixed"=旧 ±200；"sigma"=物理自适应；"normalized"=共享 z-score 画布
    canvas_n_sigma=4.0,        # sigma/normalized 模式画布半宽
    canvas_target_px=3.0,      # sigma/normalized 模式 target/cursor 方块像素半径
    cursor_interp=1,           # cursor 相邻步插值补点数（1=不插值）
    velocity_mean=None,
    velocity_std=None,
    data_augmentation_kwargs=None,
):
    """统一 tensor 与 dict 输入的 Dataset 构造。

    trial_map=True 时，输入通常是 dict-of-time-tensor，需要先转为 list-of-dict
    才能交给 MultiTaskDataset；旧的纯 tensor 路径仍返回 TensorDataset。
    """
    if isinstance(data, dict):
        data = convert_dict_to_list(data)
    if isinstance(labels, dict):
        labels = convert_dict_to_list(labels)

    if isinstance(data, list) or isinstance(labels, list):
        dataset = MultiTaskDataset(
            clone_input_to_dtype(data, dtype),
            clone_input_to_dtype(labels, dtype) if isinstance(labels, list) else labels,
            derive_v2_aux=derive_v2_aux,
        )
        if trial_map:
            dataset.add_detailed(
                pos_mean, pos_std, pos_shift,
                canvas_mode=canvas_mode,
                canvas_n_sigma=canvas_n_sigma,
                canvas_target_px=canvas_target_px,
                cursor_interp=cursor_interp,
                velocity_mean=velocity_mean,
                velocity_std=velocity_std,
            )
        if data_augmentation_kwargs:
            dataset.add_data_augmentation(**data_augmentation_kwargs)
        return dataset

    data = data.clone().to(dtype=dtype)
    labels = labels.clone().to(dtype=dtype)
    return torch.utils.data.TensorDataset(data, labels)
