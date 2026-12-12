import logging


import math


import re


from pathlib import Path


import h5py


import numpy as np


import stork


import torch


from .raw_data_process import add_feedback_future_targets


from .keyframe_neural import (
    add_keyframe_fields,
    add_sample_axis,
    build_non_maze_trial_environment,
    build_trial_map_extra_fields,
    cat_sequence,
    convert_dict_to_list,
    normalize_predict_value_keys,
    repeat_env_if_needed,
    slice_time_major,
    stack_sequence,
    to_multitask_dataset,
    wrap_trial_map_inputs,
    _safe_standardize_tensor,
)


logger = logging.getLogger(__name__)


SUCCESS_RESULT_CODE = 82


DEFAULT_CANONICAL_CHANNELS = 96


TARGET_MIN_NORM = 1e-6


TARGET_RADIUS_MULTIPLIER = 4.0


TARGET_AFFINE_MIN_PAIRS = 8


TARGET_AFFINE_MAX_ITERATIONS = 20


TARGET_AFFINE_HUBER_DELTA = 1.5


TARGET_AFFINE_CONVERGENCE_TOLERANCE = 1e-6


TARGET_OFFSET_MAX_NORMALIZED_RESIDUAL = 0.25


TARGET_OFFSET_MIN_RESIDUAL_RATIO = 2.0


GOOD_EMG_NAMES = [
    "EMG_ECRb",
    "EMG_ECRl",
    "EMG_ECU",
    "EMG_EDCr",
    "EMG_FCR",
    "EMG_FCU",
    "EMG_FDP",
]


PREDICT_VALUE_SOURCES = {
    "velocity": "velocity",
    "curs_v": "velocity",
    "position": "position",
    "curs_p": "position",
    "acceleration": "acceleration",
    "curs_a": "acceleration",
    "force": "force",
    "emg": "emg",
}


KEYFRAME_PREFIXES = (
    "key_frame",
    "rolling_",
    "temporal_confidence",
)


def _position_xy_stats(position):
    pos = torch.as_tensor(position, dtype=torch.float32)
    if pos.ndim == 1:
        pos = pos.reshape(-1, 2)
    pos = pos[..., :2].reshape(-1, 2)
    mean = pos.mean(dim=0)
    std = pos.std(dim=0)
    std = torch.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0)
    std = torch.where(torch.abs(std) < 1e-8, torch.ones_like(std), std)
    return mean.detach().clone(), std.detach().clone()


def _normalize_target_trial_offset(value):
    """将配置值规范为显式整数或 ``"auto"``。"""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "auto":
            return "auto"
        try:
            return int(normalized)
        except ValueError as exc:
            raise ValueError(
                f"target_trial_offset 必须是整数或 'auto'，当前值为 {value!r}。"
            ) from exc

    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    raise ValueError(f"target_trial_offset 必须是整数或 'auto'，当前值为 {value!r}。")


def _target_radius_statistics(target_centers):
    """返回 session 内非零 target 的中位半径和允许的最大半径。"""
    targets = np.asarray(target_centers, dtype=np.float64)
    if targets.size == 0 or targets.shape[-1] != 2:
        raise ValueError(f"target 坐标必须以二维坐标结尾，当前 shape={targets.shape}。")
    flat = targets.reshape(-1, 2)
    finite = np.isfinite(flat).all(axis=1)
    radii = np.linalg.norm(flat, axis=1)
    nonzero = finite & (radii > TARGET_MIN_NORM)
    if not np.any(nonzero):
        raise ValueError("当前 session 没有可用于 target 半径校验的有限非零坐标。")
    median_radius = float(np.median(radii[nonzero]))
    max_radius = float(TARGET_RADIUS_MULTIPLIER * median_radius)
    if not np.isfinite(median_radius) or median_radius <= TARGET_MIN_NORM:
        raise ValueError(f"当前 session 的 target 中位半径无效：{median_radius}。")
    return median_radius, max_radius


def _primary_target_and_invalid_reason(target, max_radius):
    """提取主 target，并按 affine 校准契约返回无效原因。"""
    array = np.asarray(target, dtype=np.float64)
    if array.size == 0 or array.shape[-1] != 2:
        return None, f"shape={array.shape} 不是二维坐标"
    primary = array.reshape(-1, 2)[0]
    if not np.isfinite(primary).all():
        return primary, "坐标包含非有限值"
    radius = float(np.linalg.norm(primary))
    if radius <= TARGET_MIN_NORM:
        return primary, f"半径 {radius:.6g} 不大于 {TARGET_MIN_NORM:.1e}"
    if radius > max_radius:
        return primary, f"半径 {radius:.6g} 超过 session 阈值 {max_radius:.6g}"
    return primary, None


def _fit_huber_affine(
    targets,
    endpoints,
    *,
    min_pairs=TARGET_AFFINE_MIN_PAIRS,
    max_iterations=TARGET_AFFINE_MAX_ITERATIONS,
    huber_delta=TARGET_AFFINE_HUBER_DELTA,
    tolerance=TARGET_AFFINE_CONVERGENCE_TOLERANCE,
):
    """用确定性的 Huber IRLS 拟合 ``[x, y, 1] -> endpoint`` affine。"""
    def as_pair_tensor(values):
        if isinstance(values, torch.Tensor):
            return values.detach().to(dtype=torch.float64, device="cpu").reshape(-1, 2)
        values = list(values)
        if not values:
            return torch.empty((0, 2), dtype=torch.float64)
        return torch.stack(
            [torch.as_tensor(value, dtype=torch.float64, device="cpu").reshape(2) for value in values]
        )

    targets = as_pair_tensor(targets)
    endpoints = as_pair_tensor(endpoints)
    if targets.shape[0] != endpoints.shape[0]:
        raise ValueError(
            f"affine target/endpoint 数量不一致：{targets.shape[0]} != {endpoints.shape[0]}。"
        )

    finite = torch.isfinite(targets).all(dim=1) & torch.isfinite(endpoints).all(dim=1)
    targets = targets[finite]
    endpoints = endpoints[finite]
    pair_count = int(targets.shape[0])
    if pair_count < int(min_pairs):
        raise ValueError(f"robust affine 至少需要 {min_pairs} 个有效训练配对，当前只有 {pair_count} 个。")

    design = torch.cat(
        [targets, torch.ones(pair_count, 1, dtype=targets.dtype)],
        dim=1,
    )
    rank = int(torch.linalg.matrix_rank(design).item())
    if rank != 3:
        raise ValueError(f"robust affine 设计矩阵 rank 必须为 3，当前为 {rank}。")

    solution = torch.linalg.lstsq(design, endpoints).solution
    if solution.shape != (3, 2) or not torch.isfinite(solution).all():
        raise ValueError("robust affine 初始最小二乘解无效。")

    converged = False
    iterations = 0
    eps = torch.finfo(torch.float64).eps
    for iteration in range(int(max_iterations)):
        residuals = torch.linalg.vector_norm(design @ solution - endpoints, dim=1)
        residual_median = torch.median(residuals)
        residual_mad = torch.median(torch.abs(residuals - residual_median))
        robust_scale = torch.clamp(1.4826 * residual_mad, min=1e-12)
        threshold = float(huber_delta) * robust_scale
        weights = torch.minimum(
            torch.ones_like(residuals),
            threshold / torch.clamp(residuals, min=eps),
        )
        sqrt_weights = torch.sqrt(weights).unsqueeze(1)
        updated = torch.linalg.lstsq(design * sqrt_weights, endpoints * sqrt_weights).solution
        if updated.shape != (3, 2) or not torch.isfinite(updated).all():
            raise ValueError("robust affine IRLS 产生了无效解。")
        iterations = iteration + 1
        max_change = torch.max(torch.abs(updated - solution)).item()
        solution = updated
        if max_change <= float(tolerance):
            converged = True
            break

    residuals = torch.linalg.vector_norm(design @ solution - endpoints, dim=1)
    median_residual = float(torch.median(residuals).item())
    endpoint_center = torch.median(endpoints, dim=0).values
    endpoint_scale = float(
        torch.median(torch.linalg.vector_norm(endpoints - endpoint_center, dim=1)).item()
    )
    if not np.isfinite(endpoint_scale) or endpoint_scale <= TARGET_MIN_NORM:
        raise ValueError(f"endpoint 尺度无效，无法归一化 affine 残差：{endpoint_scale}。")

    diagnostics = {
        "pair_count": pair_count,
        "rank": rank,
        "iterations": iterations,
        "converged": converged,
        "median_residual": median_residual,
        "endpoint_scale": endpoint_scale,
        "normalized_median_residual": median_residual / endpoint_scale,
    }
    return solution.to(dtype=torch.float32), diagnostics


def _resolve_auto_target_trial_offset(
    trial_indices,
    endpoints,
    target_centers,
    *,
    train_ratio=0.5,
    calibration_mask=None,
    context="Dryad session",
):
    """仅用两个候选各自训练前缀内的共同 trial 选择 offset。"""
    trial_indices = [int(index) for index in trial_indices]
    endpoints = np.asarray(endpoints, dtype=np.float64).reshape(-1, 2)
    if len(trial_indices) != int(endpoints.shape[0]):
        raise ValueError(
            f"{context} auto offset 的 trial/endpoint 数量不一致："
            f"{len(trial_indices)} != {endpoints.shape[0]}。"
        )

    if calibration_mask is None:
        calibration_mask = np.ones(len(trial_indices), dtype=bool)
    else:
        calibration_mask = np.asarray(calibration_mask, dtype=bool).reshape(-1)
        if calibration_mask.shape[0] != len(trial_indices):
            raise ValueError(
                f"{context} auto offset 的 calibration_mask 长度不一致："
                f"{calibration_mask.shape[0]} != {len(trial_indices)}。"
            )

    median_radius, max_radius = _target_radius_statistics(target_centers)
    candidate_support = {}
    for offset in (0, 1):
        materializable_positions = []
        skipped_rows = []
        for record_idx in range(len(trial_indices)):
            trial_idx = trial_indices[record_idx]
            target_idx = trial_idx + offset
            if target_idx < 0 or target_idx >= len(target_centers):
                skipped_rows.append(
                    {"trial_index": trial_idx, "target_index": target_idx, "reason": "target 行越界"}
                )
                continue
            _, reason = _primary_target_and_invalid_reason(target_centers[target_idx], max_radius)
            if reason is not None:
                skipped_rows.append(
                    {"trial_index": trial_idx, "target_index": target_idx, "reason": reason}
                )
                continue
            materializable_positions.append(record_idx)

        train_count = max(1, math.floor(float(train_ratio) * len(materializable_positions)))
        train_positions = materializable_positions[:train_count]
        eligible_positions = {
            record_idx
            for record_idx in train_positions
            if calibration_mask[record_idx] and np.isfinite(endpoints[record_idx]).all()
        }
        candidate_support[offset] = {
            "materialized_trial_count": len(materializable_positions),
            "train_trial_count": train_count,
            "eligible_positions": eligible_positions,
            "skipped_rows": skipped_rows,
        }

    common_positions = sorted(
        candidate_support[0]["eligible_positions"]
        & candidate_support[1]["eligible_positions"]
    )
    if len(common_positions) < TARGET_AFFINE_MIN_PAIRS:
        raise ValueError(
            f"{context} auto offset 至少需要 {TARGET_AFFINE_MIN_PAIRS} 个共同有效训练配对，"
            f"当前只有 {len(common_positions)} 个；请显式指定 target_trial_offset。"
        )

    common_endpoints = [endpoints[record_idx] for record_idx in common_positions]
    candidates = {}
    for offset in (0, 1):
        candidate_targets = [
            _primary_target_and_invalid_reason(
                target_centers[trial_indices[record_idx] + offset],
                max_radius,
            )[0]
            for record_idx in common_positions
        ]
        try:
            _, diagnostics = _fit_huber_affine(candidate_targets, common_endpoints)
        except ValueError as exc:
            raise ValueError(
                f"{context} auto offset={offset} 校准失败：{exc} "
                "请显式指定 target_trial_offset。"
            ) from exc
        diagnostics.update(
            {
                "materialized_trial_count": candidate_support[offset]["materialized_trial_count"],
                "train_trial_count": candidate_support[offset]["train_trial_count"],
                "comparison_trial_indices": [trial_indices[index] for index in common_positions],
                "skipped_rows": candidate_support[offset]["skipped_rows"],
            }
        )
        candidates[offset] = diagnostics

    ordered = sorted(candidates.items(), key=lambda item: item[1]["normalized_median_residual"])
    best_offset, best = ordered[0]
    _, second = ordered[1]
    best_score = float(best["normalized_median_residual"])
    second_score = float(second["normalized_median_residual"])
    residual_ratio = second_score / max(best_score, 1e-12)
    if best_score >= TARGET_OFFSET_MAX_NORMALIZED_RESIDUAL or residual_ratio < TARGET_OFFSET_MIN_RESIDUAL_RATIO:
        raise ValueError(
            f"{context} auto offset 结果不可靠：offset 0/1 的归一化中位残差分别为 "
            f"{candidates[0]['normalized_median_residual']:.6f}/"
            f"{candidates[1]['normalized_median_residual']:.6f}，最佳={best_score:.6f}，"
            f"次优/最优={residual_ratio:.3f}；要求最佳 < "
            f"{TARGET_OFFSET_MAX_NORMALIZED_RESIDUAL:.2f} 且比值 >= "
            f"{TARGET_OFFSET_MIN_RESIDUAL_RATIO:.1f}。请显式指定 target_trial_offset。"
        )

    diagnostics = {
        "common_pair_count": len(common_positions),
        "target_median_radius": median_radius,
        "target_max_radius": max_radius,
        "residual_ratio": residual_ratio,
        "candidates": candidates,
    }
    return int(best_offset), diagnostics


def _read_h5_array(dataset, dtype=np.float32):
    if dtype is None:
        return np.asarray(dataset[()])
    try:
        return np.asarray(dataset.astype(dtype)[()])
    except AttributeError:
        return np.asarray(dataset[()], dtype=dtype)


def _decode_matlab_string(h5_file, ref):
    value = np.asarray(h5_file[ref][()]).reshape(-1)
    return "".join(chr(int(item)) for item in value if int(item) != 0)


def _read_string_refs(h5_file, dataset):
    refs = np.asarray(dataset[()]).reshape(-1)
    return [_decode_matlab_string(h5_file, ref) for ref in refs]


def _unit_sort_key(name):
    match = re.search(r"(\d+)$", str(name))
    if match:
        return int(match.group(1)), str(name)
    return math.inf, str(name)


def _as_time_major(value, expected_channels=None, name="value"):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {array.shape}.")

    if expected_channels is not None:
        if array.shape[1] == expected_channels:
            return array
        if array.shape[0] == expected_channels:
            return array.T

    if array.shape[0] <= array.shape[1]:
        return array.T
    return array


def _downsample_spikes_binary(raw_trial, factor):
    usable = (raw_trial.shape[0] // factor) * factor
    if usable <= 0:
        return np.zeros((0, raw_trial.shape[1]), dtype=np.float32)
    windowed = raw_trial[:usable].reshape(-1, factor, raw_trial.shape[1])
    return (windowed.sum(axis=1) > 0).astype(np.float32)


def _downsample_continuous(raw_trial, factor):
    usable = (raw_trial.shape[0] // factor) * factor
    if usable <= 0:
        return np.zeros((0, raw_trial.shape[1]), dtype=np.float32)
    windowed = raw_trial[:usable].reshape(-1, factor, raw_trial.shape[1])
    return windowed.mean(axis=1).astype(np.float32)


def _extract_target_centers(corners):
    corners = np.asarray(corners, dtype=np.float32).squeeze()
    if corners.ndim != 2:
        raise ValueError(f"trial_target_corners must be 2D, got shape {corners.shape}.")
    if corners.shape[0] == 4 and corners.shape[1] != 4:
        corners = corners.T
    if corners.shape[1] != 4:
        raise ValueError(f"trial_target_corners must have 4 corners, got shape {corners.shape}.")
    x = (corners[:, 0] + corners[:, 2]) / 2.0
    y = (corners[:, 1] + corners[:, 3]) / 2.0
    return np.stack((x, y), axis=1).astype(np.float32)


def _decode_h5_reference_value(h5_file, ref):
    obj = h5_file[ref]
    array = np.asarray(obj[()])
    if array.dtype.kind in "ui" and 0 < array.size < 300:
        values = [int(value) for value in array.reshape(-1) if int(value) != 0]
        if values:
            text = "".join(chr(value) for value in values)
            if text and sum(char.isprintable() for char in text) / len(text) > 0.8:
                return text
    return array


def _read_trial_info_headers(h5_file, xds):
    if "trial_info_table_header" not in xds:
        return []
    refs = np.asarray(xds["trial_info_table_header"][()]).reshape(-1)
    return [str(_decode_h5_reference_value(h5_file, ref)) for ref in refs]


def _extract_trial_info_column(h5_file, xds, column_name):
    if "trial_info_table" not in xds:
        raise ValueError(f"xds does not contain trial_info_table required for {column_name}.")

    headers = _read_trial_info_headers(h5_file, xds)
    if column_name not in headers:
        raise ValueError(f"trial_info_table does not contain {column_name}. Headers: {headers}")

    table = np.asarray(xds["trial_info_table"][()])
    row_index = headers.index(column_name)
    if row_index >= table.shape[0]:
        raise ValueError(f"trial_info_table row {row_index} is unavailable for {column_name}.")

    return [_decode_h5_reference_value(h5_file, ref) for ref in table[row_index, :]]


def _extract_trial_info_target_centers(h5_file, xds):
    values = _extract_trial_info_column(h5_file, xds, "tgtCtr")
    parsed = []
    max_targets = 0

    for value in values:
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.size % 2 != 0:
            array = array[: array.size - 1]
        if array.size == 0:
            targets = np.zeros((0, 2), dtype=np.float32)
        else:
            targets = array.reshape(-1, 2)
            targets = np.where(np.isfinite(targets), targets, 0.0).astype(np.float32)
        parsed.append(targets)
        max_targets = max(max_targets, int(targets.shape[0]))

    max_targets = max(1, max_targets)
    output = np.zeros((len(parsed), max_targets, 2), dtype=np.float32)
    for index, targets in enumerate(parsed):
        if targets.size:
            output[index, : targets.shape[0], :] = targets
    return output


def _extract_trial_info_go_cue_times(h5_file, xds):
    values = _extract_trial_info_column(h5_file, xds, "goCueTime")
    parsed = []
    max_targets = 0

    for value in values:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        parsed.append(array)
        max_targets = max(max_targets, int(array.size))

    max_targets = max(1, max_targets)
    output = np.full((len(parsed), max_targets), np.nan, dtype=np.float64)
    for index, values in enumerate(parsed):
        if values.size:
            output[index, : values.size] = values
    return output


def _extract_trial_info_xy_offsets(h5_file, xds):
    x_values = _extract_trial_info_column(h5_file, xds, "xOffset")
    y_values = _extract_trial_info_column(h5_file, xds, "yOffset")
    offsets = np.full((len(x_values), 2), np.nan, dtype=np.float32)

    for index, (x_value, y_value) in enumerate(zip(x_values, y_values)):
        x_array = np.asarray(x_value, dtype=np.float32).reshape(-1)
        y_array = np.asarray(y_value, dtype=np.float32).reshape(-1)
        if x_array.size and y_array.size:
            offsets[index, 0] = x_array[0]
            offsets[index, 1] = y_array[0]
    return offsets


def _predict_value_list(predict_value):
    if predict_value is None:
        return ["velocity"]
    if isinstance(predict_value, str):
        values = [predict_value]
    else:
        values = list(predict_value)

    normalized = []
    for value in values:
        key = str(value)
        normalized.append(PREDICT_VALUE_SOURCES.get(key, key))
    return normalized or ["velocity"]


def _is_keyframe_request(key):
    return any(str(key).startswith(prefix) for prefix in KEYFRAME_PREFIXES)


def _preprocess_emg_trials(trial_emg, emg_names):
    if not trial_emg:
        return []

    name_to_index = {name: idx for idx, name in enumerate(emg_names)}
    selected_indices = [name_to_index[name] for name in GOOD_EMG_NAMES if name in name_to_index]
    if len(selected_indices) != len(GOOD_EMG_NAMES):
        missing = [name for name in GOOD_EMG_NAMES if name not in name_to_index]
        raise ValueError(f"Jango EMG data is missing required channels: {missing}")

    selected = [np.asarray(trial[:, selected_indices], dtype=np.float32) for trial in trial_emg]
    all_emg = np.concatenate(selected, axis=0)
    clip_value = all_emg.mean(axis=0) + 6.0 * all_emg.std(axis=0)
    clipped = [np.minimum(trial, clip_value) for trial in selected]

    all_clipped = np.concatenate(clipped, axis=0)
    baseline = np.percentile(all_clipped, 2, axis=0)
    baseline_corrected = [trial - baseline for trial in clipped]

    all_corrected = np.concatenate(baseline_corrected, axis=0)
    norm_value = np.percentile(all_corrected, 90, axis=0)
    norm_value = np.where(np.abs(norm_value) < 1e-8, 1.0, norm_value)
    return [(trial / norm_value).astype(np.float32) for trial in baseline_corrected]


class DryadJangoSession:
    def __init__(
        self,
        file_path,
        filename,
        canonical_unit_names,
        dt=0.004,
        train_ratio=0.5,
        predict_value="velocity",
        key_frame_extract=False,
        keyframe_soft_rolling_coords=False,
        keyframe_soft_rolling_window=15,
        keyframe_soft_rolling_confidence_power=1.0,
        use_keyframe_cache=True,
        keyframe_cache_dir=None,
        keyframe_cache_key=None,
        scale_target_to_cursor=True,
        trial_map_canvas_mode="fixed",
        trial_map_canvas_n_sigma=4.0,
        trial_map_canvas_target_px=3.0,
        trial_map_cursor_interp=1,
        dataset_name="Jango",
        target_source="corners",
        target_transform_mode="scalar",
        target_trial_offset=0,
        trial_window_mode="start_to_next_start",
        target_slots=3,
        include_failed_trials=False,
    ):
        self.file_path = Path(file_path)
        self.filename = str(filename)
        if not self.filename.endswith(".mat"):
            self.filename = f"{self.filename}.mat"
        self.full_path = self.file_path / self.filename
        self.canonical_unit_names = list(canonical_unit_names)
        self.dt = float(dt)
        self.train_ratio = float(train_ratio)
        self.predict_value = predict_value
        self.key_frame_extract = bool(key_frame_extract)
        self.keyframe_soft_rolling_coords = bool(keyframe_soft_rolling_coords)
        self.keyframe_soft_rolling_window = int(keyframe_soft_rolling_window)
        self.keyframe_soft_rolling_confidence_power = float(keyframe_soft_rolling_confidence_power)
        self.use_keyframe_cache = bool(use_keyframe_cache)
        self.keyframe_cache_dir = keyframe_cache_dir
        self.keyframe_cache_key = keyframe_cache_key
        self.scale_target_to_cursor = scale_target_to_cursor
        self.trial_map_canvas_mode = trial_map_canvas_mode
        self.trial_map_canvas_n_sigma = float(trial_map_canvas_n_sigma)
        self.trial_map_canvas_target_px = float(trial_map_canvas_target_px)
        self.trial_map_cursor_interp = int(trial_map_cursor_interp)
        self.dataset_name = str(dataset_name)
        self.target_source = str(target_source)
        self.target_transform_mode = str(target_transform_mode)
        self.requested_target_trial_offset = _normalize_target_trial_offset(target_trial_offset)
        self.target_trial_offset = self.requested_target_trial_offset
        self.resolved_target_trial_offset = None
        self.target_offset_diagnostics = {}
        self.invalid_target_rows = []
        self.skipped_invalid_target_rows = []
        self.target_affine_diagnostics = None
        self.trial_window_mode = str(trial_window_mode)
        self.target_slots = max(1, int(target_slots))
        self.include_failed_trials = bool(include_failed_trials)

        self.ind_train = []
        self.ind_val = []
        self.ind_test = []

        self.load_data()


        return

    def __len__(self):
        return self.segmentsNum

    def _should_include_trial_result(self, result):
        return bool(self.include_failed_trials) or int(result) == SUCCESS_RESULT_CODE

    def _resolve_trial_window(self, trial_idx, trial_start, trial_gocue, trial_end):
        mode = self.trial_window_mode.lower()
        mode = {
            "full": "start_to_end",
            "trial_start_to_trial_end": "start_to_end",
            "start_to_trial_end": "start_to_end",
            "trial_start_to_end": "start_to_end",
            "trial_start_to_next_trial_start": "start_to_next_start",
            "start_to_next_trial_start": "start_to_next_start",
            "iso": "start_to_next_start",
            "go_cue_to_next_go_cue": "gocue_to_next_gocue",
            "trial_gocue_to_next_trial_gocue": "gocue_to_next_gocue",
            "co": "gocue_to_end",
            "center_out": "gocue_to_end",
            "task": "gocue_to_end",
            "go_cue_to_end": "gocue_to_end",
        }.get(mode, mode)

        if mode == "start_to_end":
            start_time = trial_start[trial_idx]
            end_time = trial_end[trial_idx]
            end_side = "right"
        elif mode == "start_to_next_start":
            end_time = self._next_finite_trial_time(trial_start, trial_idx)
            if end_time is None:
                return None
            start_time = trial_start[trial_idx]
            end_side = "left"
        elif mode == "gocue_to_next_gocue":
            start_time = trial_gocue[trial_idx]
            end_time = self._next_finite_trial_time(trial_gocue, trial_idx)
            if end_time is None:
                return None
            end_side = "left"
        elif mode == "gocue_to_end":
            start_time = trial_gocue[trial_idx]
            end_time = trial_end[trial_idx]
            end_side = "right"
        else:
            raise ValueError(f"Unsupported {self.dataset_name} trial_window_mode: {self.trial_window_mode}")

        if not (np.isfinite(start_time) and np.isfinite(end_time)) or end_time <= start_time:
            return None
        return float(start_time), float(end_time), end_side

    @staticmethod
    def _next_finite_trial_time(values, trial_idx):
        for value in values[trial_idx + 1 :]:
            if np.isfinite(value):
                return value
        return None

    def _trial_reach_endpoint(self, position, time_frame, trial_end_time):
        if not np.isfinite(trial_end_time):
            return np.full((2,), np.nan, dtype=np.float32)
        raw_end = int(np.searchsorted(time_frame, trial_end_time, side="right"))
        if raw_end <= 0:
            return np.full((2,), np.nan, dtype=np.float32)
        raw_dt = float(np.median(np.diff(time_frame[: min(len(time_frame), 1000)])))
        if not np.isfinite(raw_dt) or raw_dt <= 0:
            raw_dt = self.dt
        tail_len = max(1, int(round(0.2 / raw_dt)))
        raw_start = max(0, raw_end - tail_len)
        endpoint = np.asarray(position[raw_start:raw_end, :2], dtype=np.float32)
        if endpoint.size == 0:
            return np.full((2,), np.nan, dtype=np.float32)
        return endpoint.mean(axis=0).astype(np.float32)

    def load_data(self):
        if not self.full_path.exists():
            raise FileNotFoundError(f"Dryad {self.dataset_name} file not found: {self.full_path}")

        with h5py.File(self.full_path, "r") as h5_file:
            xds = h5_file["xds"]
            bin_width = float(np.asarray(xds["bin_width"][()]).squeeze())
            factor_float = self.dt / bin_width
            factor = int(round(factor_float))
            if factor <= 0 or not np.isclose(factor_float, factor, rtol=0, atol=1e-6):
                raise ValueError(
                    f"{self.dataset_name} dt={self.dt} must be an integer multiple of raw bin_width={bin_width}."
                )

            session_unit_names = _read_string_refs(h5_file, xds["unit_names"])
            emg_names = _read_string_refs(h5_file, xds["EMG_names"]) if "EMG_names" in xds else []

            spike_counts = _read_h5_array(xds["spike_counts"], dtype=np.float32)
            if spike_counts.shape[0] != len(session_unit_names):
                if spike_counts.shape[1] == len(session_unit_names):
                    spike_counts = spike_counts.T
                else:
                    raise ValueError(
                        f"spike_counts shape {spike_counts.shape} does not match "
                        f"{len(session_unit_names)} unit names."
                    )

            raw_len = spike_counts.shape[1]
            time_frame = np.asarray(xds["time_frame"][()]).reshape(-1).astype(np.float64)
            if time_frame.shape[0] != raw_len:
                raise ValueError(
                    f"time_frame length {time_frame.shape[0]} does not match spike length {raw_len}."
                )

            sources = {}
            required_sources = {
                "position": ("curs_p", 2),
                "velocity": ("curs_v", 2),
                "acceleration": ("curs_a", 2),
            }
            optional_sources = {
                "force": ("force", 2),
                "emg": ("EMG", len(emg_names)),
            }

            for key, (xds_key, channels) in required_sources.items():
                if xds_key not in xds:
                    raise ValueError(f"{self.dataset_name} xds is missing required field {xds_key}.")
                sources[key] = _as_time_major(_read_h5_array(xds[xds_key]), channels, xds_key)

            for key, (xds_key, channels) in optional_sources.items():
                if xds_key in xds and channels > 0:
                    sources[key] = _as_time_major(_read_h5_array(xds[xds_key]), channels, xds_key)

            for key, value in sources.items():
                if value.shape[0] != raw_len:
                    raise ValueError(
                        f"{key} length {value.shape[0]} does not match spike length {raw_len}."
                    )

            trial_start = np.asarray(xds["trial_start_time"][()]).reshape(-1)
            trial_gocue = (
                np.asarray(xds["trial_gocue_time"][()]).reshape(-1)
                if "trial_gocue_time" in xds
                else np.full_like(trial_start, np.nan, dtype=np.float64)
            )
            trial_end = np.asarray(xds["trial_end_time"][()]).reshape(-1)
            trial_result = np.asarray(xds["trial_result"][()]).reshape(-1)
            target_centers = self._read_trial_targets(h5_file, xds)
            target_offsets = None
            if self.target_transform_mode.lower() == "trial_info_offset":
                target_offsets = _extract_trial_info_xy_offsets(h5_file, xds)

            canonical_index = {name: idx for idx, name in enumerate(self.canonical_unit_names)}
            unit_map = [
                (src_idx, canonical_index[name])
                for src_idx, name in enumerate(session_unit_names)
                if name in canonical_index
            ]
            if not unit_map:
                raise ValueError(f"No {self.dataset_name} units from {self.filename} matched the canonical channel map.")

            # 第一阶段只建立与 target 无关的 trial 记录，避免先验 offset 污染切分与校准。
            trial_records = []
            for trial_idx, result in enumerate(trial_result):
                if not self._should_include_trial_result(result):
                    continue
                window = self._resolve_trial_window(trial_idx, trial_start, trial_gocue, trial_end)
                if window is None:
                    continue
                window_start, window_end, window_end_side = window
                raw_start = int(np.searchsorted(time_frame, window_start, side="left"))
                raw_end = int(np.searchsorted(time_frame, window_end, side=window_end_side))
                usable = ((raw_end - raw_start) // factor) * factor
                if usable <= 0:
                    continue
                raw_end = raw_start + usable

                trial_records.append(
                    {
                        "trial_index": int(trial_idx),
                        "result": int(result),
                        "raw_start": raw_start,
                        "raw_end": raw_end,
                        "endpoint": self._trial_reach_endpoint(
                            sources["position"], time_frame, trial_end[trial_idx]
                        ),
                    }
                )

            if not trial_records:
                raise ValueError(f"No successful {self.dataset_name} trials found in {self.full_path}.")

            affine_mode = self.target_transform_mode.lower() == "affine"
            self.target_median_radius = None
            self.target_max_valid_radius = None
            if affine_mode:
                self.target_median_radius, self.target_max_valid_radius = _target_radius_statistics(
                    target_centers
                )
                for target_idx, target_value in enumerate(target_centers):
                    _, invalid_reason = _primary_target_and_invalid_reason(
                        target_value,
                        self.target_max_valid_radius,
                    )
                    if invalid_reason is not None:
                        self.invalid_target_rows.append(
                            {"target_index": int(target_idx), "reason": invalid_reason}
                        )
                logger.info(
                    "%s/%s affine target validity: median_radius=%.6f, max_radius=%.6f, "
                    "invalid_rows=%s",
                    self.dataset_name,
                    self.filename,
                    self.target_median_radius,
                    self.target_max_valid_radius,
                    self.invalid_target_rows,
                )

            requested_offset = self.requested_target_trial_offset
            if requested_offset == "auto":
                if not affine_mode or self.use_active_target_sequence:
                    raise ValueError(
                        f"{self.dataset_name} target_trial_offset='auto' 仅支持固定 target 的 affine 模式。"
                    )
                resolved_offset, offset_diagnostics = _resolve_auto_target_trial_offset(
                    trial_indices=[record["trial_index"] for record in trial_records],
                    endpoints=[record["endpoint"] for record in trial_records],
                    target_centers=target_centers,
                    train_ratio=self.train_ratio,
                    calibration_mask=[
                        record["result"] == SUCCESS_RESULT_CODE for record in trial_records
                    ],
                    context=f"{self.dataset_name}/{self.filename}",
                )
                self.target_offset_diagnostics = offset_diagnostics
            else:
                resolved_offset = int(requested_offset)
                self.target_offset_diagnostics = {
                    "mode": "explicit",
                    "requested_offset": resolved_offset,
                }
            self.resolved_target_trial_offset = resolved_offset
            # 保留历史属性，但在加载完成后它始终是已解析的整数。
            self.target_trial_offset = resolved_offset

            if requested_offset == "auto":
                candidate_summary = {
                    offset: {
                        "normalized_median_residual": values["normalized_median_residual"],
                        "median_residual": values["median_residual"],
                        "pair_count": values["pair_count"],
                    }
                    for offset, values in self.target_offset_diagnostics["candidates"].items()
                }
                logger.info(
                    "%s/%s auto target offset resolved=%d, candidates=%s",
                    self.dataset_name,
                    self.filename,
                    resolved_offset,
                    candidate_summary,
                )

            # 第二阶段固定 offset，过滤坏 target 后才真正构建 trial 张量。
            spike_trials = []
            source_trials = {key: [] for key in sources.keys()}
            target_trials = []
            target_offset_trials = []
            target_valid_trials = []
            target_endpoint_trials = []
            included_trial_indices = []
            included_trial_results = []
            time_segments = []
            total_len = 0

            for record in trial_records:
                trial_idx = record["trial_index"]
                raw_start = record["raw_start"]
                raw_end = record["raw_end"]
                target_idx = int(trial_idx + resolved_offset)
                if target_idx < 0 or target_idx >= len(target_centers):
                    skipped = {
                        "trial_index": trial_idx,
                        "target_index": target_idx,
                        "reason": "target 行越界",
                    }
                    self.skipped_invalid_target_rows.append(skipped)
                    logger.warning(
                        "%s/%s 跳过 trial=%d target_row=%d：%s",
                        self.dataset_name,
                        self.filename,
                        trial_idx,
                        target_idx,
                        skipped["reason"],
                    )
                    continue

                raw_spikes = spike_counts[:, raw_start:raw_end].T
                rebinned_session_spikes = _downsample_spikes_binary(raw_spikes, factor)
                rebinned_spikes = np.zeros(
                    (rebinned_session_spikes.shape[0], len(self.canonical_unit_names)),
                    dtype=np.float32,
                )
                src_indices = [src_idx for src_idx, _ in unit_map]
                dst_indices = [dst_idx for _, dst_idx in unit_map]
                rebinned_spikes[:, dst_indices] = rebinned_session_spikes[:, src_indices]
                output_len = rebinned_spikes.shape[0]

                if self.use_active_target_sequence:
                    target, target_valid = self._build_active_trial_target(
                        target_idx=target_idx,
                        raw_start=raw_start,
                        raw_end=raw_end,
                        factor=factor,
                        output_len=output_len,
                        time_frame=time_frame,
                        target_centers=target_centers,
                    )
                else:
                    trial_target = np.asarray(target_centers[target_idx], dtype=np.float32)
                    invalid_reason = None
                    if affine_mode:
                        _, invalid_reason = _primary_target_and_invalid_reason(
                            trial_target,
                            self.target_max_valid_radius,
                        )
                    elif not np.isfinite(trial_target).all():
                        invalid_reason = "坐标包含非有限值"
                    if invalid_reason is not None:
                        skipped = {
                            "trial_index": trial_idx,
                            "target_index": target_idx,
                            "reason": invalid_reason,
                        }
                        self.skipped_invalid_target_rows.append(skipped)
                        logger.warning(
                            "%s/%s 跳过 trial=%d target_row=%d：%s",
                            self.dataset_name,
                            self.filename,
                            trial_idx,
                            target_idx,
                            invalid_reason,
                        )
                        continue
                    if trial_target.ndim == 1:
                        target = np.repeat(
                            trial_target[None, :],
                            output_len,
                            axis=0,
                        ).astype(np.float32)
                        target_valid = np.ones((output_len,), dtype=bool)
                    elif trial_target.ndim == 2:
                        target = np.repeat(
                            trial_target[None, :, :],
                            output_len,
                            axis=0,
                        ).astype(np.float32)
                        target_valid = np.ones((output_len, trial_target.shape[0]), dtype=bool)
                    else:
                        raise ValueError(f"Unsupported target shape {trial_target.shape} for {self.dataset_name}.")
                if target.ndim == 1:
                    target = np.repeat(
                        target[None, :],
                        output_len,
                        axis=0,
                    ).astype(np.float32)
                    target_valid = np.ones((output_len,), dtype=bool)
                if target_offsets is not None:
                    if target_idx >= len(target_offsets) or not np.isfinite(target_offsets[target_idx]).all():
                        continue
                    target_offset = np.repeat(target_offsets[target_idx][None, :], output_len, axis=0)
                    target_offset_trials.append(target_offset.astype(np.float32))
                    target_valid_trials.append(np.asarray(target_valid, dtype=bool))
                target_endpoint_trials.append(record["endpoint"])
                included_trial_indices.append(trial_idx)
                included_trial_results.append(record["result"])
                spike_trials.append(rebinned_spikes)
                for key, value in sources.items():
                    source_trials[key].append(_downsample_continuous(value[raw_start:raw_end], factor))
                target_trials.append(target)
                time_segments.append([total_len, total_len + rebinned_spikes.shape[0]])
                total_len += rebinned_spikes.shape[0]

            logger.info(
                "%s/%s target offset requested=%r resolved=%d, skipped_target_rows=%s",
                self.dataset_name,
                self.filename,
                requested_offset,
                resolved_offset,
                self.skipped_invalid_target_rows,
            )

        if not spike_trials:
            raise ValueError(f"No successful {self.dataset_name} trials found in {self.full_path}.")

        if "emg" in source_trials:
            source_trials["emg"] = _preprocess_emg_trials(source_trials["emg"], emg_names)

        self.samples = torch.from_numpy(np.concatenate(spike_trials, axis=0)).float()
        self.position = torch.from_numpy(np.concatenate(source_trials["position"], axis=0)).float()
        self.velocity = torch.from_numpy(np.concatenate(source_trials["velocity"], axis=0)).float()
        self.acceleration = torch.from_numpy(np.concatenate(source_trials["acceleration"], axis=0)).float()
        if "force" in source_trials:
            self.force = torch.from_numpy(np.concatenate(source_trials["force"], axis=0)).float()
        if "emg" in source_trials:
            self.emg = torch.from_numpy(np.concatenate(source_trials["emg"], axis=0)).float()
        self.target_raw_task = torch.from_numpy(np.concatenate(target_trials, axis=0)).float()
        self.target_alignment_endpoints = torch.from_numpy(np.stack(target_endpoint_trials, axis=0)).float()
        self.raw_trial_indices = np.asarray(included_trial_indices, dtype=int)
        self.loaded_trial_results = np.asarray(included_trial_results, dtype=int)
        self.target_info_offsets = None
        self.target_valid_mask = None
        if target_offset_trials:
            self.target_info_offsets = torch.from_numpy(np.concatenate(target_offset_trials, axis=0)).float()
            self.target_valid_mask = torch.from_numpy(np.concatenate(target_valid_trials, axis=0)).bool()
        self.time_segments = np.asarray(time_segments, dtype=int)
        self.segmentsNum = int(self.time_segments.shape[0])
        # affine 必须在 split 之后拟合，且只能读取 self.ind_train。
        self.split_data()
        self.target_raw = self._transform_targets_to_cursor(self.target_raw_task)
        self.barrier_pos, self.target_pos = self._build_trial_environment()
        self.labels = self._build_labels()

        if self.key_frame_extract:
            raise ValueError("This release uses task geometry and position history.")

        # Debug hook: uncomment to inspect target/trajectory alignment in raw cursor coordinates.
        # import matplotlib.pyplot as plt
        #
        # plot_trials_overlay(
        #     position=self.position,
        #     target_pos=self.target_pos,
        #     time_segments=self.time_segments,
        #     trial_indices=list(self.ind_test[:4]),
        #     title=f"{self.dataset_name} test trials",
        # )
        # plt.show()

        return

    def _read_trial_targets(self, h5_file, xds):
        source = self.target_source.lower()
        self.target_sequence_go_cue_times = None
        self.use_active_target_sequence = False
        if source in {"corners", "trial_target_corners"}:
            if "trial_target_corners" not in xds:
                raise ValueError(f"{self.dataset_name} xds is missing trial_target_corners.")
            return _extract_target_centers(xds["trial_target_corners"][()])
        if source in {"trial_info_tgtctr", "trial_info_tgt_ctr", "trial_info"}:
            return _extract_trial_info_target_centers(h5_file, xds)
        if source in {"trial_info_active_tgtctr", "trial_info_active_tgt_ctr", "trial_info_active"}:
            self.use_active_target_sequence = True
            self.target_sequence_go_cue_times = _extract_trial_info_go_cue_times(h5_file, xds)
            return _extract_trial_info_target_centers(h5_file, xds)
        raise ValueError(f"Unsupported {self.dataset_name} target_source: {self.target_source}")

    def _build_active_trial_target(self, target_idx, raw_start, raw_end, factor, output_len, time_frame, target_centers):
        targets = np.asarray(target_centers[target_idx], dtype=np.float32)
        go_cues = np.asarray(self.target_sequence_go_cue_times[target_idx], dtype=np.float64)
        active_target = np.zeros((output_len, 2), dtype=np.float32)
        active_valid = np.zeros((output_len,), dtype=bool)
        if targets.ndim != 2 or targets.shape[1] != 2 or output_len <= 0:
            return active_target, active_valid

        step_times = np.asarray(time_frame[raw_start:raw_end:factor], dtype=np.float64)[:output_len]
        n_targets = min(int(targets.shape[0]), int(go_cues.shape[0]))
        for target_idx in range(n_targets):
            cue_time = go_cues[target_idx]
            if not np.isfinite(cue_time):
                continue
            next_cues = go_cues[target_idx + 1 : n_targets]
            finite_next = next_cues[np.isfinite(next_cues)]
            if finite_next.size:
                mask = (step_times >= cue_time) & (step_times < finite_next[0])
            else:
                mask = step_times >= cue_time
            active_target[mask] = targets[target_idx]
            active_valid[mask] = True
        return active_target, active_valid

    def _primary_target_tensor(self):
        if self.target_raw_task.ndim == 3:
            return self.target_raw_task[:, 0, :]
        return self.target_raw_task

    def _target_for_segment(self, start):
        if self.target_raw_task.ndim == 3:
            return self.target_raw_task[start, 0, :]
        return self.target_raw_task[start]

    def _transform_targets_to_cursor(self, target):
        mode = self.target_transform_mode.lower()
        if isinstance(self.scale_target_to_cursor, bool) and not self.scale_target_to_cursor:
            mode = "none"

        if mode in {"none", "raw"}:
            self.target_scale = 1.0
            self.target_affine = None
            return target
        if mode == "scalar":
            self.target_scale = self._resolve_target_scale()
            self.target_affine = None
            return target * float(self.target_scale)
        if mode == "affine":
            self.target_scale = 1.0
            self.target_affine = self._estimate_target_affine()
            return self._apply_target_affine(target, self.target_affine)
        if mode == "trial_info_offset":
            self.target_scale = 1.0
            self.target_affine = None
            offsets = getattr(self, "target_info_offsets", None)
            if offsets is None:
                raise ValueError(
                    f"{self.dataset_name} target_transform_mode='trial_info_offset' requires xOffset/yOffset."
                )
            offsets = offsets.to(dtype=target.dtype, device=target.device)
            if target.ndim == 3:
                offsets = offsets[:, None, :]
            valid = getattr(self, "target_valid_mask", None)
            if valid is None:
                valid = torch.ones(target.shape[:-1], dtype=torch.bool, device=target.device)
            else:
                valid = valid.to(device=target.device)
            while valid.ndim < target.ndim:
                valid = valid.unsqueeze(-1)
            transformed = target - offsets
            return torch.where(valid, transformed, torch.zeros_like(transformed))
        raise ValueError(f"Unsupported {self.dataset_name} target_transform_mode: {self.target_transform_mode}")

    def _estimate_target_affine(self):
        targets = []
        endpoints = []
        training_segment_indices = []
        tail_len = max(1, int(round(0.2 / self.dt)))
        alignment_endpoints = getattr(self, "target_alignment_endpoints", None)

        calibration_indices = list(getattr(self, "ind_train", []))
        for segment_idx in calibration_indices:
            trial_results = getattr(self, "loaded_trial_results", None)
            if trial_results is not None and int(trial_results[segment_idx]) != SUCCESS_RESULT_CODE:
                continue
            start, end = self.time_segments[segment_idx]
            start = int(start)
            end = int(end)
            if end <= start:
                continue
            target = self._target_for_segment(start)
            if not torch.isfinite(target).all() or torch.linalg.vector_norm(target) <= TARGET_MIN_NORM:
                continue
            if alignment_endpoints is not None and segment_idx < len(alignment_endpoints):
                endpoint = alignment_endpoints[segment_idx]
            else:
                tail_start = max(start, end - tail_len)
                endpoint = self.position[tail_start:end].mean(dim=0)
            if not torch.isfinite(endpoint).all():
                continue
            targets.append(target)
            endpoints.append(endpoint)
            training_segment_indices.append(int(segment_idx))

        try:
            affine, diagnostics = _fit_huber_affine(targets, endpoints)
        except ValueError as exc:
            raise ValueError(
                f"{self.dataset_name}/{self.filename} 无法仅用训练 trial 拟合 target affine：{exc}"
            ) from exc

        diagnostics["training_segment_indices"] = training_segment_indices
        self.target_affine_diagnostics = diagnostics
        logger.info(
            "%s/%s train-only robust affine: pairs=%d, median_residual=%.6f, "
            "normalized_median_residual=%.6f, iterations=%d, converged=%s",
            self.dataset_name,
            self.filename,
            diagnostics["pair_count"],
            diagnostics["median_residual"],
            diagnostics["normalized_median_residual"],
            diagnostics["iterations"],
            diagnostics["converged"],
        )
        return affine

    def _apply_target_affine(self, target, affine):
        original_shape = target.shape
        flat = target.reshape(-1, 2).float()
        design = torch.cat([flat, torch.ones(flat.shape[0], 1, dtype=flat.dtype)], dim=1)
        transformed = design @ affine.to(dtype=flat.dtype)
        return transformed.reshape(original_shape)

    def _build_trial_environment(self):
        total_len = int(self.samples.shape[0])
        if self.target_raw.ndim == 2:
            return build_non_maze_trial_environment(
                total_len=total_len,
                time_segments=self.time_segments,
                target_pos=self.target_raw,
                target_slots=self.target_slots,
                end_inclusive=False,
            )

        if self.target_raw.ndim != 3:
            raise ValueError(f"target_raw must be [T,2] or [T,N,2], got {tuple(self.target_raw.shape)}")

        target_slots = max(self.target_slots, int(self.target_raw.shape[1]))
        barrier_pos = torch.zeros(total_len, 9, 4, dtype=torch.float32)
        target_pos = torch.zeros(total_len, target_slots, 2, dtype=torch.float32)
        usable_slots = min(target_slots, int(self.target_raw.shape[1]))
        for start, end in self.time_segments:
            start = int(start)
            end = int(end)
            if end <= start:
                continue
            target_pos[start:end, :usable_slots, :] = self.target_raw[start:end, :usable_slots, :]
        return barrier_pos, target_pos

    def _resolve_target_scale(self):
        if isinstance(self.scale_target_to_cursor, bool):
            if not self.scale_target_to_cursor:
                return 1.0
            return self._estimate_target_scale()
        if self.scale_target_to_cursor is None:
            return 1.0
        scale = float(self.scale_target_to_cursor)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"scale_target_to_cursor must be True, False, or a positive number, got {scale}.")
        return scale

    def _estimate_target_scale(self):
        targets = []
        endpoints = []
        tail_len = max(1, int(round(0.2 / self.dt)))
        alignment_endpoints = getattr(self, "target_alignment_endpoints", None)

        for segment_idx, (start, end) in enumerate(self.time_segments):
            start = int(start)
            end = int(end)
            if end <= start:
                continue
            target = self._target_for_segment(start)
            if torch.linalg.vector_norm(target) <= 1e-6:
                continue
            if alignment_endpoints is not None and segment_idx < len(alignment_endpoints):
                endpoint = alignment_endpoints[segment_idx]
            else:
                tail_start = max(start, end - tail_len)
                endpoint = self.position[tail_start:end].mean(dim=0)
            if not torch.isfinite(endpoint).all():
                continue
            targets.append(target)
            endpoints.append(endpoint)

        if not targets:
            return 1.0

        targets = torch.stack(targets).float()
        endpoints = torch.stack(endpoints).float()
        denominator = torch.sum(targets * targets)
        if denominator <= 1e-12:
            return 1.0
        scale = torch.sum(endpoints * targets) / denominator
        scale_value = float(scale.item())
        if not np.isfinite(scale_value) or scale_value <= 0:
            return 1.0
        return scale_value

    def _build_labels(self):
        requested = _predict_value_list(self.predict_value)
        sources = {}
        for key, attr in {
            "velocity": "velocity",
            "position": "position",
            "acceleration": "acceleration",
            "force": "force",
            "emg": "emg",
        }.items():
            if hasattr(self, attr):
                sources[key] = getattr(self, attr)

        labels = {}
        for key in requested:
            if key in sources:
                labels[key] = sources[key]
            elif not _is_keyframe_request(key):
                raise ValueError(f"Unsupported {self.dataset_name} predict_value: {key}")

        if self.key_frame_extract or len(labels) != 1:
            return labels
        return next(iter(labels.values()))

    def split_data(self):
        total_segments = int(self.time_segments.shape[0])
        train_len = max(1, math.floor(self.train_ratio * total_segments))
        val_len = max(1, math.floor((total_segments - train_len) / 2))
        if train_len + val_len >= total_segments:
            val_len = max(0, total_segments - train_len - 1)

        self.ind_train = list(range(0, train_len))
        self.ind_val = list(range(train_len, train_len + val_len))
        self.ind_test = list(range(train_len + val_len, total_segments))

    def plot_trial_map_trajectory(self, trial_index_for_show=None, max_trials=4, **plot_kwargs):
        """可视化已经提取出的完整 trial 环境与轨迹，用于人工检查。"""
        plot_segments = self.time_segments.astype(int).copy()
        # Dryad/Jango 的 time_segments 是 [start, end)，绘图函数期望闭区间 end。
        plot_segments[:, 1] = np.maximum(plot_segments[:, 0], plot_segments[:, 1] - 1)

        if trial_index_for_show is None:
            test_indices = np.asarray(self.ind_test, dtype=int)
            if max_trials is not None:
                test_indices = test_indices[:int(max_trials)]
            trials_to_show = test_indices.tolist()
        elif isinstance(trial_index_for_show, (int, np.integer)):
            trials_to_show = [int(trial_index_for_show)]
        else:
            trials_to_show = [int(i) for i in trial_index_for_show]

        from neural_bat.getData.raw_data_process import plot_trial_map_trajectory

        plot_kwargs.setdefault("pos_offset", (0, 0))
        plot_kwargs.setdefault("auto_lim", True)
        # 默认仅按本次显示的 trial 计算统一坐标范围，使这些 trial 恰好铺满画面。
        # 如需按整段 position 统一，可传 auto_lim_scope="all"；
        # 也可直接传 xlim=(...) / ylim=(...) 手动指定统一范围。
        plot_kwargs.setdefault("auto_lim_scope", "shown")
        return plot_trial_map_trajectory(
            position=self.position,
            barrier_pos=self.barrier_pos,
            target_pos=self.target_pos,
            segments=plot_segments,
            trial_index_for_show=trials_to_show,
            **plot_kwargs,
        )

    @staticmethod
    def _coerce_plot_stat(value, fallback, dtype=torch.float32):
        if value is None:
            value = fallback
        stat = torch.as_tensor(value, dtype=dtype).detach().clone()
        if stat.numel() == 0:
            stat = torch.as_tensor(fallback, dtype=dtype).detach().clone()
        return stat

    def _resolve_plot_position_stats(self, pos_mean=None, pos_std=None, pos_shift=None):
        dtype = self.position.dtype if hasattr(self, "position") else torch.float32
        position = self.position.float()

        mean_fallback, std_fallback = _position_xy_stats(position)

        def _first_not_none(*values):
            for item in values:
                if item is not None:
                    return item
            return None

        mean = self._coerce_plot_stat(
            _first_not_none(pos_mean, getattr(self, "trial_map_pos_mean", None), getattr(self, "pos_mean", None)),
            mean_fallback,
            dtype=dtype,
        )
        std = self._coerce_plot_stat(
            _first_not_none(pos_std, getattr(self, "trial_map_pos_std", None), getattr(self, "pos_std", None)),
            std_fallback,
            dtype=dtype,
        )
        std = torch.where(torch.abs(std) < 1e-8, torch.ones_like(std), std)
        shift = self._coerce_plot_stat(
            _first_not_none(pos_shift, getattr(self, "trial_map_pos_shift", None), getattr(self, "pos_shift", None)),
            torch.zeros(2, dtype=dtype),
            dtype=dtype,
        )
        return mean, std, shift

    @staticmethod
    def _standardize_position_for_trial_map(position, pos_mean, pos_std):
        mean = torch.as_tensor(pos_mean, dtype=position.dtype, device=position.device)
        std = torch.as_tensor(pos_std, dtype=position.dtype, device=position.device)
        std = torch.where(torch.abs(std) < 1e-8, torch.ones_like(std), std)
        return (position - mean) / std

    @staticmethod
    def _plot_map_tensor(map_tensor, title, figsize=(6, 6), dpi=100):
        import matplotlib.pyplot as plt

        map_np = map_tensor.detach().cpu().float().numpy()
        if map_np.ndim == 3 and map_np.shape[0] >= 3:
            image = np.moveaxis(np.clip(map_np[:3], 0.0, 1.0), 0, -1)
        elif map_np.ndim == 3:
            image = np.clip(map_np[0], 0.0, 1.0)
        else:
            image = np.clip(map_np, 0.0, 1.0)

        _, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.imshow(image, origin="lower", interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.tight_layout()

    def plot_reconstructed_trial_map(
        self,
        trial_index_for_show=None,
        max_trials=4,
        pos_mean=None,
        pos_std=None,
        pos_shift=None,
        multi_channel_map=True,
        normalize_ae_input_env=True,
        match_gt_history_to_input=False,
        dynamic_map=True,
        seq_len=36,
        pooled=True,
        position_is_normalized=False,
        title=None,
        figsize=(6, 6),
        dpi=100,
        return_maps=False,
    ):
        """可视化 Trial_map_AE 训练时的重建监督目标 map。

        默认复现当前 V4/V5 renderer 的 gt_map 构造：get_trial_map -> update_position；
        pooled=True 时再应用 MaxPool2d(4)，得到 decoder_map 对齐的 100x100 监督图。
        """
        from neural_bat.getData.raw_data_process import MultiTaskDataWapper
        import matplotlib.pyplot as plt

        if isinstance(trial_index_for_show, (int, np.integer)):
            trials_to_show = [int(trial_index_for_show)]
        elif trial_index_for_show is None:
            test_indices = np.asarray(getattr(self, "ind_test", []), dtype=int)
            if test_indices.size == 0:
                limit = len(self.time_segments) if max_trials is None else min(len(self.time_segments), int(max_trials))
                test_indices = np.arange(limit, dtype=int)
            elif max_trials is not None:
                test_indices = test_indices[:int(max_trials)]
            trials_to_show = test_indices.tolist()
        else:
            trials_to_show = [int(i) for i in trial_index_for_show]

        resolved_mean, resolved_std, resolved_shift = self._resolve_plot_position_stats(
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )

        class _TrialMapPlotContext:
            pass

        context = _TrialMapPlotContext()
        context.pos_mean = resolved_mean
        context.pos_std = resolved_std
        context.pos_shift = resolved_shift
        context.canvas_mode = getattr(self, "trial_map_canvas_mode", "fixed")
        context.canvas_n_sigma = getattr(self, "trial_map_canvas_n_sigma", 4.0)
        context.canvas_target_px = getattr(self, "trial_map_canvas_target_px", 3.0)
        context.cursor_interp = getattr(self, "trial_map_cursor_interp", 1)

        wrapper = MultiTaskDataWapper(
            context,
            mark_targetFlag=True,
            multi_channel_map=multi_channel_map,
            normalize_ae_input_env=normalize_ae_input_env,
        )

        maps = []
        for trial_idx in trials_to_show:
            if trial_idx < 0 or trial_idx >= len(self.time_segments):
                continue

            start, end = map(int, self.time_segments[trial_idx])
            if end <= start:
                continue

            barriers = self.barrier_pos[start:end]
            targets = self.target_pos[start:end]
            barrier = barriers[0:1]
            target = targets[0:1]
            pos = self.position[start:end, :2].float()
            if not position_is_normalized:
                pos = self._standardize_position_for_trial_map(pos, resolved_mean, resolved_std)

            trial_map = wrapper.get_trial_map(
                barrier,
                target,
                pos_mean=resolved_mean,
                pos_std=resolved_std,
                pos_shift=resolved_shift,
            )
            trial_detail = wrapper.prepare_AE_inputV4(
                barrier,
                target,
                len=seq_len,
                pos_mean=resolved_mean,
                pos_std=resolved_std,
                pos_shift=resolved_shift,
            )

            prev_pos = None
            for step in range(pos.shape[0]):
                current_barrier = barriers[step:step + 1]
                current_target = targets[step:step + 1]
                if (
                    step > 0
                    and dynamic_map
                    and (
                        not torch.equal(current_barrier, barrier)
                        or not torch.equal(current_target, target)
                    )
                ):
                    barrier = current_barrier
                    target = current_target
                    trial_map = wrapper.get_trial_map(
                        barrier,
                        target,
                        pos_mean=resolved_mean,
                        pos_std=resolved_std,
                        pos_shift=resolved_shift,
                    )
                    trial_detail = wrapper.prepare_AE_inputV4(
                        barrier,
                        target,
                        len=seq_len,
                        pos_mean=resolved_mean,
                        pos_std=resolved_std,
                        pos_shift=resolved_shift,
                    )

                current_pos = pos[step:step + 1]
                trial_map = wrapper.update_position(
                    trial_map,
                    current_pos,
                    pos_mean=resolved_mean,
                    pos_std=resolved_std,
                    pos_shift=resolved_shift,
                    prev_position=prev_pos,
                )
                trial_detail = wrapper.upadta_AE_inputV4(trial_detail, current_pos)
                prev_pos = current_pos

            if match_gt_history_to_input:
                gt_map = wrapper.rebuild_trial_map_from_detail(
                    trial_detail,
                    pos_mean=resolved_mean,
                    pos_std=resolved_std,
                    pos_shift=resolved_shift,
                )
            else:
                gt_map = trial_map

            if pooled:
                gt_map = torch.nn.functional.max_pool2d(gt_map, kernel_size=4, stride=4)

            map_tensor = gt_map[0].detach().cpu()
            maps.append(map_tensor)
            map_title = title or f"{self.filename} - Trial {trial_idx} reconstruction gt_map"
            map_title = f"{map_title} ({tuple(map_tensor.shape)})"
            self._plot_map_tensor(map_tensor, map_title, figsize=figsize, dpi=dpi)

        if maps:
            plt.show()
        if return_maps:
            return maps
        return None

    def plot_trial_map_trajectory_overlay(
        self,
        trial_index_for_show=None,
        max_trials=4,
        pos_mean=None,
        pos_std=None,
        pos_shift=None,
        title=None,
        figsize_per_trial=(4, 4),
        figsize_combined=(8, 8),
        dpi=100,
    ):
        """在归一化坐标空间中可视化 trial 的轨迹线与 target 形态（非 RGB 热力图）。

        每个 trial 一张子图：轨迹为实线，target 为标记点。额外增加一张合并视图，
        将 trial_index_for_show 内所有 trial 画在同一张画布上。

        坐标空间取决于 trial_map_canvas_mode：
        - "normalized": z-score 空间，范围 [-N, N]（N = trial_map_canvas_n_sigma）
        - "sigma": z-score 视图，范围 [-N, N]，用于查看 sigma canvas 下的标准化形态
        - "fixed": 物理像素坐标（默认 [-200, 200]）
        """
        import matplotlib.pyplot as plt

        if isinstance(trial_index_for_show, (int, np.integer)):
            trials_to_show = [int(trial_index_for_show)]
        elif trial_index_for_show is None:
            test_indices = np.asarray(getattr(self, "ind_test", []), dtype=int)
            if test_indices.size == 0:
                limit = len(self.time_segments) if max_trials is None else min(len(self.time_segments), int(max_trials))
                test_indices = np.arange(limit, dtype=int)
            elif max_trials is not None:
                test_indices = test_indices[:int(max_trials)]
            trials_to_show = test_indices.tolist()
        else:
            trials_to_show = [int(i) for i in trial_index_for_show]

        resolved_mean, resolved_std, resolved_shift = self._resolve_plot_position_stats(
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )

        canvas_mode = getattr(self, "trial_map_canvas_mode", "fixed")
        n_sigma = float(getattr(self, "trial_map_canvas_n_sigma", 4.0))

        # ---- 确定坐标范围和标题 ----
        use_standardized_view = canvas_mode in ("normalized", "sigma")
        if use_standardized_view:
            xlim = (-n_sigma, n_sigma)
            ylim = (-n_sigma, n_sigma)
            coord_label = "z-score"
        else:
            xlim = (-200, 200)
            ylim = (-200, 200)
            coord_label = "physical (fixed)"

        n_trials = len(trials_to_show)
        # ---- 第一视图：每个 trial 独立子图 ----
        n_cols = min(n_trials, 4)
        n_rows = max(1, (n_trials + n_cols - 1) // n_cols)
        fig1, axes1 = plt.subplots(n_rows, n_cols, figsize=(figsize_per_trial[0] * n_cols,
                                                             figsize_per_trial[1] * n_rows), dpi=dpi)
        if n_trials == 1:
            axes1 = np.array([axes1])
        axes1 = np.atleast_1d(axes1).flatten()

        all_traj = []  # 收集标准化后的轨迹 + target，供合并视图使用

        for idx, trial_idx in enumerate(trials_to_show):
            ax = axes1[idx]
            start, end = int(self.time_segments[trial_idx][0]), int(self.time_segments[trial_idx][1])
            if end <= start:
                continue

            pos_raw = self.position[start:end, :2].float()
            if use_standardized_view:
                pos = self._standardize_position_for_trial_map(pos_raw, resolved_mean, resolved_std)
            else:
                pos = pos_raw
            pos_np = pos.cpu().numpy()

            # 轨迹线
            ax.plot(pos_np[:, 0], pos_np[:, 1], linewidth=0.8, color="steelblue", label="trajectory")
            # 起点 / 终点
            ax.scatter(pos_np[0, 0], pos_np[0, 1], marker='o', color='green', s=40, zorder=5, label="start")
            ax.scatter(pos_np[-1, 0], pos_np[-1, 1], marker='s', color='red', s=40, zorder=5, label="end")

            # target: 取 trial 首个时间步的 target（逐 trial 不变时即唯一 target）
            tgt_raw = self.target_pos[start:end]
            if isinstance(tgt_raw, torch.Tensor):
                tgt_raw = tgt_raw.float()
            if tgt_raw.ndim == 3:
                tgt_slice = tgt_raw[0:1]  # (1, slots, 2) 取第一个时间步
            elif tgt_raw.ndim == 2:
                tgt_slice = tgt_raw[0:1]  # (1, 2) 即 slot 0

            # 先过滤 padding slot，再转换到绘图坐标；否则 [0, 0] padding 会被 z-score 成假 target。
            if tgt_slice.ndim == 3:
                tgt_points = tgt_slice[0]
            else:
                tgt_points = tgt_slice.reshape(-1, tgt_slice.shape[-1])
            valid_tgt = torch.isfinite(tgt_points).all(dim=-1) & (tgt_points.abs().sum(dim=-1) > 1e-6)
            tgt_points = tgt_points[valid_tgt]
            if use_standardized_view and tgt_points.numel() > 0:
                mean_t = torch.as_tensor(resolved_mean, dtype=torch.float32)
                std_t = torch.as_tensor(resolved_std, dtype=torch.float32)
                shift_t = torch.as_tensor(resolved_shift, dtype=torch.float32)
                std_t = torch.where(torch.abs(std_t) < 1e-8, torch.ones_like(std_t), std_t)
                tgt_points = (tgt_points - shift_t - mean_t) / std_t
            tgt_flat = tgt_points.cpu().numpy()
            if tgt_flat.size > 0:
                ax.scatter(tgt_flat[:, 0], tgt_flat[:, 1], marker='x', color='darkorange',
                           s=80, linewidths=1.5, zorder=6, label="target")

            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect("equal")
            ax.axhline(0, color="gray", linewidth=0.3, linestyle="--")
            ax.axvline(0, color="gray", linewidth=0.3, linestyle="--")
            ax.set_title(f"Trial {trial_idx}", fontsize=9)
            ax.set_xlabel(f"x ({coord_label})")
            ax.set_ylabel(f"y ({coord_label})")
            ax.legend(fontsize=7, loc="upper right")

            # 保存标准化数据供合并视图使用
            all_traj.append((trial_idx, pos_np, tgt_flat))

        # 隐藏多余的子图
        for idx in range(n_trials, len(axes1)):
            axes1[idx].set_visible(False)

        fig1.suptitle(title or f"{self.filename} — per-trial trajectory overlay ({canvas_mode})",
                      fontsize=11, y=1.01)
        fig1.tight_layout()

        # ---- 第二视图：所有 trial 合并在一张画布上 ----
        fig2, ax2 = plt.subplots(figsize=figsize_combined, dpi=dpi)
        colors = plt.cm.tab10(np.linspace(0, 1, max(n_trials, 1)))

        for i, (trial_idx, pos_np, tgt_flat) in enumerate(all_traj):
            ax2.plot(pos_np[:, 0], pos_np[:, 1], color=colors[i], linewidth=0.8,
                     label=f"trial {trial_idx}")
            if tgt_flat.size > 0:
                ax2.scatter(tgt_flat[:, 0], tgt_flat[:, 1], color=colors[i],
                            marker='x', s=60, linewidths=1.2, zorder=6)

        ax2.set_xlim(xlim)
        ax2.set_ylim(ylim)
        ax2.set_aspect("equal")
        ax2.axhline(0, color="gray", linewidth=0.5)
        ax2.axvline(0, color="gray", linewidth=0.5)
        ax2.set_xlabel(f"x ({coord_label})")
        ax2.set_ylabel(f"y ({coord_label})")
        ax2.set_title(title or f"{self.filename} — all trials overlay ({canvas_mode})", fontsize=11)
        ax2.legend(fontsize=7, loc="upper right", ncol=max(1, n_trials // 6))
        fig2.tight_layout()

        plt.show()
        return all_traj


class DatasetLoader_Dryad_Jango:
    def __init__(
        self,
        basepath,
        num_steps=1,
        dt=0.004,
        ratio_val=0.1,
        biological_delay=0,
        spike_sorting=False,
        label_series=False,
        random_val=False,
        extend_data=True,
        sample_duration=2,
        bin_width=None,
        stride=None,
        remove_segments_inactive=False,
        dtype=torch.float32,
        p_drop=0.0,
        p_insert=0.0,
        jitter_sigma=0.0,
        predict_value="velocity",
        testFlag=False,
        continuous_trial=True,
        continuous_test_trial=True,
        mix_continuous_uncontinuous=False,
        padding="zeros",
        trial_map=False,
        ras_data=True,
        output_feedback_add_keyFrame=False,
        keyframe_soft_rolling_coords=False,
        keyframe_soft_rolling_window=15,
        keyframe_soft_rolling_confidence_power=1.0,
        use_keyframe_cache=True,
        keyframe_cache_dir=None,
        keyframe_cache_key=None,
        scale_target_to_cursor=True,
        trial_map_canvas_mode="fixed",
        trial_map_canvas_n_sigma=4.0,
        trial_map_canvas_target_px=3.0,
        trial_map_cursor_interp=1,
        trial_map_feedback_future_horizon=0,
        dataset_name="Jango",
        file_glob="Jango_*.mat",
        target_source="corners",
        target_transform_mode="scalar",
        target_trial_offset=0,
        trial_window_mode="start_to_next_start",
        target_slots=3,
        include_failed_trials=False,
        evaluate_all_trials_as_test=False,
        Aug_Train_Synthetic_Trajectory=False,
        Aug_Train_Target_add=False,
    ):
        self.basepath = basepath
        self.num_steps = num_steps
        self.dt = float(dt)
        self.ratio_val = ratio_val
        self.biological_delay = biological_delay
        self.spike_sorting = spike_sorting
        self.label_series = label_series
        self.random_val = random_val
        self.extend_data = extend_data
        self.sample_duration = sample_duration
        self.remove_segments_inactive = remove_segments_inactive
        self.dtype = dtype
        self.p_drop = p_drop
        self.p_insert = p_insert
        self.jitter_sigma = jitter_sigma
        self.predict_value = predict_value
        self.testFlag = testFlag
        self.continuous_trial = continuous_trial
        self.continuous_test_trial = continuous_test_trial
        self.mix_continuous_uncontinuous = mix_continuous_uncontinuous
        self.padding = padding
        self.trial_map = bool(trial_map)
        self.ras_data = bool(ras_data)
        self.output_feedback_add_keyFrame = bool(output_feedback_add_keyFrame)
        self.keyframe_soft_rolling_coords = bool(keyframe_soft_rolling_coords)
        self.keyframe_soft_rolling_window = int(keyframe_soft_rolling_window)
        self.keyframe_soft_rolling_confidence_power = float(keyframe_soft_rolling_confidence_power)
        self.use_keyframe_cache = bool(use_keyframe_cache)
        self.keyframe_cache_dir = keyframe_cache_dir
        self.keyframe_cache_key = keyframe_cache_key
        self.scale_target_to_cursor = scale_target_to_cursor
        self.trial_map_pos_mean = None
        self.trial_map_pos_std = None
        self.trial_map_pos_shift = (0, 0)  # MAZE 专属偏移；非 MAZE 数据集不加 shift
        self.trial_map_canvas_mode = trial_map_canvas_mode
        self.trial_map_canvas_n_sigma = float(trial_map_canvas_n_sigma)
        self.trial_map_canvas_target_px = float(trial_map_canvas_target_px)
        self.trial_map_cursor_interp = int(trial_map_cursor_interp)
        self.trial_map_feedback_future_horizon = int(trial_map_feedback_future_horizon or 0)
        self.dataset_name = str(dataset_name)
        self.file_glob = str(file_glob)
        self.target_source = str(target_source)
        self.target_transform_mode = str(target_transform_mode)
        self.target_trial_offset = _normalize_target_trial_offset(target_trial_offset)
        self.trial_window_mode = str(trial_window_mode)
        self.target_slots = max(1, int(target_slots))
        self.include_failed_trials = bool(include_failed_trials)
        self.evaluate_all_trials_as_test = bool(evaluate_all_trials_as_test)
        self.Aug_Train_Synthetic_Trajectory = Aug_Train_Synthetic_Trajectory
        self.Aug_Train_Target_add = Aug_Train_Target_add

        self.bin_width = self.dt if bin_width is None else bin_width
        self.stride = self.dt if stride is None else stride
        self.n_time_steps = max(1, int(round(float(sample_duration) / self.dt)))
        self.canonical_unit_names = self._scan_canonical_unit_names()

    def _scan_canonical_unit_names(self):
        base = Path(self.basepath)
        if not base.exists():
            return []

        unit_names = set()
        for mat_file in sorted(base.glob(self.file_glob)):
            try:
                with h5py.File(mat_file, "r") as h5_file:
                    unit_names.update(_read_string_refs(h5_file, h5_file["xds"]["unit_names"]))
            except OSError as exc:
                logger.warning(
                    "Skipping unreadable %s file %s while building canonical map: %s",
                    self.dataset_name,
                    mat_file,
                    exc,
                )

        canonical = sorted(unit_names, key=_unit_sort_key)
        if canonical and len(canonical) != DEFAULT_CANONICAL_CHANNELS:
            logger.warning(
                "%s canonical channel count is %d, expected %d.",
                self.dataset_name,
                len(canonical),
                DEFAULT_CANONICAL_CHANNELS,
            )
        return canonical

    def _ensure_canonical_unit_names(self, filename):
        if self.canonical_unit_names:
            return self.canonical_unit_names

        file_path = Path(self.basepath) / (filename if str(filename).endswith(".mat") else f"{filename}.mat")
        with h5py.File(file_path, "r") as h5_file:
            self.canonical_unit_names = sorted(
                _read_string_refs(h5_file, h5_file["xds"]["unit_names"]),
                key=_unit_sort_key,
            )
        return self.canonical_unit_names

    def get_single_session_data(
        self,
        filename,
        nb_inputs=96,
        zscore=False,
        label_stats_override=None,
        stats_only=False,
    ):
        if self.trial_map and self.ras_data:
            raise ValueError(f"DatasetLoader_Dryad_{self.dataset_name} requires ras_data=False when trial_map=True.")

        canonical_unit_names = self._ensure_canonical_unit_names(filename)
        dataset = DryadJangoSession(
            file_path=self.basepath,
            filename=filename,
            canonical_unit_names=canonical_unit_names,
            dt=self.dt,
            train_ratio=0.5,
            predict_value=self.predict_value,
            key_frame_extract=self.output_feedback_add_keyFrame,
            keyframe_soft_rolling_coords=self.keyframe_soft_rolling_coords,
            keyframe_soft_rolling_window=self.keyframe_soft_rolling_window,
            keyframe_soft_rolling_confidence_power=self.keyframe_soft_rolling_confidence_power,
            use_keyframe_cache=self.use_keyframe_cache,
            keyframe_cache_dir=self.keyframe_cache_dir,
            keyframe_cache_key=self.keyframe_cache_key,
            scale_target_to_cursor=self.scale_target_to_cursor,
            trial_map_canvas_mode=self.trial_map_canvas_mode,
            trial_map_canvas_n_sigma=self.trial_map_canvas_n_sigma,
            trial_map_canvas_target_px=self.trial_map_canvas_target_px,
            trial_map_cursor_interp=self.trial_map_cursor_interp,
            dataset_name=self.dataset_name,
            target_source=self.target_source,
            target_transform_mode=self.target_transform_mode,
            target_trial_offset=self.target_trial_offset,
            trial_window_mode=self.trial_window_mode,
            target_slots=self.target_slots,
            include_failed_trials=self.include_failed_trials,
        )
        dataset_test = dataset
        predict_keys = normalize_predict_value_keys(self.predict_value)
        label_stats = {}

        ind_tv = dataset.ind_train + dataset.ind_val
        requested_n_val = int(np.round(dataset.segmentsNum * self.ratio_val))
        requested_n_val = min(max(requested_n_val, 0), max(len(ind_tv) - 1, 0))
        # affine/auto offset 已使用 Session 的 ind_train 校准；外层重切时禁止把这些 trial 放入 val。
        has_target_calibration = (
            dataset.target_affine is not None
            or dataset.requested_target_trial_offset == "auto"
        )
        if has_target_calibration:
            protected_calibration_indices = set(dataset.ind_train)
            validation_pool = [
                index for index in ind_tv if index not in protected_calibration_indices
            ]
        else:
            protected_calibration_indices = set()
            validation_pool = list(ind_tv)
        n_val = min(requested_n_val, len(validation_pool))
        if n_val < requested_n_val:
            logger.warning(
                "%s/%s 为避免 target 校准泄漏，将 validation trial 数从 %d 限制为 %d。",
                self.dataset_name,
                dataset.filename,
                requested_n_val,
                n_val,
            )

        if self.random_val and n_val > 0:
            max_start = max(1, len(validation_pool) - n_val)
            start_idx = np.random.choice(a=np.arange(max_start), size=1)[0]
            ind_val = np.array(validation_pool[start_idx:start_idx + n_val], dtype=int)
            ind_train = np.array(sorted(set(ind_tv) - set(ind_val)), dtype=int)
        elif n_val > 0:
            ind_val = np.array(validation_pool[-n_val:], dtype=int)
            ind_train = np.array(sorted(set(ind_tv) - set(ind_val)), dtype=int)
        else:
            ind_train = np.array(ind_tv, dtype=int)
            ind_val = np.array([], dtype=int)

        evaluation_test_indices = self._resolve_evaluation_test_indices(dataset_test)
        self.test_source_trial_ids = dataset_test.raw_trial_indices[evaluation_test_indices].tolist()
        self.test_source_file = dataset_test.full_path
        if self.evaluate_all_trials_as_test:
            logger.info(
                "%s/%s 全 trial 评估已启用：test trial=%d（原 held-out test trial=%d）；"
                "train/val 仍保留用于统计量、模型构造及 target 校准。",
                self.dataset_name,
                dataset.filename,
                len(evaluation_test_indices),
                len(dataset_test.ind_test),
            )

        self.last_session_split_diagnostics = {
            "filename": dataset.filename,
            "calibration_indices": sorted(protected_calibration_indices),
            "train_indices": ind_train.tolist(),
            "validation_indices": ind_val.tolist(),
            "held_out_test_indices": list(dataset.ind_test),
            "test_indices": evaluation_test_indices.tolist(),
            "evaluate_all_trials_as_test": self.evaluate_all_trials_as_test,
        }

        spikes = dataset.samples
        spikes_testdat = dataset_test.samples
        labels = dataset.labels
        labels_testdat = dataset_test.labels
        self.last_train_label_moments = self._label_moments_from_trials(
            labels,
            dataset.time_segments,
            ind_train,
        )
        if stats_only:
            return self.last_train_label_moments

        label_stats = {}
        if zscore:
            labels, labels_testdat, label_stats = self._standardize_labels(
                labels,
                labels_testdat,
                label_stats_override=label_stats_override,
            )
        self.last_label_stats = label_stats

        if isinstance(labels, dict):
            add_keyframe_fields(
                labels,
                dataset,
                predict_keys,
                label_stats=label_stats if zscore else None,
            )
            add_keyframe_fields(
                labels_testdat,
                dataset_test,
                predict_keys,
                label_stats=label_stats if zscore else None,
            )
            if zscore and self.trial_map and "position" in label_stats:
                self.trial_map_pos_mean, self.trial_map_pos_std = label_stats["position"]
        elif zscore and self.trial_map and "position" in predict_keys and "labels" in label_stats:
            self.trial_map_pos_mean, self.trial_map_pos_std = label_stats["labels"]

        canvas_mode = str(getattr(self, "trial_map_canvas_mode", "fixed")).lower()
        if self.trial_map and canvas_mode in ("sigma", "normalized"):
            mean_is_scalar = (
                self.trial_map_pos_mean is None
                or torch.as_tensor(self.trial_map_pos_mean).numel() == 1
            )
            std_is_scalar = (
                self.trial_map_pos_std is None
                or torch.as_tensor(self.trial_map_pos_std).numel() == 1
            )
            if mean_is_scalar or std_is_scalar:
                self.trial_map_pos_mean, self.trial_map_pos_std = self._position_stats_from_trials(
                    dataset.position,
                    dataset.time_segments,
                    ind_train,
                )

        if self.trial_map:
            dataset.trial_map_pos_mean = self.trial_map_pos_mean
            dataset.trial_map_pos_std = self.trial_map_pos_std
            dataset.trial_map_pos_shift = self.trial_map_pos_shift

        feedback_future_horizon = int(getattr(self, "trial_map_feedback_future_horizon", 0) or 0)
        if feedback_future_horizon > 0:
            labels = add_feedback_future_targets(
                labels,
                feedback_future_horizon,
                time_segments=dataset.time_segments,
                end_inclusive=False,
            )
            labels_testdat = add_feedback_future_targets(
                labels_testdat,
                feedback_future_horizon,
                time_segments=dataset_test.time_segments,
                end_inclusive=False,
            )

        self.ind_train = ind_train
        self.ind_val = ind_val
        self.ind_test = evaluation_test_indices

        spikes, spikes_testdat = self._match_nb_inputs(spikes, spikes_testdat, nb_inputs)

        if self.trial_map:
            total_len = int(spikes.shape[0])
            test_total_len = int(spikes_testdat.shape[0])
            keyframe_stats = label_stats if zscore else None
            spikes = wrap_trial_map_inputs(
                spikes,
                repeat_env_if_needed(dataset.barrier_pos, total_len),
                repeat_env_if_needed(dataset.target_pos, total_len),
                build_trial_map_extra_fields(
                    dataset,
                    np.arange(total_len),
                    total_len,
                    self.predict_value,
                    enabled=self.output_feedback_add_keyFrame,
                    label_stats=keyframe_stats,
                ),
            )
            spikes_testdat = wrap_trial_map_inputs(
                spikes_testdat,
                repeat_env_if_needed(dataset_test.barrier_pos, test_total_len),
                repeat_env_if_needed(dataset_test.target_pos, test_total_len),
                build_trial_map_extra_fields(
                    dataset_test,
                    np.arange(test_total_len),
                    test_total_len,
                    self.predict_value,
                    enabled=self.output_feedback_add_keyFrame,
                    label_stats=keyframe_stats,
                ),
            )

            # 调试可视化：在 window 切片前查看完整 trial 的环境与轨迹。
            # 需要检查 Dryad/Jango target 缩放、trial 边界或 canvas normalization 时取消注释。
            # dataset.plot_trial_map_trajectory(
            #     trial_index_for_show=0,
            #     title=f"Dryad/Jango 提取后的完整 trial map: {filename}",
            # )
            # 调试可视化 2：复现 Trial_map_AE_V4/V5 的重建监督目标 gt_map。
            # 默认 pooled=True，对齐 decoder_map/loss 使用的 3x100x100 map；
            # 若 cfg.model.feedback_AE_match_gt_history_to_input=True，同步设为 True。
            # dataset.plot_reconstructed_trial_map(
            #     trial_index_for_show=0,
            #     pos_mean=self.trial_map_pos_mean,
            #     pos_std=self.trial_map_pos_std,
            #     pos_shift=self.trial_map_pos_shift,
            #     match_gt_history_to_input=False,
            #     dynamic_map=True,
            ##     pooled=True,
            #     pooled=False,
            #     title=f"Dryad/Jango reconstruction gt_map: {filename}",
            # )
            # dataset.plot_trial_map_trajectory_overlay(
            #     trial_index_for_show=list(range(16)),
            #     pos_mean=self.trial_map_pos_mean,
            #     pos_std=self.trial_map_pos_std,
            #     pos_shift=self.trial_map_pos_shift,
            #     title=f"Dryad/Jango trajectory overlay: {filename}",
            # )

        train_data, train_labels, _ = self.extend_spikes(
            self.ind_train,
            dataset.time_segments,
            spikes,
            labels,
            continuous_trial=self.continuous_trial,
        )
        val_data, val_labels, _ = self.extend_spikes(
            self.ind_val,
            dataset.time_segments,
            spikes,
            labels,
            continuous_trial=self.continuous_trial,
        )

        data_augmentation_kwargs = self._data_augmentation_kwargs()
        if self.Aug_Train_Target_add:
            data_augmentation_kwargs["augment_Flag_Target_Add"] = self.Aug_Train_Target_add
        if self.Aug_Train_Synthetic_Trajectory:
            data_augmentation_kwargs["augment_Flag_Synthetic_Trajectory"] = self.Aug_Train_Synthetic_Trajectory
        train_dataset = self._make_dataset(train_data, train_labels, **data_augmentation_kwargs)
        val_dataset = self._make_dataset(val_data, val_labels)

        test_data, test_labels, _ = self.get_test_spikes(
            self.ind_test,
            dataset_test.time_segments,
            spikes_testdat,
            labels_testdat,
            continusFlag=self.continuous_test_trial,
        )
        if self.continuous_test_trial:
            test_dataset = self._make_dataset(test_data, test_labels)
        else:
            test_dataset = [
                self._make_dataset(data_item, label_item)
                for data_item, label_item in zip(test_data, test_labels)
            ]

        n_train = len(train_dataset)
        n_val = len(val_dataset)
        if self.continuous_test_trial:
            n_test = len(test_dataset)
        else:
            n_test = sum(len(ds) for ds in test_dataset)
        logger.info(
            "Session %s / %s: train=%d, val=%d, test=%d",
            self.dataset_name, filename, n_train, n_val, n_test,
        )

        return train_dataset, val_dataset, test_dataset

    def _resolve_evaluation_test_indices(self, dataset):
        """返回评估视图使用的 trial 索引，不改写训练/校准划分。"""
        if self.evaluate_all_trials_as_test:
            return np.arange(len(dataset.time_segments), dtype=int)
        return np.asarray(dataset.ind_test, dtype=int)

    def _standardize_labels(
        self,
        labels,
        labels_testdat,
        label_stats_override=None,
    ):
        def label_stats_for(value):
            if value.ndim <= 1:
                return value.mean(), value.std()
            reduce_dims = tuple(range(value.ndim - 1))
            return value.mean(dim=reduce_dims), value.std(dim=reduce_dims)

        def resolve_stats(key, value):
            if label_stats_override is None:
                return label_stats_for(value)
            if key not in label_stats_override:
                raise ValueError(
                    f"Missing external z-score stats for label '{key}'. "
                    f"Available keys: {list(label_stats_override.keys())}"
                )
            stats = label_stats_override[key]
            if isinstance(stats, dict):
                mean, std = stats["mean"], stats["std"]
            else:
                mean, std = stats
            mean = torch.as_tensor(mean, dtype=value.dtype, device=value.device)
            std = torch.as_tensor(std, dtype=value.dtype, device=value.device)
            return mean, std

        label_stats = {}
        if isinstance(labels, dict):
            standardized = {}
            standardized_test = {}
            for key, value in labels.items():
                mean, std = resolve_stats(key, value)
                label_stats[key] = (mean, std)
                standardized[key] = _safe_standardize_tensor(value, mean, std)
            for key, value in labels_testdat.items():
                mean, std = label_stats.get(key, resolve_stats(key, value))
                standardized_test[key] = _safe_standardize_tensor(value, mean, std)
            return standardized, standardized_test, label_stats

        mean, std = resolve_stats("labels", labels)
        return (
            _safe_standardize_tensor(labels, mean, std),
            _safe_standardize_tensor(labels_testdat, mean, std),
            {"labels": (mean, std)},
        )

    @staticmethod
    def _label_moments_from_trials(labels, time_segments, trial_indices):
        """统计 train trial 的标签矩，供多 session 合并拟合统一 z-score。"""

        def moments_for(value):
            pieces = []
            total_len = int(value.shape[0])
            for trial_idx in np.asarray(trial_indices, dtype=int):
                if trial_idx < 0 or trial_idx >= len(time_segments):
                    continue
                start, end = map(int, time_segments[trial_idx])
                start = max(0, min(start, total_len))
                end = max(start, min(end, total_len))
                if end > start:
                    pieces.append(value[start:end])
            if not pieces:
                raise ValueError(
                    "无法从空的 Dryad/Jango train trial 中计算标签 z-score 统计量。"
                )

            selected = torch.cat(pieces, dim=0).detach().to(
                device="cpu",
                dtype=torch.float64,
            )
            if selected.ndim <= 1:
                reduce_dims = (0,)
                count = int(selected.numel())
            else:
                reduce_dims = tuple(range(selected.ndim - 1))
                count = int(np.prod(selected.shape[:-1]))
            return {
                "count": count,
                "sum": selected.sum(dim=reduce_dims),
                "sum_sq": selected.square().sum(dim=reduce_dims),
            }

        if isinstance(labels, dict):
            return {key: moments_for(value) for key, value in labels.items()}
        return {"labels": moments_for(labels)}

    @staticmethod
    def _position_stats_from_trials(position, time_segments, trial_indices):
        pieces = []
        total_len = int(position.shape[0])
        for trial_idx in np.asarray(trial_indices, dtype=int):
            if trial_idx < 0 or trial_idx >= len(time_segments):
                continue
            start, end = map(int, time_segments[trial_idx])
            start = max(0, min(start, total_len))
            end = max(start, min(end, total_len))
            if end > start:
                pieces.append(position[start:end])

        if not pieces:
            raise ValueError("无法从空的 Dryad/Jango 训练 trial 中计算 trial-map position stats。")

        train_position = torch.cat(pieces, dim=0).float()
        return _position_xy_stats(train_position)

    def _match_nb_inputs(self, spikes, spikes_testdat, nb_inputs):
        current_inputs = int(spikes.shape[1])
        if nb_inputs == current_inputs:
            return spikes, spikes_testdat
        if nb_inputs == 192 and current_inputs == DEFAULT_CANONICAL_CHANNELS:
            if self.padding == "zeros":
                return (
                    torch.cat((spikes, torch.zeros_like(spikes)), dim=1),
                    torch.cat((spikes_testdat, torch.zeros_like(spikes_testdat)), dim=1),
                )
            return torch.cat((spikes, spikes), dim=1), torch.cat((spikes_testdat, spikes_testdat), dim=1)
        if nb_inputs < current_inputs:
            return spikes[:, :nb_inputs], spikes_testdat[:, :nb_inputs]
        raise ValueError(f"{self.dataset_name} data has {current_inputs} inputs, cannot provide nb_inputs={nb_inputs}.")

    def _data_augmentation_kwargs(self):
        if any([self.p_drop > 0, self.p_insert > 0, self.jitter_sigma > 0]):
            return dict(
                data_augmentation=True,
                p_drop=self.p_drop,
                p_insert=self.p_insert,
                sigma_t=self.jitter_sigma,
            )
        return {}

    def extend_spikes(
        self,
        trial_indx,
        data_indx,
        spike,
        label,
        chunksize=None,
        chunks=None,
        continuous_trial=True,
    ):
        if chunksize is None:
            chunksize = max(1, self.n_time_steps // 10) if self.extend_data else self.n_time_steps
        if chunks is None:
            chunks = self.n_time_steps
        chunksize = max(1, int(chunksize))
        chunks = max(1, int(chunks))

        trial_indx = np.asarray(trial_indx, dtype=int)
        extended_spikes = []
        extended_labels = []
        extended_trials = []

        if bool(continuous_trial):
            if trial_indx.size == 0:
                raise ValueError(f"No {self.dataset_name} trial indices were provided.")
            start = int(data_indx[trial_indx[0], 0])
            end = int(data_indx[trial_indx[-1], 1])
            selected_segments = np.asarray(data_indx[trial_indx], dtype=int)

            for phase_offset in range(0, chunks, chunksize):
                window_start = start + phase_offset
                while window_start + self.n_time_steps <= end:
                    window_end = window_start + self.n_time_steps
                    extended_spikes.append(slice_time_major(spike, window_start, window_end))
                    extended_labels.append(slice_time_major(label, window_start, window_end))

                    owner_pos = int(np.searchsorted(selected_segments[:, 1], window_start, side="right"))
                    owner_pos = min(owner_pos, trial_indx.size - 1)
                    extended_trials.append(torch.tensor(int(trial_indx[owner_pos])))

                    window_start += self.n_time_steps

            if not extended_spikes:
                raise ValueError(
                    f"No {self.dataset_name} samples could be formed with n_time_steps={self.n_time_steps}. "
                    "Try reducing sample_duration."
                )

            return stack_sequence(extended_spikes), stack_sequence(extended_labels), torch.stack(extended_trials)

        for trial_idx in trial_indx:
            start, end = map(int, data_indx[trial_idx])
            trial_len = end - start
            if trial_len < self.n_time_steps:
                continue
            max_offset = trial_len - self.n_time_steps
            for offset in range(0, max_offset + 1, int(chunksize)):
                window_start = start + offset
                window_end = window_start + int(chunks)
                if window_end > end:
                    continue
                extended_spikes.append(slice_time_major(spike, window_start, window_end))
                extended_labels.append(slice_time_major(label, window_start, window_end))
                extended_trials.append(torch.tensor(trial_idx))

        if not extended_spikes:
            raise ValueError(
                f"No {self.dataset_name} samples could be formed with n_time_steps={self.n_time_steps}. "
                "Try reducing sample_duration."
            )

        return stack_sequence(extended_spikes), stack_sequence(extended_labels), torch.stack(extended_trials)

    def get_test_spikes(self, trial_indx, data_indx, spike, label, continusFlag=False):
        trial_indx = np.asarray(trial_indx, dtype=int)
        test_spikes = []
        test_labels = []
        test_trials = []

        for trial_idx in trial_indx:
            start, end = map(int, data_indx[trial_idx])
            test_spikes.append(slice_time_major(spike, start, end))
            test_labels.append(slice_time_major(label, start, end))
            test_trials.append(torch.tensor(trial_idx))

        if not test_spikes:
            raise ValueError(f"No {self.dataset_name} test trials are available.")

        if continusFlag:
            return (
                add_sample_axis(cat_sequence(test_spikes, dim=0)),
                add_sample_axis(cat_sequence(test_labels, dim=0)),
                torch.stack(test_trials),
            )

        return (
            [add_sample_axis(item) for item in test_spikes],
            [add_sample_axis(item) for item in test_labels],
            torch.stack(test_trials),
        )

    def _make_dataset(self, data, labels, **data_augmentation_kwargs):
        if self.ras_data and not self.trial_map:
            return self.to_ras(data, labels, **data_augmentation_kwargs)
        return self.to_dataset(data, labels, **data_augmentation_kwargs)

    def to_ras(self, data, labels, **data_augmentation_kwargs):
        if isinstance(labels, dict):
            labels = convert_dict_to_list(labels)

        ras_data = [[[], []] for _ in data]
        for i, sample in enumerate(data):
            sample_np = sample.detach().cpu().numpy() if isinstance(sample, torch.Tensor) else np.asarray(sample)
            for channel_idx in range(sample_np.shape[-1]):
                spike_times = np.where(sample_np[:, channel_idx] > 0)[0].tolist()
                ras_data[i][0] += spike_times
                ras_data[i][1] += [channel_idx] * len(spike_times)
            ras_data[i] = torch.tensor(ras_data[i], dtype=self.dtype)

        monkey_ds_kwargs = dict(
            nb_steps=data.shape[-2],
            nb_units=data.shape[-1],
            time_scale=1.0,
        )
        return stork.datasets.RasDataset(
            (ras_data, labels),
            dtype=self.dtype,
            **monkey_ds_kwargs,
            **data_augmentation_kwargs,
        )

    def to_dataset(self, data, labels, **data_augmentation_kwargs):
        label_stats = getattr(self, "last_label_stats", None) or {}
        velocity_stats = label_stats.get("velocity")
        if (
            velocity_stats is None
            and normalize_predict_value_keys(self.predict_value) == {"velocity"}
        ):
            # 单目标标签会被 loader 压成 Tensor，其统计量使用历史键 "labels"。
            velocity_stats = label_stats.get("labels")
        if velocity_stats is None:
            velocity_mean = velocity_std = None
        elif isinstance(velocity_stats, dict):
            velocity_mean = velocity_stats["mean"]
            velocity_std = velocity_stats["std"]
        else:
            velocity_mean, velocity_std = velocity_stats
        return to_multitask_dataset(
            data,
            labels,
            dtype=self.dtype,
            trial_map=self.trial_map,
            pos_mean=self.trial_map_pos_mean,
            pos_std=self.trial_map_pos_std,
            pos_shift=self.trial_map_pos_shift,
            canvas_mode=getattr(self, "trial_map_canvas_mode", "fixed"),
            canvas_n_sigma=getattr(self, "trial_map_canvas_n_sigma", 4.0),
            canvas_target_px=getattr(self, "trial_map_canvas_target_px", 3.0),
            cursor_interp=getattr(self, "trial_map_cursor_interp", 1),
            velocity_mean=velocity_mean,
            velocity_std=velocity_std,
            data_augmentation_kwargs=data_augmentation_kwargs,
        )
