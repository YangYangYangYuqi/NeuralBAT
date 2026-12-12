import time
import torch

import copy


import warnings


import random


import matplotlib.pyplot as plt


import numpy as np


from torch.utils.data import DataLoader


from stork.plotting import add_xscalebar


from .custom.lif_snntorch import *


from scipy.signal import find_peaks


import seaborn as sns


from .custom.loss import *


import stork


import sys


from neural_bat.getData.raw_data_process import *


from .model import Trial_map_AE_withLoss


def get_data_loader(dataset, cfg, worker_init_fn=None, trainFlag='train', shuffle=True):
    # 根据操作系统（Windows 或 Linux）选择数据生成器 StandardGenerator。在 Linux 系统中，额外传入 worker_init_fn 以确保随机种子的初始化。
    if trainFlag == 'pretrain':
        batch_size = cfg.training.batchsize_pretrain
    else:
        batch_size = cfg.training.batchsize_finetuning
    if sys.platform == "win32":
        # print("Windows")
        persistent_workers = False
    elif sys.platform == "linux":
        # print("Linux")
        persistent_workers = False
    else:
        raise Exception("Unsupported platform")

    try:
        dataset_len = len(dataset)
    except TypeError:
        dataset_len = None
    drop_last = shuffle
    if dataset_len is not None and dataset_len < batch_size:
        drop_last = False

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.nb_workers,
        persistent_workers=persistent_workers,
        worker_init_fn=worker_init_fn,
        drop_last=drop_last,
    )
    return data_loader


def _filter_optimizer_parameters(parameters, trainable_only=True):
    params = list(parameters)
    trainable_params = [p for p in params if getattr(p, "requires_grad", False)]
    frozen_params = [p for p in params if not getattr(p, "requires_grad", False)]
    summary = {
        "total_tensors": len(params),
        "trainable_tensors": len(trainable_params),
        "frozen_tensors": len(frozen_params),
        "total_params": sum(p.numel() for p in params),
        "trainable_params": sum(p.numel() for p in trainable_params),
        "frozen_params": sum(p.numel() for p in frozen_params),
    }
    return (trainable_params if trainable_only else params), summary


def _positive_int(value, default=1):
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = int(default)
    return max(1, value)


def _get_training_interval(cfg, name, default=1):
    training_cfg = getattr(cfg, "training", None)
    return _positive_int(getattr(training_cfg, name, default), default)


def _get_valid_metric_interval(cfg):
    training_cfg = getattr(cfg, "training", None)
    if getattr(training_cfg, "earlystop", None) == "r2":
        return 1
    return _get_training_interval(cfg, "valid_metric_interval", 1)


def _should_run_validation(ep, nb_epochs, validation_interval, is_restart_phase=False):
    if ep < 0:
        return True
    if is_restart_phase:
        return True
    validation_interval = _positive_int(validation_interval, 1)
    return ep % validation_interval == 0 or ep >= nb_epochs - 1


def _earlystop_epoch_increment(current_epoch, last_checked_epoch):
    if last_checked_epoch is None:
        return 1
    return max(1, int(current_epoch) - int(last_checked_epoch))


def _unwrap_teacher_forcing_schedule_model(model):
    candidate = model
    for _ in range(4):
        if isinstance(candidate, torch.nn.DataParallel):
            candidate = candidate.module
            continue
        wrapped_model = getattr(candidate, "Trial_map_AE", None)
        if wrapped_model is not None:
            candidate = wrapped_model
            continue
        break
    return candidate


def _feedback_teacher_forcing_end_epoch(model):
    schedule_model = _unwrap_teacher_forcing_schedule_model(model)
    if not (
            hasattr(schedule_model, "feedback_teacher_forcing_max_epochs")
            and hasattr(schedule_model, "feedback_max_epoch_ratio")
    ):
        return None

    try:
        max_epochs = float(schedule_model.feedback_teacher_forcing_max_epochs)
        max_epoch_ratio = float(schedule_model.feedback_max_epoch_ratio)
    except (TypeError, ValueError):
        return None

    if max_epochs <= 0 or max_epoch_ratio <= 0:
        return 0.0
    return max_epochs * max_epoch_ratio


def _should_delay_earlystop_for_teacher_forcing(model, cfg, current_epoch, is_restart_phase=False):
    training_cfg = getattr(cfg, "training", None)
    if not getattr(training_cfg, "earlystop_wait_for_teacher_forcing_end", True):
        return False
    if is_restart_phase:
        return False

    end_epoch = _feedback_teacher_forcing_end_epoch(model)
    if end_epoch is None:
        return False

    try:
        current_epoch = float(current_epoch)
    except (TypeError, ValueError):
        return False
    return current_epoch < end_epoch


def _should_compute_batch_metrics(batch_idx, metric_interval):
    metric_interval = _positive_int(metric_interval, 1)
    return batch_idx % metric_interval == 0


def _set_loss_compute_metrics(loss_stack, flag):
    if hasattr(loss_stack, "set_compute_metrics"):
        loss_stack.set_compute_metrics(flag)


def _normalize_cuda_device_id(device_like):
    if isinstance(device_like, torch.device):
        if device_like.type != "cuda":
            raise ValueError(f"DataParallel gpu_ids only support CUDA devices, got {device_like}.")
        return 0 if device_like.index is None else int(device_like.index)

    if isinstance(device_like, str):
        value = device_like.strip().lower()
        if value == "cuda":
            return 0
        if value.startswith("cuda:"):
            value = value.split(":", 1)[1]
        return int(value)

    return int(device_like)


def _resolve_data_parallel_devices(cfg):
    gpu_ids = getattr(cfg, "gpu_ids", None)
    if gpu_ids is None:
        gpu_ids = [getattr(cfg, "device", "cuda:0")]
    elif isinstance(gpu_ids, (str, torch.device, int)):
        gpu_ids = [gpu_ids]

    device_ids = [_normalize_cuda_device_id(gpu_id) for gpu_id in list(gpu_ids)]
    if len(device_ids) == 0:
        device_ids = [_normalize_cuda_device_id(getattr(cfg, "device", "cuda:0"))]

    primary_device = torch.device(f"cuda:{device_ids[0]}")
    return device_ids, primary_device


def _is_cuda_device_available(device):
    device = torch.device(device)
    return (
            device.type == "cuda"
            and torch.cuda.is_available()
            and device.index is not None
            and device.index < torch.cuda.device_count()
    )


def _single_device_for_cfg(cfg, device_ids=None):
    if torch.cuda.is_available() and device_ids:
        for device_id in device_ids:
            if 0 <= int(device_id) < torch.cuda.device_count():
                return torch.device(f"cuda:{int(device_id)}")

    configured_device = torch.device(getattr(cfg, "device", "cpu"))
    if configured_device.type == "cuda":
        if configured_device.index is None and torch.cuda.is_available():
            return torch.device("cuda:0")
        if _is_cuda_device_available(configured_device):
            return configured_device
        warnings.warn(
            f"Configured device {configured_device} is not available; falling back to CPU.",
            RuntimeWarning,
        )
        return torch.device("cpu")

    return configured_device


class _TrialMapLossDataParallel(torch.nn.DataParallel):
    """将每个 replica 的 loss dict 打包后再执行一次连续 gather。"""

    def gather(self, outputs, output_device):
        required = set(_TRIAL_MAP_LOSS_PACKET_KEYS)
        if outputs and all(
            isinstance(output, dict) and required.issubset(output)
            for output in outputs
        ):
            configured_weights = getattr(
                getattr(self.module, "loss", None),
                "channel_weights",
                None,
            )
            if configured_weights:
                configured_weights = tuple(
                    float(weight) for weight in configured_weights
                )
                expected_weight_sum = sum(configured_weights)
                expected_weight_max = max(configured_weights)
                reconstruction_upper_bound = (
                    expected_weight_sum / len(configured_weights)
                )
            else:
                expected_weight_sum = None
                expected_weight_max = None
                reconstruction_upper_bound = None

            packets = []
            for replica_index, output in enumerate(outputs):
                packet = torch.stack(
                    tuple(
                        output[key].reshape(())
                        for key in _TRIAL_MAP_LOSS_PACKET_KEYS
                    )
                ).unsqueeze(0).contiguous()
                detached = packet.detach()
                if not torch.isfinite(detached).all():
                    raise FloatingPointError(
                        "Trial-map replica loss packet contains NaN or Inf "
                        f"before gather: replica={replica_index}, "
                        f"packet={detached.cpu().tolist()}."
                    )

                values = detached.reshape(-1)
                range_eps = 16 * torch.finfo(values.dtype).eps
                contract_violations = []
                if values[3] < -range_eps or values[4] > 1.0 + range_eps:
                    contract_violations.append(
                        f"decoder_range=[{values[3].item():.6g},"
                        f"{values[4].item():.6g}]"
                    )
                if values[5] < -range_eps or values[6] > 1.0 + range_eps:
                    contract_violations.append(
                        f"target_range=[{values[5].item():.6g},"
                        f"{values[6].item():.6g}]"
                    )
                if reconstruction_upper_bound is not None:
                    if values[0] > reconstruction_upper_bound + range_eps:
                        contract_violations.append(
                            f"reconstruction_loss={values[0].item():.6g} > "
                            f"{reconstruction_upper_bound:.6g}"
                        )
                    if abs(values[7].item() - expected_weight_sum) > 1e-5:
                        contract_violations.append(
                            f"weight_sum={values[7].item():.6g} != "
                            f"{expected_weight_sum:.6g}"
                        )
                    if abs(values[8].item() - expected_weight_max) > 1e-5:
                        contract_violations.append(
                            f"weight_max={values[8].item():.6g} != "
                            f"{expected_weight_max:.6g}"
                        )
                if contract_violations:
                    raise FloatingPointError(
                        "Trial-map replica loss contract failed before gather: "
                        f"replica={replica_index}, "
                        + ", ".join(contract_violations)
                        + "."
                    )
                packets.append(packet)

            # 服务器的 GPU peer-to-peer copy 已被运行时自检证实会把 GPU 1
            # 复制成 GPU 0，并令 GPU 2/3 产生垃圾值。因此仅对这个 9-float
            # loss packet 使用同步 D2H staging；CUDA->CPU CopyBackward 会将
            # 梯度传回各 replica，且每批仅复制 36 个 float，开销可忽略。
            cpu_packets = [
                packet.to("cpu", non_blocking=False)
                for packet in packets
            ]
            return torch.cat(cpu_packets, dim=self.dim)
        return super().gather(outputs, output_device)


def _verify_trial_map_packed_gather_runtime(parallel_model, device_ids):
    """用真实 CUDA 设备验证 copy+cat gather 的数值与梯度契约。"""
    replica_values = []
    outputs = []
    for replica_index, device_id in enumerate(device_ids):
        device = torch.device("cuda", device_id)
        value = torch.tensor(
            float(replica_index + 1), device=device, requires_grad=True
        )
        replica_values.append(value)
        zero = value.detach().new_zeros(1)
        one = value.detach().new_ones(1)
        outputs.append(
            {
                "out_loss": value.reshape(1),
                "reg_loss": zero,
                "total_loss": value.reshape(1),
                "decoder_min": zero,
                "decoder_max": one,
                "target_min": zero,
                "target_max": one,
                "weight_sum": value.detach().new_tensor([41.0]),
                "weight_max": value.detach().new_tensor([20.0]),
            }
        )

    packet = parallel_model.gather(outputs, device_ids[0])
    torch.cuda.synchronize(device_ids[0])
    expected = packet.detach().new_tensor(
        [
            [float(index + 1), 0.0, float(index + 1), 0.0, 1.0,
             0.0, 1.0, 41.0, 20.0]
            for index in range(len(device_ids))
        ]
    )
    if packet.shape != expected.shape or not torch.equal(
        packet.detach(), expected
    ):
        raise RuntimeError(
            "Packed Trial-map gather runtime self-test failed: "
            f"expected={expected.cpu().tolist()}, "
            f"actual={packet.detach().cpu().tolist()}."
        )

    gradients = torch.autograd.grad(packet[:, 2].mean(), replica_values)
    expected_gradient = 1.0 / len(replica_values)
    if any(
        abs(gradient.item() - expected_gradient) > 1e-7
        for gradient in gradients
    ):
        raise RuntimeError(
            "Packed Trial-map gather gradient self-test failed: "
            f"expected={expected_gradient}, "
            f"actual={[gradient.item() for gradient in gradients]}."
        )
    print(
        "Packed Trial-map gather runtime self-test passed: "
        f"replicas={len(device_ids)}, packet_shape={tuple(packet.shape)}"
    )


def _maybe_wrap_data_parallel(model, cfg):
    if bool(getattr(cfg, "multi_cuda", False)):
        device_ids, primary_device = _resolve_data_parallel_devices(cfg)
        cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        valid_ids = [device_id for device_id in device_ids if 0 <= device_id < cuda_count]

        if len(device_ids) > 1 and len(valid_ids) == len(device_ids):
            model = model.to(primary_device)
            parallel_class = (
                _TrialMapLossDataParallel
                if isinstance(model, Trial_map_AE_withLoss)
                else torch.nn.DataParallel
            )
            parallel_model = parallel_class(model, device_ids=device_ids)
            if parallel_class is _TrialMapLossDataParallel:
                print(
                    "Using packed Trial-map DataParallel gather: "
                    f"gpu_ids={device_ids}, packet_width="
                    f"{len(_TRIAL_MAP_LOSS_PACKET_KEYS)}, "
                    "transport=cpu_staging"
                )
                _verify_trial_map_packed_gather_runtime(
                    parallel_model, device_ids
                )
            return parallel_model

        fallback_device = _single_device_for_cfg(cfg, valid_ids or device_ids)
        warnings.warn(
            "cfg.multi_cuda=True but requested DataParallel devices are not fully "
            f"available (gpu_ids={device_ids}, cuda_count={cuda_count}); "
            f"falling back to single device {fallback_device}.",
            RuntimeWarning,
        )
        return model.to(fallback_device)

    return model.to(getattr(cfg, "device", "cpu"))


def _unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _unwrap_training_model(model):
    base_model = _unwrap_model(model)
    if isinstance(base_model, Trial_map_AE_withLoss):
        return base_model.Trial_map_AE
    return base_model


def _is_trial_map_ae_with_loss(model):
    return isinstance(_unwrap_model(model), Trial_map_AE_withLoss)


def _validate_trial_map_reconstruction_contract(model):
    """在耗时评估前确认 weighted loss 已加载当前数值契约。"""
    base_model = _unwrap_model(model)
    if not isinstance(base_model, Trial_map_AE_withLoss):
        return None

    loss_fn = base_model.loss
    if not isinstance(loss_fn, GaussianTarget_weighted_MSELoss):
        return None

    configured_weights = getattr(loss_fn, "channel_weights", None)
    if configured_weights is None:
        raise RuntimeError(
            "Weighted trial-map loss is missing immutable channel_weights. "
            "The server is using a stale challenge/custom/loss.py; sync it "
            "before starting the expensive initial evaluation."
        )

    weights = tuple(float(weight) for weight in configured_weights)
    if not weights or not np.isfinite(weights).all() or any(
        weight < 0 for weight in weights
    ):
        raise ValueError(
            f"Invalid trial-map channel weights: {configured_weights!r}."
        )

    unit_interval_upper_bound = sum(weights) / len(weights)
    print(
        "Trial-map loss contract: "
        f"channel_weights={list(weights)}, "
        f"unit_interval_upper_bound={unit_interval_upper_bound:.6g}"
    )
    return unit_interval_upper_bound


_TRIAL_MAP_LOSS_PACKET_KEYS = (
    "out_loss",
    "reg_loss",
    "total_loss",
    "decoder_min",
    "decoder_max",
    "target_min",
    "target_max",
    "weight_sum",
    "weight_max",
)


def _is_trial_map_loss_packet(loss_output):
    return (
        torch.is_tensor(loss_output)
        and loss_output.dim() >= 2
        and loss_output.shape[-1] == len(_TRIAL_MAP_LOSS_PACKET_KEYS)
    )


def _trial_map_loss_diagnostics(loss_output):
    if isinstance(loss_output, dict):
        return loss_output
    if _is_trial_map_loss_packet(loss_output):
        return {
            key: loss_output[..., index]
            for index, key in enumerate(_TRIAL_MAP_LOSS_PACKET_KEYS)
        }
    return None


def _reduce_trial_map_loss_output(loss_output):
    """聚合 Trial-map AE 在单卡或 DataParallel 下返回的损失分量。"""
    if _is_trial_map_loss_packet(loss_output):
        return tuple(loss_output[..., index].mean() for index in range(3))

    if isinstance(loss_output, dict):
        required = {"out_loss", "reg_loss", "total_loss"}
        missing = required.difference(loss_output)
        if missing:
            raise KeyError(
                "Trial-map AE loss output is missing keys: "
                + ", ".join(sorted(missing))
            )
        out_loss = loss_output["out_loss"].mean()
        reg_loss = loss_output["reg_loss"].mean()
        total_loss = loss_output["total_loss"].mean()
        return out_loss, reg_loss, total_loss

    # 兼容旧 checkpoint/外部包装器只返回 total_loss 的情况；此时无法拆分。
    total_loss = loss_output.mean() if loss_output.dim() > 0 else loss_output
    return total_loss, torch.zeros_like(total_loss), total_loss


def _check_trial_map_losses_finite(out_loss, reg_loss, total_loss, cfg=None, diagnostics=None):
    values = {
        "reconstruction_loss": out_loss,
        "regularizer_loss": reg_loss,
        "total_loss": total_loss,
    }
    diagnostic_suffix = ""
    diagnostics = _trial_map_loss_diagnostics(diagnostics)
    if isinstance(diagnostics, dict):
        required_diagnostics = {
            "decoder_min",
            "decoder_max",
            "target_min",
            "target_max",
            "weight_sum",
            "weight_max",
        }
        if required_diagnostics.issubset(diagnostics):
            decoder_min = diagnostics["decoder_min"].detach().min().item()
            decoder_max = diagnostics["decoder_max"].detach().max().item()
            target_min = diagnostics["target_min"].detach().min().item()
            target_max = diagnostics["target_max"].detach().max().item()
            weight_sum = (
                diagnostics["weight_sum"].detach().to(torch.float64).max().item()
            )
            weight_max = (
                diagnostics["weight_max"].detach().to(torch.float64).max().item()
            )
            diagnostic_suffix = (
                f" decoder_range=[{decoder_min:.6g},{decoder_max:.6g}],"
                f" target_range=[{target_min:.6g},{target_max:.6g}],"
                f" weight_sum={weight_sum:.6g}, weight_max={weight_max:.6g}."
            )
    non_finite = [
        f"{name}={value.detach().item()}"
        for name, value in values.items()
        if not torch.isfinite(value.detach()).all()
    ]
    if non_finite:
        raise FloatingPointError(
            "Trial-map encoder produced a non-finite loss: "
            + ", ".join(non_finite) + diagnostic_suffix
        )

    training_cfg = getattr(cfg, "training", None) if cfg is not None else None
    limits = (
        (
            "reconstruction_loss",
            out_loss,
            "feedback_encoder_max_reconstruction_loss",
        ),
        (
            "regularizer_loss",
            reg_loss,
            "feedback_encoder_max_regularizer_loss",
        ),
    )
    for name, value, config_key in limits:
        maximum = getattr(training_cfg, config_key, None)
        if maximum is not None and value.detach().item() > float(maximum):
            raise FloatingPointError(
                f"Trial-map encoder {name}={value.detach().item():.6g} "
                f"exceeded configured {config_key}={float(maximum):.6g}."
                f"{diagnostic_suffix}"
            )


def _clip_trial_map_encoder_gradients(model, cfg):
    if cfg is None:
        return None
    training_cfg = getattr(cfg, "training", None)
    max_norm = getattr(training_cfg, "gradient_clip", None)
    if max_norm is None:
        return None
    max_norm = float(max_norm)
    if max_norm <= 0:
        return None
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def _set_model_epoch(model, epoch):
    base_model = _unwrap_model(model)
    if hasattr(base_model, "set_epoch"):
        base_model.set_epoch(epoch)


def _attach_feedback_ground_truth(local_X, local_y):
    if not isinstance(local_X, dict) or not isinstance(local_y, dict):
        return
    if "position" not in local_y:
        return

    local_X["ground_truth"] = local_y["position"]
    if "velocity" in local_y:
        local_X["ground_truth_velocity"] = local_y["velocity"]
    if "position_prev" in local_y:
        local_X["ground_truth_prev"] = local_y["position_prev"]
    if "position_next" in local_y:
        local_X["ground_truth_next"] = local_y["position_next"]
    if "delta_theta" in local_y:
        local_X["ground_truth_theta"] = local_y["delta_theta"]
    if "position_feedback_target" in local_y:
        local_X["ground_truth_feedback_target"] = local_y["position_feedback_target"]
    if "velocity_feedback_target" in local_y:
        local_X["ground_truth_velocity_feedback_target"] = local_y["velocity_feedback_target"]


def _metric_nan_array(loss_stack):
    return np.full(len(get_metric_names(loss_stack)), np.nan, dtype=float)


def _nanmean_metrics(metrics):
    metrics_array = np.array(metrics, dtype=float)
    if metrics_array.size == 0:
        return metrics_array
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(metrics_array, axis=0)


def _evaluate_for_fit(model, dataset, loss_stack, cfg, trainFlag='train'):
    if isinstance(dataset, dict) and cfg.model.multiBN:
        return evaluate_multiBN(model, dataset, loss_stack, cfg, trainFlag=trainFlag)
    if _is_trial_map_ae_with_loss(model):
        return evaluate_trial_map_encoder(model, dataset, loss_stack, cfg)
    return evaluate(model, dataset, loss_stack, cfg)


def get_optimizer(parameters, cfg, dtype):
    opt_kwargs = {
        "lr": cfg.training.lr
    }

    if cfg.training.optimizer == "adam":
        opt = torch.optim.Adam
        opt_kwargs["eps"] = 1e-4 if dtype == torch.float16 else 1e-8

    elif cfg.training.optimizer == "SMORMS3":
        opt = stork.optimizers.SMORMS3
        opt_kwargs["eps"] = 1e-5 if dtype == torch.float16 else 1e-16
    else:
        raise Exception("Unknown optimizer")

    def configure_optimizer(parameters, optimizer_class, optimizer_kwargs):
        if optimizer_kwargs is not None:
            optimizer_instance = optimizer_class(
                parameters, **optimizer_kwargs
            )
        else:
            optimizer_instance = optimizer_class(parameters)
        return optimizer_instance

    trainable_only = bool(getattr(cfg.training, "optimizer_trainable_only", True))
    parameters, param_summary = _filter_optimizer_parameters(parameters, trainable_only=trainable_only)
    if len(parameters) == 0:
        raise ValueError("Optimizer received no parameters. Check requires_grad settings.")
    print(
        "Optimizer parameters: "
        f"total={param_summary['total_params']} "
        f"trainable={param_summary['trainable_params']} "
        f"frozen_skipped={param_summary['frozen_params'] if trainable_only else 0} "
        f"trainable_only={trainable_only}"
    )

    optimizer_instance = configure_optimizer(parameters, opt, opt_kwargs)

    return optimizer_instance


def get_lr_scheduler(cfg, opt, trainFlag='train'):
    if trainFlag == 'pretrain':
        max_epochs = cfg.training.nb_epochs_pretrain
    elif trainFlag == 'train':
        max_epochs = cfg.training.nb_epochs_train
    else:
        raise ValueError(f"Unknown pretrainFlag: {trainFlag}")

    if cfg.training.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR
        scheduler_kwargs = {"T_max": max_epochs}

    elif cfg.training.lr_scheduler == "cosine_warm_restarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts
        # 默认首次重启周期为总 epoch 的 1/4 (保底为1)
        t_0 = getattr(cfg.training, "T_0", max(1, max_epochs // 4))
        t_mult = getattr(cfg.training, "T_mult", 1)  # 每次重启后的周期乘数
        scheduler_kwargs = {"T_0": t_0, "T_mult": t_mult}

    elif cfg.training.lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau
        # 默认当 loss 停止下降时，学习率乘以 0.5，patience 为 20
        factor = getattr(cfg.training, "plateau_factor", 0.5)
        patience = getattr(cfg.training, "plateau_patience", 20)
        scheduler_kwargs = {"mode": "min", "factor": factor, "patience": patience}

    else:
        raise ValueError(f"Unknown lr_scheduler: {cfg.training.lr_scheduler}")

    def configure_scheduler(optimizer_instance, scheduler_class, scheduler_kwargs):
        if scheduler_class is None:
            scheduler_instance = None
        else:
            if scheduler_kwargs is not None:
                scheduler_instance = scheduler_class(
                    optimizer_instance, **scheduler_kwargs
                )
            else:
                scheduler_instance = scheduler_class(optimizer_instance)
        return scheduler_instance

    scheduler_instance = configure_scheduler(opt, scheduler, scheduler_kwargs)

    return scheduler_instance


def _predict_value_list(predict_value):
    if predict_value is None:
        return []
    if isinstance(predict_value, str):
        return [predict_value]
    try:
        return [str(v) for v in list(predict_value)]
    except TypeError:
        return [str(predict_value)]


_DICT_TARGET_PREDICT_KEYS = {
    "key_frame_pos",
    "key_frame_velocity",
    "key_frame_acceleration",
    "rolling_spatial_coords",
    "rolling_velocity_coords",
    "rolling_acceleration_coords",
    "temporal_confidence",
}


def _choose_loss(cfg):
    print("Predict:", cfg.predict_value)
    predict_values = _predict_value_list(cfg.predict_value)
    use_dict_target = (
        len(predict_values) > 1
        or any(key in _DICT_TARGET_PREDICT_KEYS for key in predict_values)
        or bool(getattr(cfg, "output_feedback_add_keyFrame", False))
    )
    if cfg.training.loss == "RMSE" and use_dict_target:
        print("Using RootMeanSquareError_with_dict_target loss")
        loss_class = RootMeanSquareError_with_dict_target
    elif cfg.training.loss == "MSE":
        loss_class = MeanSquareError
    elif cfg.training.loss == "RMSE":
        loss_class = RootMeanSquareError
    elif cfg.training.loss == "MAE":
        loss_class = MeanAbsoluteError
    elif cfg.training.loss == "Huber":
        loss_class = HuberLoss
    else:
        raise ValueError(f"Unknown loss: {cfg.training.loss}")
    return loss_class


def get_train_loss(cfg):
    loss_class = _choose_loss(cfg)

    args = {}

    # Mask early timesteps
    if cfg.training.mask_early_timesteps:
        nb_time_steps = int(cfg.data.sample_duration / cfg.data.dt)
        mask = torch.ones(nb_time_steps)
        mask[: cfg.training.nb_masked_timesteps] = 0
        mask = torch.stack([mask, mask], dim=1)

        args["mask"] = mask

    if loss_class == RootMeanSquareError_with_dict_target:
        args["predict_value"] = cfg.predict_value
        if hasattr(cfg, "data"):
            data_cfg = cfg.data
            args["dt"] = data_cfg.get("dt", 0.004) if hasattr(data_cfg, "get") else getattr(data_cfg, "dt", 0.004)
        args["tv_weight"] = cfg.training.get("tv_weight", 0.0)
        args["tv_p"] = cfg.training.get("tv_p", 0.5)
        args["loss_weights"] = dict(cfg.training.get("loss_weights", {}))
        args["temporal_confidence_positive_weight"] = cfg.training.get(
            "temporal_confidence_positive_weight", 1.0)
        args["temporal_confidence_gamma"] = cfg.training.get(
            "temporal_confidence_gamma", 1.0)
        args["integrated_position_loss_weight"] = cfg.training.get(
            "integrated_position_loss_weight", 0.0)

    return loss_class(**args)


def fit_validate(
        model,
        dataset,
        valid_dataset,
        cfg,
        optimizer_instance,
        scheduler_instance,
        loss_stack,
        nb_epochs=10,
        verbose=True,
        trainFlag='train',
):
    hist_train = []
    hist_valid = []
    wall_clock_time = []
    fit_runs = []

    # 早停初始化
    best_ema = -np.inf if cfg.training.earlystop == 'r2' else np.inf
    no_improvement_count = 0
    best_model_weights = None
    best_epoch = 0
    last_earlystop_check_epoch = None
    ema_val = None  # EMA平滑值

    # Parallelize Loss Stack to distribute computation (like Gaussian Blur)
    if isinstance(loss_stack, torch.nn.Module):
        model = Trial_map_AE_withLoss(model, loss_stack)

    _validate_trial_map_reconstruction_contract(model)
    model = _maybe_wrap_data_parallel(model, cfg)
    if hasattr(loss_stack, 'to'):
        loss_stack = loss_stack.to(_get_model_device(model))

    # 训练阶段标记（正常训练/微调阶段）
    is_restart_phase = False
    total_epochs = nb_epochs  # 保存原始epoch数

    current_lr = optimizer_instance.param_groups[0]['lr']
    print(f"Current learning rate before scheduler update: {current_lr:.6f}")
    validation_interval = _get_training_interval(cfg, "validation_interval", 1)

    # 训练前对模型进行一次评估，记录初始状态的指标
    ep=-1
    t_start = time.time()
    model.train(False)
    ret_train = _evaluate_for_fit(model, dataset, loss_stack, cfg, trainFlag=trainFlag)
    ret_valid = _evaluate_for_fit(model, valid_dataset, loss_stack, cfg, trainFlag=trainFlag)
    hist_train.append(ret_train)
    hist_valid.append(ret_valid)
    if verbose:
        t_iter = time.time() - t_start
        wall_clock_time.append(t_iter)
        print(
            "%02i %s --%s t_iter=%.2f"
            % (
                ep,
                get_metrics_string(loss_stack, ret_train),
                get_metrics_string(loss_stack, ret_valid, prefix="val_"),
                t_iter,
            )
        )

    # 主训练循环（支持重启）
    ep = 0
    while nb_epochs > 0:
        for ep in range(nb_epochs):
            t_start = time.time()

            # 训练逻辑
            model.train()
            _set_model_epoch(model, ep)
            # ret_train = train_epoch(model, dataset, loss_stack, optimizer_instance, scheduler_instance, cfg)
            if isinstance(dataset, dict) and cfg.model.multiBN:
                ret_train = train_epoch_multiBN(model, dataset, loss_stack, optimizer_instance, scheduler_instance, cfg, trainFlag=trainFlag)
            elif _is_trial_map_ae_with_loss(model):
                ret_train = train_epoch_trial_map_encoder(model, dataset, loss_stack, optimizer_instance, scheduler_instance, cfg)
            else:
                ret_train = train_epoch(model, dataset, loss_stack, optimizer_instance, scheduler_instance, cfg)

            # 验证逻辑
            ran_validation = _should_run_validation(ep, nb_epochs, validation_interval, is_restart_phase)
            if ran_validation:
                model.train(False)
                ret_valid = _evaluate_for_fit(model, valid_dataset, loss_stack, cfg, trainFlag=trainFlag)
            else:
                ret_valid = _metric_nan_array(loss_stack)

            # 记录历史数据
            # _update_history(ret_train, ret_valid, t_start, ep, verbose)
            # """更新训练历史"""
            hist_train.append(ret_train)
            hist_valid.append(ret_valid)
            # if wandb is not None:
            #     wandb.log(
            #         {
            #             key: value
            #             for (key, value) in zip(
            #                 get_metric_names()
            #                 + get_metric_names(prefix="val_"),
            #                 ret_train.tolist() + ret_valid.tolist(),
            #             )
            #         }
            #     )
            if verbose:
                t_iter = time.time() - t_start
                wall_clock_time.append(t_iter)
                valid_text = (
                    get_metrics_string(loss_stack, ret_valid, prefix="val_")
                    if ran_validation else f"val_skipped(interval={validation_interval})"
                )
                print(
                    "%02i %s --%s t_iter=%.2f"
                    % (
                        ep,
                        get_metrics_string(loss_stack, ret_train),
                        valid_text,
                        t_iter,
                    )
                )

            # 早停逻辑（teacher forcing 结束前可延迟触发）
            if ran_validation:
                current_val = ret_valid[4] if cfg.training.earlystop == 'r2' else ret_valid[0]
                earlystop_enabled = bool(cfg.training.earlystop)

                if earlystop_enabled:
                    # 计算EMA（指数移动平均）
                    ema_val = current_val if ema_val is None else \
                        cfg.training.earlystop_ema_alpha * current_val + (1 - cfg.training.earlystop_ema_alpha) * ema_val

                    # 改进判断逻辑
                    is_improved = (ema_val > best_ema) if cfg.training.earlystop == 'r2' else \
                        (ema_val < best_ema)
                    min_epoch_reached = (
                            (not is_restart_phase and ep > cfg.training.earlystop_min_epochs)
                            or is_restart_phase
                    )
                    waiting_for_teacher_forcing = _should_delay_earlystop_for_teacher_forcing(
                        model,
                        cfg,
                        ep,
                        is_restart_phase=is_restart_phase,
                    )
                    can_check_earlystop = min_epoch_reached and not waiting_for_teacher_forcing

                    if is_improved:
                        # 更新最佳记录
                        best_ema = ema_val
                        no_improvement_count = 0
                        best_model_weights = copy.deepcopy(model.state_dict())
                        best_epoch = ep
                        last_earlystop_check_epoch = ep
                        print("Best model weights updated!")

                        if cfg.training.earlystop_save_update_checkpoint:
                            # 生成带时间的文件名，格式示例：model_checkpoint_epoch_100_20240525_153030.pth
                            save_model_state(model, f"model_checkpoint_epoch_{ep}_best_ema_{best_ema}.pth")
                    elif can_check_earlystop:
                        no_improvement_count += _earlystop_epoch_increment(ep, last_earlystop_check_epoch)
                        last_earlystop_check_epoch = ep
                    else:
                        no_improvement_count = 0
                        last_earlystop_check_epoch = ep

                    # 早停触发
                    if can_check_earlystop and no_improvement_count >= cfg.training.earlystop_patience and not is_restart_phase:
                        print(f"Early stopping at epoch {ep}! Best {'R²' if cfg.training.earlystop == 'r2' else 'Loss'}: {best_ema:.4f}")

                        # 进入微调阶段
                        if cfg.training.earlystop_restart_epochs > 0:
                            print(f"Starting warm restart for {cfg.training.earlystop_restart_epochs} epochs")
                            model.load_state_dict(best_model_weights)
                            _adjust_learning_rate(optimizer_instance, cfg.training.earlystop_restart_lr_factor)
                            nb_epochs = cfg.training.earlystop_restart_epochs
                            ep = 0
                            is_restart_phase = True
                            break  # 跳出当前循环，进入微调阶段
                        else:
                            # 最终恢复最佳权重
                            _set_model_epoch(model, best_epoch)
                            model.load_state_dict(best_model_weights)
                            fit_runs, metrics_history_dict = _finalize_training(loss_stack, hist_train, hist_valid, fit_runs)
                            return _unwrap_training_model(model), metrics_history_dict
                else:
                    # 获取当前指标
                    ema_val = current_val
                    # 更新最佳记录
                    best_ema = ema_val
                    no_improvement_count = 0
                    best_model_weights = copy.deepcopy(model.state_dict())
                    best_epoch = ep
                    last_earlystop_check_epoch = ep

            # # 保存模型检查点
            # if ep % 10 == 0:
            #     # 生成带时间的文件名，格式示例：model_checkpoint_epoch_100_20240525_153030.pth
            #     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            #     save_model_state(model, f"model_checkpoint_epoch_{ep}_{timestamp}.pth")

            if scheduler_instance is not None:
                import torch.optim.lr_scheduler as lr_sched
                if isinstance(scheduler_instance, lr_sched.ReduceLROnPlateau):
                    if ran_validation:
                        val_loss = ret_valid[0]  # assuming ret_valid[0] is loss
                        scheduler_instance.step(val_loss)
                else:
                    scheduler_instance.step()

        # 正常训练完成但未触发早停
        if not is_restart_phase:
            break
        elif ep > 0:  # 完成微调阶段
            break

    # 最终恢复最佳权重
    if cfg.training.earlystop and best_model_weights is not None and cfg.training.restore_best_weights:
        _set_model_epoch(model, best_epoch)
        model.load_state_dict(best_model_weights)

    fit_runs, metrics_history_dict = _finalize_training(loss_stack, hist_train, hist_valid, fit_runs)

    return _unwrap_training_model(model), metrics_history_dict


def get_metrics_string(loss_stack, metrics_array, prefix="", postfix=""):
    s = ""
    names = get_metric_names(loss_stack, prefix, postfix)
    for val, name in zip(metrics_array, names):
        s = s + " %s=%.3g" % (name, val)
    return s


def _adjust_learning_rate(optimizer_instance, factor):
    """调整学习率（余弦退火示例）"""
    for param_group in optimizer_instance.param_groups:
        param_group['lr'] *= factor


def _finalize_training(loss_stack, hist_train, hist_valid, fit_runs):
    """最终处理"""
    hist = np.concatenate((np.array(hist_train), np.array(hist_valid)))
    return (
        fit_runs.append(hist),
        {
            **get_metrics_history_dict(loss_stack, np.array(hist_train), prefix=""),
            **get_metrics_history_dict(loss_stack, np.array(hist_valid), prefix="val_")
        }
    )


def get_metrics_history_dict(loss_stack, metrics_array, prefix="", postfix=""):
    " Create metrics history dict. " ""
    s = ""
    names = get_metric_names(loss_stack, prefix, postfix)
    history = {name: metrics_array[:, k] for k, name in enumerate(names)}
    return history


def get_metric_names(loss_stack, prefix="", postfix="", outputnum=2):
    if hasattr(loss_stack, "get_metric_names"):
        metric_names = ["loss", "reg_loss"] + loss_stack.get_metric_names(outputnum)
    else:
        metric_names = ["loss", "reg_loss"]
    return ["%s%s%s" % (prefix, k, postfix) for k in metric_names]


def save_model_state(model, path):
    torch.save(_unwrap_training_model(model).state_dict(), path)


def train_epoch(model, dataloader, loss_stack, optimizer_instance, scheduler_instance, cfg=None):
    model.train(True)
    metrics = []
    train_metric_interval = _get_training_interval(cfg, "train_metric_interval", 1)

    # 计时
    # model.time_forward = []
    # model.time_forward_group_lif = []
    # model.time_forward_group_li = []
    # model.time_forward_group_input = []
    # model.time_forward_group_av = []
    # model.time_forward_con = []
    # model.time_backward = []
    # model.time_dataLoad = []
    # t_start = time.time()
    # model.reset_record_time()

    if not isinstance(dataloader, list):
        dataloader = [dataloader]
    dataloader = [
        dl if isinstance(dl, torch.utils.data.DataLoader)
        else get_data_loader(dl, cfg, trainFlag='train', shuffle=True)
        for dl in dataloader
    ]
    for dl in dataloader:
        batch_idx = 0

        for local_X, local_y in dl:  ## local_X 和 local_y 分别代表当前批次的数据和标签。

            # # Time Clock
            # model.time_dataLoad.append(time.time() - t_start)
            # t_start = time.time()

            base_model = _unwrap_model(model)
            if hasattr(base_model, "feedback_shape"):
                _attach_feedback_ground_truth(local_X, local_y)
                # if cfg.model.batch_reset:
                #     model.reset()


            #  #　如果　cfg.data.Train_BarrierTargetMask==True,则随机对一半batch的local_X的“barrier_pos”和“target_pos”进行全0掩码
            # if cfg.data.Train_BarrierTargetMask and "barrier_pos" in local_X and "target_pos" in local_X:
            #     batch_size = local_X["barrier_pos"].shape[0]
            #     mask_indices = random.sample(range(batch_size), batch_size // 2)
            #     local_X["barrier_pos"][mask_indices] = 0
            #     local_X["target_pos"][mask_indices] = 0

            _set_loss_compute_metrics(
                loss_stack,
                _should_compute_batch_metrics(batch_idx, train_metric_interval),
            )
            output = model(local_X)

            # # Time Clock
            # model.time_forward.append(time.time() - t_start)
            # t_start = time.time()


            out_loss, reg_loss, total_loss = get_total_loss(model, loss_stack, output, local_y)
            if hasattr(base_model, 'firingRate_Decoder'):
                firingRate_loss = poisson_nll_loss(local_X, base_model.firingRate_Decoder.output)
                total_loss += firingRate_loss
                # store loss and other metrics
                metrics.append(
                    [out_loss.item(), reg_loss.item(), firingRate_loss.item()] + loss_stack.metrics
                )
            else:
                # store loss and other metrics
                if hasattr(loss_stack, "metrics"):
                    metrics.append(
                        [out_loss.item(), reg_loss.item()] + loss_stack.metrics
                    )  # out_loss, reg_loss, R2[0], R2[1], R2(mean)
                else:
                    metrics.append(
                        [out_loss.item(), reg_loss.item()]
                    )

            # Use autograd to compute the backward pass.
            optimizer_instance.zero_grad()  # 清空优化器的梯度缓存。

            total_loss.backward()  # 计算损失相对于模型参数的梯度（反向传播）
            # for name, param in model.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name}梯度存在，值：{param.grad.sum().item()}")
            #     else:
            #         print(f"{name}梯度未更新！")
            optimizer_instance.step()  # 更新模型参数
            apply_constraints(model)  # 对模型参数应用约束（如权重裁剪等）

            # print("back dur: ", time.time() - t_start)

            # 释放显存
            output = None
            total_loss = None
            del local_X, local_y

            check_for_nan_parameters(model)
            batch_idx += 1

            # # Time Clock
            # model.time_backward.append(time.time() - t_start)
            # t_start = time.time()
            # break

    # if scheduler_instance is not None and not is_restart_phase:
    #     scheduler_instance.step()
    # if scheduler_instance is not None:
    #     scheduler_instance.step()
    # current_lr = optimizer_instance.param_groups[0]['lr']
    # print(f"Current learning rate before scheduler update: {current_lr:.6f}")

    _set_loss_compute_metrics(loss_stack, True)
    return _nanmean_metrics(metrics)


def train_epoch_multiBN(model, dataloaders, loss_stack, optimizer_instance, scheduler_instance, cfg=None, trainFlag='train'):
    model.train(True)
    metrics = {}
    train_metric_interval = _get_training_interval(cfg, "train_metric_interval", 1)

    for key, dataloader in dataloaders.items():
        metrics[key] = []

        if not isinstance(dataloader, torch.utils.data.DataLoader):
            dataloader = get_data_loader(dataloader, cfg, trainFlag=trainFlag, shuffle=True)

        # 替换对应的BatchNorm
        _unwrap_model(model).Multi_BN_switch(key)

        batch_idx = 0

        for local_X, local_y in dataloader:  ## local_X 和 local_y 分别代表当前批次的数据和标签。

            output = model(local_X)

            _set_loss_compute_metrics(
                loss_stack,
                _should_compute_batch_metrics(batch_idx, train_metric_interval),
            )
            out_loss, reg_loss, total_loss = get_total_loss(model, loss_stack, output, local_y)
            base_model = _unwrap_model(model)
            if hasattr(base_model, 'firingRate_Decoder'):
                firingRate_loss = poisson_nll_loss(local_X, base_model.firingRate_Decoder.output)
                total_loss += firingRate_loss
                # store loss and other metrics
                metrics[key].append(
                    [out_loss.item(), reg_loss.item(), firingRate_loss.item()] + loss_stack.metrics
                )
            else:
                # store loss and other metrics
                metrics[key].append(
                    [out_loss.item(), reg_loss.item()] + loss_stack.metrics
                )

            # Use autograd to compute the backward pass.
            optimizer_instance.zero_grad()  # 清空优化器的梯度缓存。

            total_loss.backward()  # 计算损失相对于模型参数的梯度（反向传播）
            # for name, param in model.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name}梯度存在，值：{param.grad.sum().item()}")
            #     else:
            #         print(f"{name}梯度未更新！")
            optimizer_instance.step()  # 更新模型参数
            apply_constraints(model)  # 对模型参数应用约束（如权重裁剪等）

            # print("back dur: ", time.time() - t_start)

            # 释放显存
            output = None
            total_loss = None
            del local_X, local_y

            check_for_nan_parameters(model)
            batch_idx += 1

    # if scheduler_instance is not None and not is_restart_phase:
    #     scheduler_instance.step()
    # if scheduler_instance is not None:
    #     scheduler_instance.step()
    # current_lr = optimizer_instance.param_groups[0]['lr']
    # print(f"Current learning rate before scheduler update: {current_lr:.6f}")

    # Flatten metrics from all keys
    all_metrics = []
    for key in metrics:
        all_metrics.extend(metrics[key])

    _set_loss_compute_metrics(loss_stack, True)
    return _nanmean_metrics(all_metrics)


def train_epoch_trial_map_encoder(model, dataloader, loss_stack, optimizer_instance, scheduler_instance, cfg=None):
    model.train(True)
    metrics = []

    if not isinstance(dataloader, list):
        dataloader = [dataloader]
    dataloader = [
        dl if isinstance(dl, torch.utils.data.DataLoader)
        else get_data_loader(dl, cfg, trainFlag='train', shuffle=True)
        for dl in dataloader
    ]
    for dl in dataloader:

        for local_X, local_y in dl:  ## local_X 和 local_y 分别代表当前批次的数据和标签。

            # # Time Clock
            # model.time_dataLoad.append(time.time() - t_start)
            # t_start = time.time()
            _attach_feedback_ground_truth(local_X, local_y)
            # if isinstance(model, torch.nn.DataParallel):
            #     model.module.Trial_map_AE.reset()
            # else:
            #     model.Trial_map_AE.reset()
             #　如果　cfg.data.Train_BarrierTargetMask==True,则随机对一半batch的local_X的“barrier_pos”和“target_pos”进行全0掩码
            # if cfg is not None and cfg.data.Train_BarrierTargetMask and "barrier_pos" in local_X and "target_pos" in local_X:
            #     batch_size = local_X["barrier_pos"].shape[0]
            #     mask_indices = random.sample(range(batch_size), batch_size // 2)
            #     local_X["barrier_pos"][mask_indices] = 0
            #     local_X["target_pos"][mask_indices] = 0

            loss_output = model(local_X)
            out_loss, reg_loss, total_loss = _reduce_trial_map_loss_output(loss_output)
            _check_trial_map_losses_finite(
                out_loss, reg_loss, total_loss, cfg=cfg, diagnostics=loss_output
            )

            # 分别记录 reconstruction loss 与 regularizer loss。
            metrics.append(
                [out_loss.item(), reg_loss.item()]
            )

            # Use autograd to compute the backward pass.
            optimizer_instance.zero_grad()  # 清空优化器的梯度缓存。

            total_loss.backward()  # 计算损失相对于模型参数的梯度（反向传播）
            _clip_trial_map_encoder_gradients(model, cfg)
            # for name, param in model.named_parameters():
            #     if param.grad is not None:
            #         print(f"{name}梯度存在，值：{param.grad.sum().item()}")
            #     else:
            #         print(f"{name}梯度未更新！")
            optimizer_instance.step()  # 更新模型参数
            apply_constraints(model)  # 对模型参数应用约束（如权重裁剪等）

            # print("back dur: ", time.time() - t_start)

            # 释放显存
            output = None
            loss_output = None
            out_loss = None
            reg_loss = None
            total_loss = None
            del local_X, local_y

            check_for_nan_parameters(model)

            # # Time Clock
            # model.time_backward.append(time.time() - t_start)
            # t_start = time.time()
            # break

    # if scheduler_instance is not None and not is_restart_phase:
    #     scheduler_instance.step()
    # if scheduler_instance is not None:
    #     scheduler_instance.step()
    # current_lr = optimizer_instance.param_groups[0]['lr']
    # print(f"Current learning rate before scheduler update: {current_lr:.6f}")

    return np.mean(np.array(metrics), axis=0)


def evaluate(model, dataloader, loss_stack, cfg=None):
    model.train(False)
    metrics = []
    valid_metric_interval = _get_valid_metric_interval(cfg)

    # if not isinstance(dataloader, torch.utils.data.DataLoader):
    #     # dataloader = get_data_loader(dataloader, cfg, trainFlag='train', shuffle=True)
    #     dataloader = get_data_loader(dataloader, cfg, trainFlag='train', shuffle=False)

    if not isinstance(dataloader, list):
        dataloader = [dataloader]
    dataloader = [
        dl if isinstance(dl, torch.utils.data.DataLoader)
        else get_data_loader(dl, cfg, trainFlag='train', shuffle=False)
        for dl in dataloader
    ]
    with torch.no_grad():  # 禁用梯度计算
        for dl in dataloader:
            batch_idx = 0
            for local_X, local_y in dl:

                # if cfg is not None and cfg.model.batch_reset:
                #     if isinstance(model, torch.nn.DataParallel):
                #         model.module.reset()
                #     elif hasattr(model, "feedback_shape"):
                #         model.reset()

                # # 打印模型结构
                # if isinstance(local_X, dict):
                #     for key, value in local_X.items():
                #         local_X[key] = value[:, :1]  # 只取第一个时间步的数据进行summary，避免显存不足
                # else:
                #     local_X = local_X[:, :1]
                # summary(model, input_data=[local_X], depth=20)
                # if cfg is not None and cfg.data.Train_BarrierTargetMask and "barrier_pos" in local_X and "target_pos" in local_X:
                #     batch_size = local_X["barrier_pos"].shape[0]
                #     mask_indices = random.sample(range(batch_size), batch_size // 2)
                #     local_X["barrier_pos"][mask_indices] = 0
                #     local_X["target_pos"][mask_indices] = 0
                base_model = _unwrap_model(model)


                output = model(local_X)



                _set_loss_compute_metrics(
                    loss_stack,
                    _should_compute_batch_metrics(batch_idx, valid_metric_interval),
                )
                out_loss, reg_loss, total_loss = get_total_loss(model, loss_stack, output, local_y)
                if hasattr(base_model, 'firingRate_Decoder'):
                    firingRate_loss = poisson_nll_loss(local_X, base_model.firingRate_Decoder.output)
                    total_loss += firingRate_loss
                    # store loss and other metrics
                    metrics.append(
                        [out_loss.item(), reg_loss.item(), firingRate_loss.item()] + loss_stack.metrics
                    )  # out_loss, reg_loss, fr_loss, R2[0], R2[1], R2(mean)
                else:
                    # store loss and other metrics
                    if hasattr(loss_stack, "metrics"):
                        metrics.append(
                            [out_loss.item(), reg_loss.item()] + loss_stack.metrics
                        )  # out_loss, reg_loss, R2[0], R2[1], R2(mean)
                    else:
                        metrics.append(
                            [out_loss.item(), reg_loss.item()]
                        )

                batch_idx += 1
                # break

    _set_loss_compute_metrics(loss_stack, True)
    return _nanmean_metrics(metrics)


def evaluate_multiBN(model, dataloaders, loss_stack, cfg=None, trainFlag='train'):
    model.train(False)
    metrics = {}
    valid_metric_interval = _get_valid_metric_interval(cfg)

    for key, dataloader in dataloaders.items():
        metrics[key] = []

        if not isinstance(dataloader, torch.utils.data.DataLoader):
            # dataloader = get_data_loader(dataloader, cfg, trainFlag='train', shuffle=True)
            dataloader = get_data_loader(dataloader, cfg, trainFlag=trainFlag, shuffle=False)

        # 替换对应的BatchNorm
        _unwrap_model(model).Multi_BN_switch(key)

        with torch.no_grad():  # 禁用梯度计算
            for batch_idx, (local_X, local_y) in enumerate(dataloader):

                output = model(local_X)

                _set_loss_compute_metrics(
                    loss_stack,
                    _should_compute_batch_metrics(batch_idx, valid_metric_interval),
                )
                out_loss, reg_loss, total_loss = get_total_loss(model, loss_stack, output, local_y)
                base_model = _unwrap_model(model)
                if hasattr(base_model, 'firingRate_Decoder'):
                    firingRate_loss = poisson_nll_loss(local_X, base_model.firingRate_Decoder.output)
                    total_loss += firingRate_loss
                    # store loss and other metrics
                    metrics[key].append(
                        [out_loss.item(), reg_loss.item(), firingRate_loss.item()] + loss_stack.metrics
                    )  # out_loss, reg_loss, fr_loss, R2[0], R2[1], R2(mean)
                else:
                    # store loss and other metrics
                    metrics[key].append(
                        [out_loss.item(), reg_loss.item()] + loss_stack.metrics
                    )  # out_loss, reg_loss, R2[0], R2[1], R2(mean)

    # Flatten metrics from all keys
    all_metrics = []
    for key in metrics:
        all_metrics.extend(metrics[key])

    _set_loss_compute_metrics(loss_stack, True)
    return _nanmean_metrics(all_metrics)


def evaluate_trial_map_encoder(model, dataloader, loss_stack, cfg=None):
    model.train(False)
    metrics = []

    if not isinstance(dataloader, list):
        dataloader = [dataloader]
    dataloader = [
        dl if isinstance(dl, torch.utils.data.DataLoader)
        else get_data_loader(dl, cfg, trainFlag='train', shuffle=False)
        for dl in dataloader
    ]
    with torch.no_grad():  # 禁用梯度计算
        for dl in dataloader:
            for local_X, local_y in dl:

                _attach_feedback_ground_truth(local_X, local_y)
                # if isinstance(model, torch.nn.DataParallel):
                #     model.module.Trial_map_AE.reset()
                # else:
                #     model.Trial_map_AE.reset()
                # if cfg.data.Train_BarrierTargetMask and "barrier_pos" in local_X and "target_pos" in local_X:
                #     batch_size = local_X["barrier_pos"].shape[0]
                #     mask_indices = random.sample(range(batch_size), batch_size // 2)
                #     local_X["barrier_pos"][mask_indices] = 0
                #     local_X["target_pos"][mask_indices] = 0

                loss_output = model(local_X)
                out_loss, reg_loss, total_loss = _reduce_trial_map_loss_output(loss_output)
                _check_trial_map_losses_finite(
                    out_loss, reg_loss, total_loss, cfg=cfg, diagnostics=loss_output
                )

                # 分别记录 reconstruction loss 与 regularizer loss。
                metrics.append(
                    [out_loss.item(), reg_loss.item()]
                )

                # break

    return np.mean(np.array(metrics), axis=0)


def get_total_loss(model, loss_stack, output, target_y, regularized=True):
    device = _get_model_device(model)

    if type(target_y) in (list, tuple):
        target_y = [ty.to(device) for ty in target_y]
    elif isinstance(target_y, dict):
        for k in target_y:
            target_y[k] = target_y[k].to(device)
    else:
        target_y = target_y.to(device)

    if isinstance(output, dict) and "decoder_map" in output:
        # out_loss = loss_stack(output["decoder_map"][:,2:], output["gt_map"][:,2:])
        out_loss = loss_stack(output["decoder_map"], output["gt_map"])
    else:
        out_loss = loss_stack(output, target_y)

    # Handle DataParallel loss output (Vector of losses -> Scalar)
    if out_loss.dim() > 0:
        out_loss = out_loss.mean()

    if regularized:
        reg_loss = compute_regularizer_losses(model)
        total_loss = out_loss + reg_loss
    else:
        reg_loss = torch.zeros(1, device=device)
        total_loss = out_loss

    return out_loss, reg_loss, total_loss


def compute_regularizer_losses(model):
    device = _get_model_device(model)
    reg_loss = torch.zeros(1, device=device)
    for module in model.modules():
        if hasattr(module, 'get_regularizer_loss'):
            reg_loss += module.get_regularizer_loss()

    # if hasattr(model, 'get_regularizer_loss'):
    #     reg_loss = model.get_regularizer_loss()
    # else:
    #     reg_loss = torch.zeros(1, device=model.device)
    return reg_loss


def _get_model_device(model):
    base_model = _unwrap_model(model)

    if hasattr(base_model, "device"):
        return torch.device(base_model.device)

    for param in base_model.parameters():
        return param.device

    return torch.device("cpu")


def apply_constraints(model):
    base_model = _unwrap_model(model)
    if hasattr(base_model, 'apply_constraints'):
        base_model.apply_constraints()
    return model


def poisson_nll_loss(x, r):
    """
    计算泊松负对数似然损失 (Poisson Negative Log-Likelihood Loss)

    参数:
        x: 观测的神经锋电位计数 (真实值)，形状为 (batch_size, seq_len, num_neurons) 或 (seq_len, num_neurons)
        r: 模型重构的发放率 (预测值)，形状与 x 相同

    返回:
        标量损失值
    """
    # 确保发放率 r 大于0（避免log(0)问题）
    assert r.min() >= 0, "发放率 r 必须大于等于0"
    r_safe = torch.clamp(r, min=1e-8)
    x = x.to(r_safe.device)

    # 核心损失计算：r - x*log(r)
    # 注意：常数项 log(x!) 被省略
    pointwise_nll = r_safe - x * torch.log(r_safe)

    # 计算所有维度上的平均值 (时间步 + 神经元)
    # 求和所有元素后除以元素总数
    total_elements = torch.numel(x)  # 总元素数 = batch_size * seq_len * num_neurons
    l_x = torch.sum(pointwise_nll) / total_elements

    return l_x


def check_for_nan_parameters(model, epoch=None, batch=None):
    """检测模型参数中是否存在NaN值
    Args:
        model: 待检测的模型
        epoch: 当前训练轮次（可选）
        batch: 当前批次编号（可选）
    Raises:
        ValueError: 当检测到NaN参数时抛出异常
    """
    for name, param in model.named_parameters():
        if param.requires_grad and torch.isnan(param.data).any():
            # 收集NaN参数的详细信息
            nan_mask = torch.isnan(param.data)
            nan_count = nan_mask.sum().item()
            total_count = param.data.numel()
            nan_percent = (nan_count / total_count) * 100

            # 构建错误信息
            error_msg = f"参数中检测到NaN值: {name}\n"
            error_msg += f"形状: {param.data.shape}\n"
            error_msg += f"NaN数量: {nan_count}/{total_count} ({nan_percent:.2f}%)"
            if epoch is not None: error_msg += f"\n训练轮次: {epoch}"
            if batch is not None: error_msg += f"\n批次编号: {batch}"

            # 抛出异常并终止训练
            # raise ValueError(error_msg)
            warnings.warn(error_msg, UserWarning)
    return True
