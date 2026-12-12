import torch


import torch.nn.functional as F


from neural_bat.custom.predictive_coding import PhaseConfidenceGating, SpatialPopulationCoding, DualStreamQueryGenerator


import numbers


try:
    import stork
    _HAS_STORK = True
except ImportError:
    stork = None
    _HAS_STORK = False


from snntorch import surrogate


from .custom.lif_snntorch import *


from .custom.lif_snntorch import ActivityUpperBoundL2, ActivityLowerBoundL2


from .custom.RepConv1d import *


from .initializers import FluctuationDrivenCenteredNormalInitializer, ZeroInitializer, DistInitializer


from .getData.firing_rates import compute_input_firing_rates


import math


import random


from neural_bat.getData.raw_data_process import (MultiTaskDataWapper,
                                                find_mismatch_batches)


import matplotlib.pyplot as plt


import os


from pathlib import Path


import logging


logger = logging.getLogger(__name__)


def _feedback_cfg_get(model_cfg, key, default=None):
    if model_cfg is None:
        return default
    if isinstance(model_cfg, dict):
        return model_cfg.get(key, default)
    return getattr(model_cfg, key, default)


def _normalize_feedback_source_ablation(mode):
    mode = str(mode or "static_dynamic").strip().lower().replace("-", "_")
    aliases = {
        "full": "static_dynamic",
        "all": "static_dynamic",
        "staticdynamic": "static_dynamic",
        "static_dynamic": "static_dynamic",
        "static_only": "static_only",
        "static": "static_only",
        "dynamic_only": "dynamic_only",
        "dynamic": "dynamic_only",
    }
    if mode not in aliases:
        raise ValueError(
            "model.feedback_source_ablation only supports "
            "'static_dynamic', 'static_only', or 'dynamic_only'; "
            f"got {mode!r}."
        )
    return aliases[mode]


def _normalize_v5_dynamic_position_history_len(value, seq_len):
    """Validate the optional V5 position-history window length."""
    if value is False or value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(
            "model.feedback_AE_RendererV5_dynamic_position_history_len must "
            "be False or a non-negative integer."
        )

    value = int(value)
    if value < 0 or value >= seq_len:
        raise ValueError(
            "model.feedback_AE_RendererV5_dynamic_position_history_len must "
            f"satisfy 0 <= value < feedback_AE_Renderer_seq_len ({seq_len}); "
            f"got {value}."
        )
    return value


def describe_feedback_ae_training_mode(model_cfg):
    seq_len = int(_feedback_cfg_get(model_cfg, "feedback_AE_Renderer_seq_len", 36))
    velocity_aux = bool(_feedback_cfg_get(model_cfg, "feedback_AE_velocity_aux", False))
    aux_weight = float(_feedback_cfg_get(model_cfg, "feedback_AE_velocity_aux_weight", 0.0))
    aux_hidden = int(_feedback_cfg_get(model_cfg, "feedback_AE_velocity_aux_hidden", 64))
    source_mode = _normalize_feedback_source_ablation(
        _feedback_cfg_get(model_cfg, "feedback_source_ablation", "static_dynamic")
    )

    if bool(_feedback_cfg_get(model_cfg, "feedback_AE_RendererV5", False)):
        renderer = "Trial_map_AE_V5"
        if velocity_aux:
            input_desc = (
                f"static_detail=[barrier,target] (2x{seq_len}); "
                f"dynamic_detail=[position_history,velocity_history] (4x{seq_len})"
            )
            compat = (
                "checkpoint compatibility: requires V5 velocity-history checkpoint; "
                f"old V5 position-only checkpoint has dynamic_state_encoder input {2 * seq_len}, "
                f"current input is {4 * seq_len}."
            )
        else:
            input_desc = (
                f"static_detail=[barrier,target] (2x{seq_len}); "
                f"dynamic_detail=[position_history] (2x{seq_len})"
            )
            compat = "checkpoint compatibility: use ordinary V5 position-history checkpoints."
    elif bool(_feedback_cfg_get(model_cfg, "feedback_AE_RendererV4", False)):
        renderer = "Trial_map_AE_V4"
        if velocity_aux:
            input_desc = (
                f"trial_detail=[barrier,target,position_history,velocity_history] (6x{seq_len})"
            )
            compat = (
                "checkpoint compatibility: requires V4 velocity-history checkpoint; "
                f"old V4 position-only checkpoint input is {4 * seq_len}, current input is {6 * seq_len}."
            )
        else:
            input_desc = f"trial_detail=[barrier,target,position_history] (4x{seq_len})"
            compat = "checkpoint compatibility: use ordinary V4 position-history checkpoints."
    elif bool(_feedback_cfg_get(model_cfg, "feedback_AE_Renderer", False)):
        renderer = "Trial_map_AE_V2"
        input_desc = "renderer sequence input follows V2 contract"
        compat = "checkpoint compatibility: velocity history aux is not implemented for V2."
    elif bool(_feedback_cfg_get(model_cfg, "feedback_AE_Renderer_spk_input", False)):
        renderer = "Trial_map_AE_V3"
        input_desc = "renderer spiking sequence input follows V3 contract"
        compat = "checkpoint compatibility: velocity history aux is not implemented for V3."
    elif bool(_feedback_cfg_get(model_cfg, "feedback_AE", False)):
        renderer = "Trial_map_AE_V1"
        input_desc = "2D trial map input"
        compat = "checkpoint compatibility: velocity history aux is not implemented for V1."
    else:
        renderer = "No Trial_map_AE renderer enabled"
        input_desc = "no AE renderer input"
        compat = "checkpoint compatibility: not applicable."

    if velocity_aux and renderer in ("Trial_map_AE_V4", "Trial_map_AE_V5"):
        aux_desc = (
            f"velocity history reconstruction: ON; weight={aux_weight:g}; "
            f"hidden={aux_hidden}; output=[B,T,2,{seq_len}]"
        )
    elif velocity_aux:
        aux_desc = "velocity history reconstruction: requested but not supported by this renderer"
    else:
        aux_desc = "velocity history reconstruction: OFF"

    return "\n".join((
        "Feedback AE mode summary:",
        f"  renderer: {renderer}",
        f"  source_ablation: {source_mode}",
        f"  input: {input_desc}",
        f"  aux: {aux_desc}",
        f"  {compat}",
    ))


def resolve_trial_reset_indices(x, time_step):
    """解析当前时间步需要重置的 batch 索引，返回 (env_change_indices, trial_boundary_indices)。

    - env_change_indices：barrier/target 坐标发生变化的样本，驱动「环境编码更新类」操作
      （trial_map / trial_detail / static_context 重生成、has_reached_mask 复位）。等于旧逻辑。
    - trial_boundary_indices：发生「真 trial 切换」的样本，驱动「神经重置类」操作
      （neuro_reset_between_trial、readout reset、pred 归零、keyframe_plan 重置、cursor 断连）。

    当 x 含显式 'trial_id' 时，用 trial_id[:, t] != trial_id[:, t-1] 判定 trial 边界，从而把
    「trial 内 target 变化」（如 POYO RTT）与「真 trial 切换」解耦；否则回退为 env_change_indices，
    行为与原实现完全一致（MAZE / C05 等零回归）。
    """
    m1 = find_mismatch_batches(x["barrier_pos"][:, time_step], x["barrier_pos"][:, time_step - 1])
    m2 = find_mismatch_batches(x["target_pos"][:, time_step], x["target_pos"][:, time_step - 1])
    env_change_indices = torch.unique(torch.cat((m1, m2), dim=0))
    if "trial_id" in x:
        trial_boundary_indices = find_mismatch_batches(
            x["trial_id"][:, time_step], x["trial_id"][:, time_step - 1]
        )
    else:
        trial_boundary_indices = env_change_indices
    return env_change_indices, trial_boundary_indices


def precompute_trial_reset_indices(x):
    """为一个 batch 一次性预计算各时间步的环境变化与 trial 边界索引。"""
    barrier_pos = x["barrier_pos"]
    target_pos = x["target_pos"]
    if barrier_pos.dim() < 2 or target_pos.dim() < 2:
        raise ValueError("barrier_pos and target_pos must include batch/time dimensions.")
    if barrier_pos.shape[:2] != target_pos.shape[:2]:
        raise ValueError(
            "barrier_pos and target_pos must share batch/time dimensions, got "
            f"{barrier_pos.shape[:2]} and {target_pos.shape[:2]}."
        )

    batch_size, time_steps = barrier_pos.shape[:2]
    if time_steps < 1:
        raise ValueError("At least one time step is required.")

    def _change_mask(value):
        changed = value[:, 1:] != value[:, :-1]
        if changed.dim() > 2:
            changed = changed.flatten(start_dim=2).any(dim=2)
        initial = torch.zeros(
            (batch_size, 1), dtype=torch.bool, device=value.device
        )
        return torch.cat((initial, changed), dim=1)

    env_change_mask = _change_mask(barrier_pos) | _change_mask(target_pos)
    if "trial_id" in x:
        trial_id = x["trial_id"]
        if trial_id.shape[:2] != (batch_size, time_steps):
            raise ValueError(
                "trial_id must share the barrier_pos batch/time dimensions, got "
                f"{trial_id.shape[:2]} and {(batch_size, time_steps)}."
            )
        trial_boundary_mask = _change_mask(trial_id)
    else:
        trial_boundary_mask = env_change_mask

    # [2, T, B] 保证一次性 torch.where 的输出按事件类型、时间和 batch
    # 升序排列，与旧逐时间步实现返回的索引顺序一致。
    event_masks = torch.stack(
        (env_change_mask, trial_boundary_mask), dim=0
    ).permute(0, 2, 1)
    event_kind, event_time, event_batch = torch.where(event_masks)
    event_bucket = event_kind * time_steps + event_time
    split_sizes = torch.bincount(
        event_bucket, minlength=2 * time_steps
    ).detach().cpu().tolist()
    grouped_batch_indices = event_batch.split(split_sizes)
    return (
        tuple(grouped_batch_indices[:time_steps]),
        tuple(grouped_batch_indices[time_steps:]),
    )


def get_initializers(cfg, nu=None, dtype=torch.float32):
    if nu is None or cfg.initializer.compute_nu is False:
        logger.info("using un-caculated nu")
        nu = cfg.initializer.nu

    if isinstance(nu, list):
        logger.info(f"Initializing with nu = {nu[0]} and {nu[1]}")
        hidden_init = []
        if len(nu) == 2:
            if nu[1] == 0:
                hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                    sigma_u=cfg.initializer.sigma_u,
                    nu=nu[0],
                    timestep=cfg.data.dt,
                    alpha=cfg.initializer.alpha,
                    dtype=dtype
                ))
                hidden_init.append(ZeroInitializer())
                hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                    sigma_u=cfg.initializer.sigma_u,
                    nu=nu[0],
                    timestep=cfg.data.dt,
                    alpha=cfg.initializer.alpha,
                    dtype=dtype
                ))

            else:
                for i in range(len(nu)):
                    hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                        sigma_u=cfg.initializer.sigma_u,
                        nu=nu[i],
                        timestep=cfg.data.dt,
                        alpha=cfg.initializer.alpha,
                        dtype=dtype
                    ))
                hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                    sigma_u=cfg.initializer.sigma_u,
                    nu=sum(nu) / len(nu),
                    timestep=cfg.data.dt,
                    alpha=cfg.initializer.alpha,
                    dtype=dtype
                ))
        elif len(nu) == 3:
            if nu[1] == 0 or nu[1] is None:
                hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                    sigma_u=cfg.initializer.sigma_u,
                    nu=nu[0],
                    timestep=cfg.data.dt,
                    alpha=cfg.initializer.alpha,
                    dtype=dtype
                ))
                hidden_init.append(ZeroInitializer())
                hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                    sigma_u=cfg.initializer.sigma_u,
                    nu=nu[0],
                    timestep=cfg.data.dt,
                    alpha=cfg.initializer.alpha,
                    dtype=dtype
                ))
            else:
                for i in range(len(nu) - 1):
                    hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                        sigma_u=cfg.initializer.sigma_u,
                        nu=nu[i],
                        timestep=cfg.data.dt,
                        alpha=cfg.initializer.alpha,
                        dtype=dtype
                    ))
                hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                    sigma_u=cfg.initializer.sigma_u,
                    nu=sum(nu[:-1]) / (len(nu) - 1),
                    timestep=cfg.data.dt,
                    alpha=cfg.initializer.alpha,
                    dtype=dtype
                ))
            hidden_init.append(FluctuationDrivenCenteredNormalInitializer(
                sigma_u=cfg.initializer.sigma_u,
                nu=nu[2],
                timestep=cfg.data.dt,
                alpha=cfg.initializer.alpha,
                dtype=dtype
            ))
    else:
        logger.info(f"Initializing with nu = {nu}")

        # Initializers
        hidden_init = FluctuationDrivenCenteredNormalInitializer(
            sigma_u=cfg.initializer.sigma_u,
            nu=nu,
            timestep=cfg.data.dt,
            alpha=cfg.initializer.alpha,
            dtype=dtype
        )

    readout_init = DistInitializer(
        dist=torch.distributions.Normal(0, 1),
        scaling="1/sqrt(k)",
        dtype=dtype
    )

    return hidden_init, readout_init


def get_regularizers(cfg):
    regs = []
    lower_strength = float(cfg.training.LB_L2_strength)
    upper_strength = float(cfg.training.UB_L2_strength)
    if lower_strength != 0.0:
        regs.append(
            ActivityLowerBoundL2(
                lower_strength,
                threshold=cfg.training.LB_L2_thresh,
                dims=False,
            )
        )
    if upper_strength != 0.0:
        regs.append(
            ActivityUpperBoundL2(
                upper_strength,
                threshold=cfg.training.UB_L2_thresh,
                dims=1,
            )
        )
    return regs


def get_actfn(cfg):
    if not _HAS_STORK:
        raise ImportError("stork is required for get_actfn() but is not installed")
    act_fn = stork.activations.CustomSpike
    if cfg.model.stochastic:
        act_fn.escape_noise_type = "sigmoid"
    else:
        act_fn.escape_noise_type = "step"
    act_fn.escape_noise_params = {"beta": cfg.training.SG_beta}
    act_fn.surrogate_type = "SuperSpike"
    act_fn.surrogate_params = {"beta": cfg.training.SG_beta}

    return act_fn.apply


def get_matrix_elem_num(matrix):
    if isinstance(matrix, tuple) or isinstance(matrix, list):
        num = 1
        for dim in matrix:
            num *= dim
        return num
    elif isinstance(matrix, int):
        return matrix
    else:
        raise ValueError("matrix must be a tuple, list or int")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _resolve_feedback_teacher_forcing_max_epochs(cfg, stateFlag="fine-tune"):
    training_cfg = cfg.training
    if str(stateFlag).lower() == "pretrain":
        if hasattr(training_cfg, "nb_epochs_pretrain"):
            return training_cfg.nb_epochs_pretrain
        if hasattr(training_cfg, "nb_epochs_train"):
            return training_cfg.nb_epochs_train
    else:
        if hasattr(training_cfg, "nb_epochs_train"):
            return training_cfg.nb_epochs_train
        if hasattr(training_cfg, "nb_epochs_pretrain"):
            return training_cfg.nb_epochs_pretrain
    raise AttributeError(
        "cfg.training must define nb_epochs_pretrain or nb_epochs_train."
    )


def _feedback_teacher_forcing_position(
        x,
        time_step,
        use_previous_step=False,
):
    ground_truth_step = max(time_step - 1, 0) if use_previous_step else time_step
    return x["ground_truth"][:, ground_truth_step, :]


def get_RAT_SNN_feedback(
    cfg,
    nb_inputs,
    data=None,
    stateFlag="fine-tune",
    *,
    encoder_checkpoint,
    task_data=None,
):
    # Get the model configuration
    model_cfg = cfg.model

    # Get the device
    device = cfg.device

    if nb_inputs == 192:
        input_shape = (int(cfg.model.reshape_num), int(nb_inputs / cfg.model.reshape_num))
    elif nb_inputs == 96:
        input_shape = (int(cfg.model.reshape_num / 2), int(2 * nb_inputs / cfg.model.reshape_num))
    else:
        raise ValueError()
    dtype = getattr(torch, cfg.dtype)

    act_fn = get_actfn(cfg)

    # Get nitializers
    # Compute mean firing rates for initializer 计算输入数据的平均发放率
    if data is not None:
        mean1, mean2 = compute_input_firing_rates(data, cfg, nb_inputs)
    else:
        mean1 = None

    hidden_init, readout_init = get_initializers(cfg, mean1, dtype)  # 根据配置和输入脉冲频率获取隐藏层和输出层的初始化器

    # Get regularizers
    neruon_regs = get_regularizers(cfg)

    # Get readouts param
    tau_syn_readouts = []
    tau_mem_readouts = []
    for key, d in model_cfg.readouts.items():
        # check if tau_syn and tau_mem are keys of d
        if "tau_syn" in d.keys():
            tau_syn_readouts.append(d["tau_syn"])
        else:
            tau_syn_readouts.append(model_cfg.tau_syn_readout)

        if "tau_mem" in d.keys():
            tau_mem_readouts.append(d["tau_mem"])
        else:
            tau_mem_readouts.append(model_cfg.tau_mem_readout)

    if cfg.model.multi_BN:
        MultiBN_domains = cfg.pretrain_monkeys
    else:
        MultiBN_domains = None

    # print(">>>>>>>>>>>>>>>>>>>>>aaa>>>>>>>>>>>>>>>>>>>")
    feedback_dataWapper = MultiTaskDataWapper(
        data if task_data is None else task_data,
        mark_targetFlag=cfg.model.feedback_mark_target,
        multi_channel_map=cfg.model.feedback_multi_channel_map,
        remove_barrier_channel=getattr(
            cfg.model, "feedback_remove_barrier_channel", False
        ),
        normalize_ae_input_env=cfg.model.feedback_AE_Renderer_normalize_ae_input_env,
        feedback_velocity_history=getattr(cfg.model, "feedback_AE_velocity_aux", False),
    )

    encoder = get_Trial_map_AE_V5(cfg, nb_inputs, data)
    encoder_state = torch.load(encoder_checkpoint, map_location="cpu", weights_only=True)
    encoder.load_state_dict(adapt_load_state_dict(encoder_state), strict=True)
    encoder.encoder.requires_grad_(False)
    encoder.encoder.use_spike_output_for_e2e()
    feedback_AE = encoder.encoder

    predict_values = _feedback_predict_value_for_cfg(cfg)
    integrate_velocity_feedback = "position" not in predict_values
    if integrate_velocity_feedback and "velocity" not in predict_values:
        raise ValueError(
            "RAT_SNN feedback closed loop requires position or velocity in "
            f"predict_value, got {predict_values}."
        )
    if integrate_velocity_feedback:
        logger.info(
            "RAT_SNN feedback will keep a private position state integrated "
            "from the velocity output; model outputs remain %s.",
            predict_values,
        )

    # Build the snnTorch model
    torch_model = RAT_SNN_feedback(
        input_shape=input_shape,
        tau_mem_hidden=cfg.model.tau_mem,
        tau_syn_hidden=cfg.model.tau_syn,
        tau_mem_readouts=tau_mem_readouts,
        tau_syn_readouts=tau_syn_readouts,
        qkv_shape=(cfg.model.nb_Attention_embed[0], cfg.model.Attention_hidden_size[0]),
        qkv_kernel_size=cfg.model.Attention_kernel_size[0],
        attention_heads=cfg.model.nb_Attention_head[0],
        mlp_shape=cfg.model.MLP_size[0],
        act_fn=act_fn,
        SG_beta=cfg.training.SG_beta,
        dt=float(cfg.data.dt),
        dropout_p=cfg.model.dropout_p,
        device=device,
        neruon_regs=neruon_regs,
        hidden_init=hidden_init,
        readout_init=readout_init,
        Attention_qkv=cfg.model.Attention_qkv,
        batch_size=cfg.training.batchsize_pretrain if stateFlag == "pretrain"
        else cfg.training.batchsize_finetuning,
        MultiBN_domains=MultiBN_domains,
        predict_value=predict_values,
        kvOnly=cfg.model.kvOnly,
        qkv_mix=cfg.model.Attention_qkv_mix,

        trial_warm_up_step = cfg.model.trial_warm_up_step,
        trial_warm_up_gain = cfg.model.trial_warm_up_gain,
        trial_position_reset = cfg.model.trial_position_reset,
        batch_reset = cfg.model.batch_reset,

        feedback_max_epoch_ratio=cfg.model.feedback_max_epoch_ratio,
        feedback_teacher_forcing_ratio_start=cfg.model.feedback_teacher_forcing_ratio_start,
        feedback_teacher_forcing_ratio_end=cfg.model.feedback_teacher_forcing_ratio_end,
        feedback_teacher_forcing_max_epochs=_resolve_feedback_teacher_forcing_max_epochs(cfg, stateFlag),
        feedback_teacher_forcing_previous_step=getattr(
            cfg.model, "feedback_teacher_forcing_previous_step", False
        ),
        feedback_dataWapper=feedback_dataWapper,
        feedback_mlp_feedbackFC=cfg.model.feedback_mlp_feedbackFC,
        feedback_add_keyFrame=cfg.output_feedback_add_keyFrame,
        feedback_AE=feedback_AE,
        feedback_AE_Renderer=True if feedback_AE else False,
        feedback_depth=cfg.model.feedback_depth,
        feedback_kernel=cfg.model.feedback_kernel,
        feedback_stride=cfg.model.feedback_stride,
        feedback_padding=cfg.model.feedback_padding,
        feedback_reach_detect=cfg.model.feedback_reach_detect,
        feedback_multi_channel_map=cfg.model.feedback_multi_channel_map,
        feedback_trial_reset=cfg.model.feedback_trial_reset,
        # feedback_dynamic_map=getattr(cfg.model, "feedback_dynamic_map", False),
        feedback_dynamic_map=cfg.model.dynamic_map,
        feedback_generate_map=cfg.model.feedback_generate_map,
        # feedback_Target_add=cfg.model.feedback_Target_add,
        feedback_Target_add=False,
        feedback_AE_velocity_aux=getattr(cfg.model, "feedback_AE_velocity_aux", False),
        feedback_query_fusion=getattr(cfg.model, "feedback_query_fusion", "env_only"),
        feedback_mlp_from_q_env_only=getattr(
            cfg.model, "feedback_mlp_from_q_env_only", False
        ),
        feedback_autoregressive_only=getattr(
            cfg.model, "feedback_autoregressive_only", False
        ),
        feedback_query_fusion_alpha_init=getattr(cfg.model, "feedback_query_fusion_alpha_init", 0.0),
        feedback_query_fusion_alpha_trainable=getattr(cfg.model, "feedback_query_fusion_alpha_trainable", True),
        integrate_velocity_feedback=integrate_velocity_feedback,
        position_velocity_zscore=bool(getattr(cfg.data, "zscore", False)),
    )

    return torch_model


class RAT_SNN_feedback(nn.Module):
    def __init__(
            self,
            # input layer
            input_shape,
            # neuron
            tau_mem_hidden,
            tau_syn_hidden,
            tau_mem_readouts,
            tau_syn_readouts,
            # hidden layer:　qkv
            qkv_shape,
            qkv_kernel_size,
            # hidden layer: attention
            attention_heads=4,
            # hidden layer: mlp
            mlp_shape=4,
            # other
            act_fn=None,
            SG_beta=20,
            dt=4e-3,
            dropout_p=0.0,
            device="cpu",
            neruon_regs=None,
            stork_like=True,
            hidden_init=None,
            readout_init=None,
            Attention_qkv="conv_linear",
            batch_size=800,
            MultiBN_domains=None,
            predict_value="velocity",
            kvOnly=False,
            qkv_mix=False,
            record_inp_pred=False,
            trial_warm_up_step=0,
            trial_warm_up_gain=0,
            trial_position_reset=False,
            batch_reset=False,


            feedback_shape=(400, 400),
            feedback_max_epoch_ratio=0.75,
            feedback_teacher_forcing_ratio_start=0.8,
            feedback_teacher_forcing_ratio_end=0,
            feedback_teacher_forcing_max_epochs=800,
            feedback_teacher_forcing_previous_step=False,
            feedback_dataWapper=None,
            feedback_mlp_feedbackFC=False,
            feedback_add_keyFrame=False,
            feedback_kernel=[3],
            feedback_stride=[2],
            feedback_padding=0,
            feedback_AE=None,
            feedback_AE_Renderer=None,
            feedback_depth=1,
            feedback_reach_detect=False,
            feedback_multi_channel_map=False,
            feedback_trial_reset=False,
            feedback_dynamic_map=False,
            feedback_generate_map=True,
            # feedback_trial_reset=True,
            feedback_Target_add=False,
            feedback_AE_velocity_aux=False,
            feedback_query_fusion="env_only",
            feedback_mlp_from_q_env_only=False,
            feedback_autoregressive_only=False,
            feedback_query_fusion_alpha_init=0.0,
            feedback_query_fusion_alpha_trainable=True,
            integrate_velocity_feedback=False,
            position_velocity_zscore=False,
    ):
        super().__init__()

        self.device = device

        # input layer
        self.input_shape = input_shape
        self.input_size = get_matrix_elem_num(input_shape)
        self.record_inp_pred = record_inp_pred
        # hidden layer:　qkv
        self.qkv_shape = qkv_shape
        self.qkv_kernel_size = qkv_kernel_size
        self.kvOnly = kvOnly
        # hidden layer: attention
        self.attention_heads = attention_heads
        # hidden layer: mlp
        self.mlp_shape = mlp_shape
        # readout layer
        self.nb_readout_heads = len(tau_mem_readouts)
        self.output_size = 2
        self.predict_value = predict_value
        self.dropout_p = dropout_p

        # other
        self.stork_like = stork_like
        self.time_step = dt
        self.attention_qkv = Attention_qkv
        self.qkv_mix = qkv_mix

        # reset
        self.trial_warm_up_step = trial_warm_up_step
        self.trial_warm_up_gain = trial_warm_up_gain
        self.trial_warmup_data = None
        self.trial_warmup_ing = False
        self.trial_position_reset = trial_position_reset
        self.feedback_trial_reset = feedback_trial_reset
        self.feedback_dynamic_map = feedback_dynamic_map
        self.feedback_generate_map = feedback_generate_map
        assert batch_reset==True, "当前版本仅支持 batch_reset=True"
        self.batch_reset = batch_reset

        # feedback
        self.current_epoch = 0
        self.feedback_max_epoch_ratio = feedback_max_epoch_ratio
        self.feedback_teacher_forcing_ratio_start = feedback_teacher_forcing_ratio_start
        self.feedback_teacher_forcing_ratio_end = feedback_teacher_forcing_ratio_end
        self.feedback_teacher_forcing_max_epochs = feedback_teacher_forcing_max_epochs
        self.teacher_forcing_ratio = float(
            self.feedback_teacher_forcing_ratio_start
        )
        self.feedback_teacher_forcing_previous_step = bool(
            feedback_teacher_forcing_previous_step
        )
        self.feedback_dataWapper = feedback_dataWapper
        self.feedback_mlp_feedbackFC = feedback_mlp_feedbackFC
        self.feedback_add_keyFrame = feedback_add_keyFrame
        self.feedback_depth = feedback_depth
        self.feedback_Target_add = feedback_Target_add
        self.feedback_query_fusion = str(feedback_query_fusion or "env_only")
        self.feedback_mlp_from_q_env_only = bool(feedback_mlp_from_q_env_only)
        self.feedback_autoregressive_only = bool(feedback_autoregressive_only)
        if self.feedback_autoregressive_only:
            if self.feedback_query_fusion != "env_only":
                raise ValueError(
                    "feedback_autoregressive_only=True requires "
                    "feedback_query_fusion='env_only'."
                )
        if len(feedback_kernel) == 1 and self.feedback_depth > 1:
            self.feedback_kernel = list(feedback_kernel) * self.feedback_depth
        else:
            self.feedback_kernel = feedback_kernel
        if len(feedback_stride) == 1 and self.feedback_depth > 1:
            self.feedback_stride = list(feedback_stride) * self.feedback_depth
        else:
            self.feedback_stride = feedback_stride
        self.feedback_padding = feedback_padding
        self.feedback_reach_detect = feedback_reach_detect
        self.feedback_multi_channel_map = feedback_multi_channel_map
        self.feedback_AE_velocity_aux = bool(feedback_AE_velocity_aux)
        self.feedback_integrate_velocity_position = bool(
            integrate_velocity_feedback
        )
        self.feedback_position_velocity_zscore = bool(position_velocity_zscore)
        if (
            self.feedback_integrate_velocity_position
            and "velocity" not in _feedback_predict_value_list(self.predict_value)
        ):
            raise ValueError(
                "Velocity-integrated feedback requires a velocity output, "
                f"got {self.predict_value}."
            )
        if self.feedback_multi_channel_map:
            feedback_channels = getattr(
                self.feedback_dataWapper, "feedback_map_channels", 3
            )
            feedback_channels += int(bool(self.feedback_add_keyFrame))
            self.feedback_shape = (
                feedback_channels, feedback_shape[0], feedback_shape[1]
            )
        else:
            self.feedback_shape = (1, feedback_shape[0], feedback_shape[1])

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

        # Surrogate gradient
        if act_fn is None:
            self.surrogate = surrogate.fast_sigmoid(slope=SG_beta)
        else:
            self.surrogate = act_fn

        # initializer
        if hidden_init is not None:
            self.hidden_init = hidden_init
        else:
            self.hidden_init = None
        if readout_init is not None:
            self.readout_init = readout_init
        else:
            self.readout_init = None

        ## Input Layer##
        if self.dropout_p:
            self.input_dropout = nn.Dropout(dropout_p)
        else:
            self.input_dropout = None

        ## Hidden Layer##
        ''''''
        hidden_neuron_kwargs = {
            "time_step": dt,
            # "shape": hidden_size,
            "tau_mem": tau_mem_hidden,
            "tau_syn": tau_syn_hidden,
            "threshold": 1,
            "spike_grad": self.surrogate,
            "reset_mechanism": "zero",
            "regs": neruon_regs,
            "stork_like": stork_like,
            "init_hidden": True,
            "batch_size": batch_size,
            "dropout_p": dropout_p,
        }

        self.qkv_module = self.get_qkv_module(
            neuron_kwargs=hidden_neuron_kwargs,
            initer=self.hidden_init,
            con_kwargs={
                "input_shape": input_shape,
                "output_shape": qkv_shape,
                "MultiBN_domains": self.MultiBN_domains,
            } if self.attention_qkv == "linear"
            else {
                "input_shape": input_shape,
                "output_shape": qkv_shape,
                "kernel_size": qkv_kernel_size,
                "MultiBN_domains": self.MultiBN_domains,
            },
            feedback_kwargs={
                "feedback_shape": self.feedback_shape,
                "feedback_kernel": self.feedback_kernel,
                "feedback_stride": self.feedback_stride,
                "feedback_padding": self.feedback_padding,
                "feedback_depth": self.feedback_depth,
                "feedback_query_fusion": self.feedback_query_fusion,
                "feedback_query_fusion_alpha_init": feedback_query_fusion_alpha_init,
                "feedback_query_fusion_alpha_trainable": feedback_query_fusion_alpha_trainable,
                "feedback_mlp_from_q_env_only": self.feedback_mlp_from_q_env_only,
                "feedback_qkv_from_ar": self.feedback_autoregressive_only,
            }

        )
        self.feedback_Encoder_V4 = False
        self.feedback_Encoder_V5 = False
        if feedback_AE is not None:
            # feedback_AE.feedback_deploy = True
            # feedback_AE.encoder.cons.requires_grad_(False)
            # feedback_AE.requires_grad_(False)
            if self.qkv_module.feedback_qkv_from_ar:
                self.qkv_module.module_ar_feedback = feedback_AE
            elif self.qkv_module.uses_spike_query:
                self.qkv_module.module_q_feedback = feedback_AE
            else:
                self.qkv_module.module_q = feedback_AE
            self.feedback_AE = True
            self.feedback_AE_train(False)
            if isinstance(feedback_AE, feedback_Encoder_V5):
                self.feedback_Encoder_V5 = True
        else:
            self.feedback_AE = False
            if self.feedback_autoregressive_only:
                raise ValueError(
                    "feedback_autoregressive_only=True requires an attached "
                    "V5 static+position-history feedback encoder."
                )
        self.feedback_AE_Renderer = feedback_AE_Renderer

        self.attention_module = multihead_attention_module(
            qkv_shape,
            hidden_neuron_kwargs,
            attention_heads,
            MultiBN_domains=self.MultiBN_domains,
            initer=self.hidden_init,
        )
        if self.feedback_autoregressive_only:
            print(
                "feedback_autoregressive_only: neural activity is excluded; "
                "Q/K/V and MLP shortcuts use feedback state only "
                "(teacher forcing follows the configured schedule)"
            )
            self.mlp_module = mlp_module(
                [qkv_shape, qkv_shape],
                hidden_neuron_kwargs,
                mlp_shape,
                MultiBN_domains=self.MultiBN_domains,
                Module_Name=["attention", "feedback_shortcut"],
                initer=self.hidden_init,
            )
        elif self.feedback_mlp_feedbackFC:
            if self.feedback_mlp_feedbackFC == "from_q":
                print("feedback_mlp_feedbackFC == from_q")
                self.mlp_module = mlp_module(
                    [qkv_shape, input_shape, qkv_shape],
                    hidden_neuron_kwargs,
                    mlp_shape,
                    MultiBN_domains=self.MultiBN_domains,
                    Module_Name=["attention", "spk_shortcut", "feedback_shortcut"],
                    initer=self.hidden_init,
                )
            elif self.feedback_mlp_feedbackFC == "from_map":
                print("feedback_mlp_feedbackFC == from_map")
                self.mlp_module = mlp_module(
                    [qkv_shape, input_shape, feedback_shape],
                    hidden_neuron_kwargs,
                    mlp_shape,
                    MultiBN_domains=self.MultiBN_domains,
                    Module_Name=["attention", "spk_shortcut", "feedback_shortcut"],
                    feedback_kwargs={
                        "feedback_shape": self.feedback_shape,
                        "feedback_kernel": self.feedback_kernel,
                        "feedback_stride": self.feedback_stride,
                        "feedback_padding": self.feedback_padding,
                    },
                    initer=self.hidden_init,
                )
            else:
                print("feedback_mlp_feedbackFC == from_q_only")
                self.mlp_module = mlp_module(
                    [qkv_shape, qkv_shape],
                    hidden_neuron_kwargs,
                    mlp_shape,
                    MultiBN_domains=self.MultiBN_domains,
                    Module_Name=["attention", "feedback_shortcut"],
                    initer=self.hidden_init,
                )
        else:
            self.mlp_module = mlp_module(
                [qkv_shape, input_shape],
                hidden_neuron_kwargs,
                mlp_shape,
                MultiBN_domains=self.MultiBN_domains,
                # 保留历史参数键顺序，以兼容已有 checkpoint；输入仍按 [attention, spike] 配对。
                Module_Name=["spk_shortcut", "attention"],
                initer=self.hidden_init,
            )

        ## Readout Layer##
        predict_value_list = _feedback_predict_value_list(predict_value)
        if len(predict_value_list) > 1:
            print("RAT_SNN will predict:", predict_value_list)
            self.readout_module = nn.ModuleDict()
            for key in predict_value_list:
                self.readout_module[key] = _make_feedback_readout_for_key(
                    key, mlp_shape, self.nb_readout_heads, self.output_size,
                    tau_mem_readouts, tau_syn_readouts, self.surrogate, dt,
                    readout_init=self.readout_init, stork_like=stork_like,
                )
        else:
            single_key = predict_value_list[0] if predict_value_list else "velocity"
            self.readout_module = _make_feedback_readout_for_key(
                single_key, mlp_shape, self.nb_readout_heads, self.output_size,
                tau_mem_readouts, tau_syn_readouts, self.surrogate, dt,
                readout_init=self.readout_init, stork_like=stork_like,
            )

        print("total parameters:", count_parameters(self))
        self.reset(batch_size)

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size

        self.out = None
        self.current_epoch = 0

        self.qkv_module.reset(self.batch_size, neuro_state_reset)
        self.attention_module.reset(self.batch_size, neuro_state_reset)
        self.mlp_module.reset(self.batch_size, neuro_state_reset)
        if isinstance(self.readout_module, nn.ModuleDict):
            for key in self.readout_module.keys():
                if hasattr(self.readout_module[key], 'reset'):
                    self.readout_module[key].reset(self.batch_size, neuro_state_reset)
        else:
            if hasattr(self.readout_module, 'reset'):
                self.readout_module.reset(self.batch_size, neuro_state_reset)

        # Init recording lists
        if self.record_inp_pred:
            self.inp_rec = []
            self.pred = []
        self.inp = None
        self.out = None
        self._feedback_current_uses_ground_truth = False

        if self.trial_warmup_data is not None:
            self.get_trial_warmup_state()


    def neuro_reset_between_trial(self, batch_indices=None):
        for module in self.modules():
            if hasattr(module, "reset_between_trial"):
                module.reset_between_trial(batch_indices)


    def get_trial_warmup_state(self):
        self.trial_warmup_ing = True
        trial_warmup_dat_loader = torch.utils.data.DataLoader(
            self.trial_warmup_data,
            batch_size=1,
            shuffle=False,
        )
        with torch.no_grad():  # 禁用梯度计算
            for local_X, local_y in trial_warmup_dat_loader:
                local_X["ground_truth"] = local_y["position"]
                for key in local_X:
                    # 将每个key的value广播到对应的batch_size
                    local_X[key] = local_X[key].expand(self.batch_size, *[-1] * (local_X[key].dim() - 1)).to(self.device)

                self.trial_warmup_forward(local_X)

            for module in self.modules():
                # Extract and store states for subsequent resets
                if hasattr(module, "reset_between_trial"):
                    init_dict = {}
                    if hasattr(module, 'spk') and module.spk is not None:
                        init_dict["spk"] = module.spk.clone().detach()
                    if hasattr(module, 'mem') and module.mem is not None:
                        init_dict["mem"] = module.mem.clone().detach()
                    if hasattr(module, 'syn') and module.syn is not None:
                        init_dict["syn"] = module.syn.clone().detach()
                        
                    if len(init_dict) > 0:
                        module.initial_state = init_dict

                if hasattr(module, "clear_stored_sequences_"):
                    module.clear_stored_sequences_()

        self.trial_warmup_ing = False

    def single_forward(self, x):

        if self.dropout_p:
            inp = {
                "spike": self.input_dropout(x["spike"]),
                "feedback": x["feedback"],
            }
        else:
            inp = {
                "spike": x["spike"],
                "feedback": x["feedback"],
            }
        self.inp = inp

        # Input to qkv
        x_qkv = self.qkv_module(self.inp)

        # qkv to attention
        x_attention = self.attention_module(x_qkv)

        # 　attention to mlp
        if self.feedback_autoregressive_only:
            x_attention = [
                x_attention,
                self.qkv_module.get_feedback_shortcut_query(x_qkv[0]),
            ]
        elif self.feedback_mlp_feedbackFC:
            if self.feedback_mlp_feedbackFC == "from_q":
                x_attention = [
                    x_attention,
                    self.inp["spike"],
                    self.qkv_module.get_feedback_shortcut_query(x_qkv[0]),
                ]
            elif self.feedback_mlp_feedbackFC == "from_map":
                x_attention = [x_attention, self.inp["spike"], self.inp["feedback"]]
            else:
                x_attention = [x_attention, x_qkv[0]]
        else:
            x_attention = [x_attention, self.inp["spike"]]
        x_mlp = self.mlp_module(x_attention)

        # mlp to readout
        if isinstance(self.readout_module, nn.ModuleDict):
            new_output = {}
            for key in self.readout_module.keys():
                new_output[key] = self.readout_module[key](x_mlp)
        else:
            new_output = self.readout_module(x_mlp)

        self.out = new_output

        return new_output

    def forward(self, x):

        if not self.training:
            assert "ground_truth" not in x, "leak!!"
        # ground_truth_position = []
        # pred_position = []

        batch_size = x["spikes"].shape[0]
        t_step = x["spikes"].shape[1]
        x["spikes"] = x["spikes"].reshape(batch_size, t_step, self.input_shape[0], self.input_shape[1])
        # 优先检测输入数据是否已在 GPU (DataParallel 场景)，若全在 CPU 则跟随模型参数 (Evaluate 场景)
        device = None
        for v in x.values():
            if torch.is_tensor(v) and v.device.type != 'cpu':
                device = v.device
                break

        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        for key in x:
            if torch.is_tensor(x[key]):
                x[key] = x[key].to(device)
        self.device = device
        pos_mean = x.get("pos_mean", None)
        pos_std = x.get("pos_std", None)
        pos_shift = x.get("pos_shift", None)

        def _select_batch_stat(stat, batch_indices):
            if torch.is_tensor(stat) and stat.dim() > 0 and stat.shape[0] == batch_size:
                return stat[batch_indices]
            return stat

        self.reset(batch_size, neuro_state_reset=self.batch_reset)

        # here x is expected to be shape (batch_size, time_steps, input_dim)
        predictions = []
        if self.record_inp_pred:
            inp_recording = []
        static_context = None

        if not self.feedback_dynamic_map:
            if batch_size != 1:
                if self.feedback_generate_map:
                    last_empty_map = self.feedback_dataWapper.get_trial_map(
                        x["barrier_pos"][:, -1],
                        x["target_pos"][:, -1],
                        x["key_frame_pos"][:, -1] if self.feedback_add_keyFrame else None,
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        pos_shift=pos_shift,
                    )
                else:
                    last_empty_map = None
                if self.feedback_Encoder_V4 or self.feedback_Encoder_V5:
                    last_trial_detail = self.feedback_dataWapper.prepare_AE_inputV4(
                        x["barrier_pos"][:, -1], x["target_pos"][:, -1],
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        pos_shift=pos_shift,
                    )
                else:
                    last_trial_detail = self.feedback_dataWapper.prepare_AE_input(
                        x["barrier_pos"][:, -1], x["target_pos"][:, -1],
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        pos_shift=pos_shift,
                    )
        has_reached_mask = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        feedback_position = self.feedback_dataWapper.init_pred(
            batch_size, self.output_size, self.device
        )
        pred = (
            None
            if self.feedback_integrate_velocity_position
            else {"position": feedback_position}
        )

        for time_step in range(t_step):
            mismatch_indices = None

            if time_step == 0:
                empty_map = None
                trial_map = None
                if self.feedback_generate_map:
                    empty_map = self.feedback_dataWapper.get_trial_map(
                        x["barrier_pos"][:, time_step],
                        x["target_pos"][:, time_step],
                        x["key_frame_pos"][:, time_step] if self.feedback_add_keyFrame else None,
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        pos_shift=pos_shift,
                    )
                    trial_map = empty_map.clone().detach()
                if self.feedback_Encoder_V4 or self.feedback_Encoder_V5:
                    trial_detail = self.feedback_dataWapper.prepare_AE_inputV4(
                        x["barrier_pos"][:, time_step], x["target_pos"][:, time_step],
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        pos_shift=pos_shift,
                    )
                else:
                    trial_detail = self.feedback_dataWapper.prepare_AE_input(
                        x["barrier_pos"][:, time_step], x["target_pos"][:, time_step],
                        pos_mean=pos_mean,
                        pos_std=pos_std,
                        pos_shift=pos_shift,
                    )
                if self.feedback_Encoder_V5:
                    static_context = self._feedback_q_module().encode_static_context(trial_detail)
            else:
                env_change_indices, trial_boundary_indices = resolve_trial_reset_indices(x, time_step)
                if len(env_change_indices) > 0 or len(trial_boundary_indices) > 0:

                    # env_change_indices 驱动环境编码更新（旧语义）；trial_boundary_indices 驱动神经/预测重置。
                    mismatch_indices = env_change_indices

                    # ground_truth_position = []
                    # pred_position = []

                    if self.feedback_trial_reset:
                        self.neuro_reset_between_trial(trial_boundary_indices)
                    elif self.trial_position_reset:
                        if (
                            isinstance(self.readout_module, nn.ModuleDict)
                            and "position" in self.readout_module
                        ):
                            for module in self.readout_module["position"].modules():
                                if hasattr(module, "reset_between_trial"):
                                    module.reset_between_trial(trial_boundary_indices)

                    new_pred = self.feedback_dataWapper.init_pred(batch_size, self.output_size, self.device)
                    feedback_position = feedback_position.clone()
                    feedback_position[trial_boundary_indices] = new_pred[trial_boundary_indices]
                    if not self.feedback_integrate_velocity_position:
                        pred["position"][trial_boundary_indices] = new_pred[trial_boundary_indices]
                    has_reached_mask[mismatch_indices] = False

                    if self.feedback_dynamic_map:
                        if len(mismatch_indices) > 0:
                            triggered_barrier = x["barrier_pos"][mismatch_indices, time_step]
                            triggered_target = x["target_pos"][mismatch_indices, time_step]
                            triggered_key = x["key_frame_pos"][mismatch_indices, time_step] if self.feedback_add_keyFrame else None
                            
                            if self.feedback_generate_map:
                                new_trial_map = self.feedback_dataWapper.get_trial_map(
                                    triggered_barrier, triggered_target, triggered_key,
                                    pos_mean=_select_batch_stat(pos_mean, mismatch_indices),
                                    pos_std=_select_batch_stat(pos_std, mismatch_indices),
                                    pos_shift=_select_batch_stat(pos_shift, mismatch_indices),
                                )
                                trial_map[mismatch_indices] = new_trial_map
                                empty_map[mismatch_indices] = new_trial_map
                            
                            if self.feedback_Encoder_V4 or self.feedback_Encoder_V5:
                                new_trial_detail = self.feedback_dataWapper.prepare_AE_inputV4(
                                    triggered_barrier, triggered_target,
                                    pos_mean=_select_batch_stat(pos_mean, mismatch_indices),
                                    pos_std=_select_batch_stat(pos_std, mismatch_indices),
                                    pos_shift=_select_batch_stat(pos_shift, mismatch_indices),
                                )
                            else:
                                new_trial_detail = self.feedback_dataWapper.prepare_AE_input(
                                    triggered_barrier, triggered_target,
                                    pos_mean=_select_batch_stat(pos_mean, mismatch_indices),
                                    pos_std=_select_batch_stat(pos_std, mismatch_indices),
                                    pos_shift=_select_batch_stat(pos_shift, mismatch_indices),
                                )
                            trial_detail = trial_detail.clone()
                            trial_detail[mismatch_indices] = new_trial_detail
                            if self.feedback_Encoder_V5:
                                static_context = static_context.clone()
                                static_context[mismatch_indices] = self._feedback_q_module().encode_static_context(new_trial_detail)

                    else:
                        if batch_size != 1:
                            if self.feedback_generate_map:
                                trial_map[mismatch_indices] = last_empty_map[mismatch_indices]
                                empty_map[mismatch_indices] = last_empty_map[mismatch_indices]
                            trial_detail = trial_detail.clone()
                            trial_detail[mismatch_indices] = last_trial_detail[mismatch_indices]
                            if self.feedback_Encoder_V5:
                                static_context = static_context.clone()
                                static_context[mismatch_indices] = self._feedback_q_module().encode_static_context(
                                    last_trial_detail[mismatch_indices]
                                )
    
                        else:
                            if self.feedback_generate_map:
                                new_trial_map = self.feedback_dataWapper.get_trial_map(
                                    x["barrier_pos"][:, time_step],
                                    x["target_pos"][:, time_step],
                                    x["key_frame_pos"][:, time_step] if self.feedback_add_keyFrame else None,
                                    pos_mean=pos_mean,
                                    pos_std=pos_std,
                                    pos_shift=pos_shift,
                                )
                                trial_map[mismatch_indices] = new_trial_map[mismatch_indices]
                                empty_map[mismatch_indices] = new_trial_map[mismatch_indices]
    
                            if self.feedback_Encoder_V4 or self.feedback_Encoder_V5:
                                new_trial_detail = self.feedback_dataWapper.prepare_AE_inputV4(
                                    x["barrier_pos"][:, time_step], x["target_pos"][:, time_step],
                                    pos_mean=pos_mean,
                                    pos_std=pos_std,
                                    pos_shift=pos_shift,
                                )
                            else:
                                new_trial_detail = self.feedback_dataWapper.prepare_AE_input(
                                    x["barrier_pos"][:, time_step], x["target_pos"][:, time_step],
                                    pos_mean=pos_mean,
                                    pos_std=pos_std,
                                    pos_shift=pos_shift,
                                )
                            trial_detail = trial_detail.clone()
    
                            trial_detail[mismatch_indices] = new_trial_detail[mismatch_indices]
                            if self.feedback_Encoder_V5:
                                static_context = static_context.clone()
                                static_context[mismatch_indices] = self._feedback_q_module().encode_static_context(
                                    new_trial_detail
                                )[mismatch_indices]

            current_pos, trial_map, has_reached_mask = self.get_current_pos_and_rm_barrier(
                x, time_step, pred, trial_map, x["target_pos"][:, time_step], empty_map,
                has_reached_mask, feedback_position=feedback_position
            )
            current_velocity = (
                self.get_current_velocity_for_feedback(x, time_step, pred, current_pos)
                if self.feedback_AE_velocity_aux else None
            )
            trial_detail = self.feedback_dataWapper.upadta_AE_input(
                trial_detail, current_pos, current_velocity
            )

            if self.feedback_Encoder_V5:
                current_feedback = {
                    "static_context": static_context,
                    "dynamic_detail": trial_detail[:, 2:, :].detach(),
                }
            elif self.feedback_AE_Renderer:
                current_feedback = trial_detail.detach()
            else:
                current_feedback = trial_map.detach() if trial_map is not None else None
            x_t = {"spike": x["spikes"][:, time_step, :], "feedback": current_feedback}
            if mismatch_indices is not None and hasattr(self, "_reset_keyframe_plan_state_between_trial"):
                x_t["keyframe_plan_reset_indices"] = trial_boundary_indices
            if "rolling_spatial_coords" in x:
                x_t["rolling_spatial_coords"] = x["rolling_spatial_coords"][:, time_step]
                x_t["current_position_for_plan"] = current_pos
            if "rolling_velocity_coords" in x:
                x_t["rolling_velocity_coords"] = x["rolling_velocity_coords"][:, time_step]
            if "temporal_confidence" in x:
                x_t["temporal_confidence"] = x["temporal_confidence"][:, time_step]
            # V2 辅助标签逐时间步拆分（含 current ground_truth 供 Teacher Forcing 使用）
            if "ground_truth" in x:
                x_t["ground_truth"] = x["ground_truth"][:, time_step, :]
            for aux_key in ("ground_truth_prev", "ground_truth_next", "ground_truth_theta"):
                if aux_key in x:
                    x_t[aux_key] = x[aux_key][:, time_step, :]

            pred = self.single_forward(x_t)
            if self.feedback_integrate_velocity_position:
                if isinstance(pred, dict):
                    if "velocity" not in pred:
                        raise RuntimeError(
                            "Velocity-integrated feedback requires a velocity "
                            "prediction."
                        )
                    predicted_velocity = pred["velocity"]
                elif torch.is_tensor(pred):
                    predicted_velocity = pred
                else:
                    raise RuntimeError(
                        "Velocity-integrated feedback requires a Tensor output "
                        "or a prediction dictionary containing velocity."
                    )
                feedback_position = self._integrate_feedback_position(
                    current_pos, predicted_velocity, x
                ).detach()
            elif isinstance(pred, dict) and "position" in pred:
                feedback_position = pred["position"]
            predictions.append(pred)
            # ground_truth_position.append(x["ground_truth"][:, time_step, :])
            # pred_position.append(pred["position"])

            if self.record_inp_pred:

                # inp_recording.append(x_t)
                # Create a detached CPU copy for recording to save GPU memory
                x_t_rec = {}
                for k, v in x_t.items():
                    if isinstance(v, torch.Tensor):
                        x_t_rec[k] = v.detach().cpu()
                    elif isinstance(v, dict):
                        x_t_rec[k] = {
                            kk: vv.detach().cpu() if isinstance(vv, torch.Tensor) else vv
                            for kk, vv in v.items()
                        }
                    else:
                        x_t_rec[k] = v
                inp_recording.append(x_t_rec)

        if isinstance(self.readout_module, nn.ModuleDict):
            new_predictions = {}
            for key in self.readout_module.keys():
                new_predictions[key] = torch.stack([p[key] for p in predictions], dim=1)
            predictions = new_predictions
        else:
            predictions = torch.stack(predictions, dim=1)

        if self.record_inp_pred:
            if self.feedback_shape:
                def _stack_record_values(values):
                    first = values[0]
                    if isinstance(first, torch.Tensor):
                        return torch.stack(values)
                    if isinstance(first, dict):
                        return {
                            kk: _stack_record_values([value[kk] for value in values])
                            for kk in first.keys()
                        }
                    return values

                new_inp_recording = {}
                for key in inp_recording[0].keys():
                    new_inp_recording[key] = _stack_record_values([p[key] for p in inp_recording])
                inp_recording = new_inp_recording
            else:
                inp_recording = torch.stack(inp_recording)
            self.inp_rec.append(inp_recording)
            self.pred.append(predictions)

        self.out = predictions

        return predictions

    def get_qkv_module(self, neuron_kwargs, initer, con_kwargs, feedback_kwargs):
        if self.attention_qkv == "conv_linear":
            return qkv_Conv_Linear(
                neuron_kwargs=neuron_kwargs,
                initer=initer,
                **con_kwargs,
                **feedback_kwargs,
            )
        # elif self.attention_qkv == "conv":
        #     return qkv_Conv(
        #         neuron_kwargs=neuron_kwargs,
        #         initer=initer,
        #         **con_kwargs,
        #       ** feedback_kwargs,
        #     )
        elif self.attention_qkv == "linear":
            return qkv_Linear(
                neuron_kwargs=neuron_kwargs,
                initer=initer,
                **con_kwargs,
                **feedback_kwargs,
            )
        else:
            raise NotImplementedError

    def reset_record_time(self):
        for module in self.modules():
            if hasattr(module, 'reset_record_time') and not isinstance(module, RAT_SNN_feedback):
                module.reset_record_time()

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)

            self.qkv_module.Multi_BN_switch(domain)
            self.attention_module.Multi_BN_switch(domain)
            self.mlp_module.Multi_BN_switch(domain)
        else:
            raise NotImplementedError

    def rep(self):
        self.qkv_module.rep()
        self.attention_module.rep()
        self.mlp_module.rep()
        print("Rep Done")

        return self

    def feedback_AE_train(self, trainFlag):
        if self.feedback_AE:
            feedback_q = self._feedback_q_module()
            feedback_q.requires_grad_(trainFlag)

            # 控制 BN/Dropout 模式
            if trainFlag:
                feedback_q.train()
            else:
                feedback_q.eval()

        return self

    def _feedback_q_module(self):
        if hasattr(self.qkv_module, "module_ar_feedback"):
            return self.qkv_module.module_ar_feedback
        if hasattr(self.qkv_module, "module_q_feedback"):
            return self.qkv_module.module_q_feedback
        return self.qkv_module.module_q

    def set_epoch(self, epoch=None, feedback_max_epoch_ratio=None):
        """
        设置当前训练轮数并更新teacher forcing比例
        """

        if self.feedback_shape:
            if epoch is not None:
                self.current_epoch = epoch
            else:
                self.current_epoch += 1
            if feedback_max_epoch_ratio is not None:
                self.feedback_max_epoch_ratio = feedback_max_epoch_ratio

            max_epoch_adjusted = self.feedback_teacher_forcing_max_epochs * self.feedback_max_epoch_ratio
            if self.current_epoch > max_epoch_adjusted:
                self.teacher_forcing_ratio = self.feedback_teacher_forcing_ratio_end
            else:
                self.teacher_forcing_ratio = self.feedback_teacher_forcing_ratio_end + (
                        (self.feedback_teacher_forcing_ratio_start - self.feedback_teacher_forcing_ratio_end) *
                        (1 + math.cos(math.pi * self.current_epoch / max_epoch_adjusted)) / 2
                )
            # print(f"Epoch {self.current_epoch}: Teacher Forcing Ratio = {self.teacher_forcing_ratio:.4f}")

    @staticmethod
    def _as_integration_stat(stat, reference, name):
        if stat is None:
            raise KeyError(
                f"{name} is required to integrate z-scored velocity into position."
            )
        value = torch.as_tensor(
            stat, device=reference.device, dtype=reference.dtype
        )
        try:
            torch.broadcast_shapes(value.shape, reference.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} cannot broadcast to "
                f"{tuple(reference.shape)}."
            ) from exc
        return value

    def _integrate_feedback_position(self, position, velocity, x):
        velocity = velocity[..., :position.shape[-1]]
        if not self.feedback_position_velocity_zscore:
            return position + velocity * self.time_step

        velocity_mean = self._as_integration_stat(
            x.get("velocity_mean"), velocity, "velocity_mean"
        )
        velocity_std = self._as_integration_stat(
            x.get("velocity_std"), velocity, "velocity_std"
        )
        position_std = self._as_integration_stat(
            x.get("pos_std"), position, "pos_std"
        )
        position_std = position_std.abs().clamp_min(
            torch.finfo(position.dtype).eps
        )
        physical_velocity = velocity * velocity_std + velocity_mean
        return position + physical_velocity * self.time_step / position_std

    def get_current_pos_and_rm_barrier(
        self,
        x,
        time_step,
        pred,
        trial_map,
        target_pos,
        empty_map,
        has_reached_mask,
        feedback_position=None,
    ):  # Scheduled Sampling 决策
        # 决定下一个时间步的 feedback 是来自真实数据还是模型预测
        if (
            self.training
            and "ground_truth" in x
            and random.random() < self.teacher_forcing_ratio
        ):
            # 使用 Teacher Forcing (真实标签)
            current_pos = _feedback_teacher_forcing_position(
                x, time_step, self.feedback_teacher_forcing_previous_step
            )
            self._feedback_current_uses_ground_truth = True
        elif self.trial_warmup_ing and "ground_truth" in x:
            # 使用 Teacher Forcing (真实标签)
            current_pos = _feedback_teacher_forcing_position(
                x, time_step, self.feedback_teacher_forcing_previous_step
            )
            self._feedback_current_uses_ground_truth = True
        else:
            # 使用模型预测作为 Feedback (需要 detach 以防梯度爆炸，视具体架构而定，通常RNN类需要保留梯度流)
            # 对于纯反馈输入，通常直接使用 prediction
            if self.feedback_integrate_velocity_position:
                if feedback_position is None:
                    raise RuntimeError(
                        "Velocity-integrated feedback position state is missing."
                    )
                current_pos = feedback_position.detach()
            else:
                current_pos = pred["position"].detach()
            self._feedback_current_uses_ground_truth = False

        # # --- Barrier Collision Detection ---
        # is_in_barrier = None
        # if "barrier_pos" in x:
        #     # 1. Un-normalize current_pos to physical coordinates
        #     phys_pos = current_pos.clone()
        #
        #     # Access wrapper parameters
        #     wapper = self.feedback_dataWapper
        #     pos_mean = wapper.trial_map_pos_mean
        #     pos_std = wapper.trial_map_pos_std
        #     pos_shift = wapper.trial_map_pos_shift
        #     device = phys_pos.device
        #
        #     if pos_std is not None:
        #         phys_pos = phys_pos * pos_std.to(device)
        #     if pos_mean is not None:
        #         phys_pos = phys_pos + pos_mean.to(device)
        #     if pos_shift is not None:
        #         pos_shift = pos_shift.to(device)
        #         # pos_shift is likely (2,)
        #         phys_pos[:, 0] = phys_pos[:, 0] + pos_shift[0]
        #         phys_pos[:, 1] = phys_pos[:, 1] + pos_shift[1]
        #
        #     # 2. Check overlap with barriers
        #     # barriers shape: (B, N_barriers, 4) -> [cx, cy, half_w, half_h]
        #     barriers = x["barrier_pos"][:, time_step, :, :]
        #
        #     # Expand dims for broadcasting: P=(B, 1, 2) vs B=(B, N, 4)
        #     px = phys_pos[:, 0].unsqueeze(1)  # (B, 1)
        #     py = phys_pos[:, 1].unsqueeze(1)  # (B, 1)
        #
        #     bx = barriers[:, :, 0]
        #     by = barriers[:, :, 1]
        #     bhw = barriers[:, :, 2]
        #     bhh = barriers[:, :, 3]
        #
        #     # Check axis-aligned bounding box collision
        #     in_x = (px >= (bx - bhw)) & (px <= (bx + bhw))
        #     in_y = (py >= (by - bhh)) & (py <= (by + bhh))
        #
        #     # Ignore padded barriers (usually all zeros)
        #     valid_barrier = (bhw > 1e-6) | (bhh > 1e-6)
        #
        #     # Any collision for each sample in batch?
        #     is_in_barrier = (in_x & in_y & valid_barrier).any(dim=1)  # (B,)
        # # -----------------------------------

        if self.feedback_reach_detect:
            # reach检测
            current_reach = self.feedback_dataWapper.reach_detect(
                current_pos,
                target_pos,
                self.feedback_reach_detect,
            )

            # 【核心逻辑优化】
            # 触发条件：当前满足 reach 且 之前从未触发过
            # ~has_reached_mask 表示“之前没reach”
            trigger_indices = current_reach & (~has_reached_mask)

            # 只有存在需要触发的 trial 时才进行昂贵的 map 操作
            if trigger_indices.any():
                if trial_map is not None:
                    # 原位减法，速度最快
                    trial_map[trigger_indices] -= empty_map[trigger_indices]
    
                    # (可选) 为了数值安全，防止微小误差导致的负数，可以加一步 clamp
                # trial_map[trigger_indices].clamp_(min=0)

            # 更新状态：将当前 reach 的累积到历史状态中
            has_reached_mask = has_reached_mask | current_reach

        if trial_map is not None:
            trial_map = self.feedback_dataWapper.update_position(
                trial_map,
                current_pos,
                pos_mean=x.get("pos_mean", None),
                pos_std=x.get("pos_std", None),
                pos_shift=x.get("pos_shift", None),
            )
        # if self.training:
        #     trial_map = self.feedback_dataWapper.update_position(trial_map, current_pos,True)

        return current_pos, trial_map, has_reached_mask

    def get_current_velocity_for_feedback(self, x, time_step, pred, current_pos):
        if (
                getattr(self, "_feedback_current_uses_ground_truth", False)
                and "ground_truth_velocity" in x
        ):
            return x["ground_truth_velocity"][:, time_step, :2]
        if isinstance(pred, dict) and "velocity" in pred:
            return pred["velocity"].detach()
        if self.feedback_integrate_velocity_position and torch.is_tensor(pred):
            return pred.detach()
        if self.feedback_autoregressive_only:
            # 第一个时间步还没有速度预测；严格 AR 消融用零初始化，
            # 不能回退到 ground_truth_velocity。
            return torch.zeros_like(current_pos[:, :2])
        if "ground_truth_velocity" in x:
            return x["ground_truth_velocity"][:, time_step, :2]
        return torch.zeros_like(current_pos[:, :2])

    # def teacher_forcing_mix(self, feedback_data, groundtruth_data):
    #     """
    #     根据当前的teacher forcing比例混合反馈数据和ground truth数据。
    #     """
    #     if self.feedback_Flag:
    #         batch_size = feedback_data.shape[0]
    #         mask = torch.rand(batch_size, device=feedback_data.device) < self.teacher_forcing_ratio
    #         mixed_data = torch.where(mask.unsqueeze(-1), groundtruth_data, feedback_data)
    #         return mixed_data
    #     else:
    #         return feedback_data

    def to(self, *args, **kwargs):
        """Override nn.Module.to to同步self.device.

        Accepts the same signatures as nn.Module.to; after moving parameters,
        we record the target device so forward/initializers can reference it.
        """

        target_device = None
        if args:
            # Common patterns: to(device), to(dtype), to(device, dtype)
            for a in args:
                if isinstance(a, (torch.device, str)):
                    target_device = torch.device(a)
                    break
        if target_device is None and "device" in kwargs:
            target_device = torch.device(kwargs["device"])

        # Move module parameters/buffers
        super_result = super().to(*args, **kwargs)

        if target_device is None:
            # Fallback: infer from first parameter after move
            try:
                target_device = next(self.parameters()).device
            except StopIteration:
                target_device = torch.device("cpu")

        self.device = target_device
        return super_result

    # DataParallel.to 会调用子模块的 _apply；覆盖 _apply 以确保 self.device 同步
    def _apply(self, fn: callable, **kwargs):
        result = super()._apply(fn, **kwargs)
        try:
            # 更新当前设备到第一个参数所在位置
            self.device = next(self.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")
        return result

    def set_trial_warmup_data(self, trial_warmup_data):
        self.trial_warmup_data = trial_warmup_data

    def trial_warmup_forward(self, x):

        # if not self.training:
        #     assert "ground_truth" not in x, "leak!!"
        # ground_truth_position = []
        # pred_position = []

        batch_size = x["spikes"].shape[0]
        t_step = x["spikes"].shape[1]
        x["spikes"] = x["spikes"].reshape(batch_size, t_step, self.input_shape[0], self.input_shape[1])
        # 优先检测输入数据是否已在 GPU (DataParallel 场景)，若全在 CPU 则跟随模型参数 (Evaluate 场景)
        device = None
        for v in x.values():
            if torch.is_tensor(v) and v.device.type != 'cpu':
                device = v.device
                break

        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        for key in x:
            if torch.is_tensor(x[key]):
                x[key] = x[key].to(device)
        self.device = device
        pos_mean = x.get("pos_mean", None)
        pos_std = x.get("pos_std", None)
        pos_shift = x.get("pos_shift", None)


        # here x is expected to be shape (batch_size, time_steps, input_dim)
        predictions = []
        if self.record_inp_pred:
            inp_recording = []

        has_reached_mask = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        pred = {}
        pred["position"] = self.feedback_dataWapper.init_pred(batch_size, self.output_size, self.device)
        empty_map = self.feedback_dataWapper.get_trial_map(
            x["barrier_pos"][:, 0],
            x["target_pos"][:, 0],
            x["key_frame_pos"][:, 0] if self.feedback_add_keyFrame else None,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )
        trial_map = empty_map
        if self.feedback_Encoder_V4:
            trial_detail = self.feedback_dataWapper.prepare_AE_inputV4(
                x["barrier_pos"][:, 0], x["target_pos"][:, 0],
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
        else:
            trial_detail = self.feedback_dataWapper.prepare_AE_input(
                x["barrier_pos"][:, 0], x["target_pos"][:, 0],
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
        x["spikes"] = torch.bernoulli(x["spikes"]+self.trial_warm_up_gain).to(x["spikes"].dtype)

        for time_step in range(t_step):

            current_pos, trial_map, has_reached_mask = self.get_current_pos_and_rm_barrier(
                x, time_step, pred, trial_map, x["target_pos"][:, time_step], empty_map,
                has_reached_mask
            )
            trial_detail = self.feedback_dataWapper.upadta_AE_input(trial_detail, current_pos)

            if self.feedback_AE_Renderer:
                current_feedback = trial_detail.detach()
            else:
                current_feedback = trial_map.detach()
            x_t = {"spike": x["spikes"][:, time_step, :], "feedback": current_feedback}

            pred = self.single_forward(x_t)
            # predictions.append(pred)
            # # ground_truth_position.append(x["ground_truth"][:, time_step, :])
            # # pred_position.append(pred["position"])

        del trial_map
        del empty_map


class _FlatLinearReadout(nn.Module):
    """轻量连续辅助读出头，用于非 2 维的关键帧辅助目标。"""

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        if x.dim() > 2:
            x = x.reshape(x.shape[0], -1)
        return self.linear(x)

    def reset(self, batch_size=None, neuro_state_reset=True):
        return


_AUX_READOUT_OUTPUT_SIZES = {
    "rolling_spatial_coords": 4,
    "rolling_velocity_coords": 4,
    "rolling_acceleration_coords": 4,
    "temporal_confidence": 1,
}


def _feedback_predict_value_list(predict_value):
    if predict_value is None:
        return []
    if isinstance(predict_value, str):
        return [predict_value]
    try:
        return [str(v) for v in list(predict_value)]
    except TypeError:
        return [str(predict_value)]


def _feedback_predict_value_for_cfg(cfg):
    values = _feedback_predict_value_list(getattr(cfg, "predict_value", None))
    if getattr(cfg.model, "multi_predict", False):
        return values
    return [values[0] if values else "velocity"]


def _feedback_readout_output_size(key, default_size=2):
    return int(_AUX_READOUT_OUTPUT_SIZES.get(str(key), default_size))


def _make_feedback_readout_for_key(
        key,
        in_features,
        nb_readout_heads,
        default_output_size,
        tau_mem_readouts,
        tau_syn_readouts,
        surrogate,
        dt,
        readout_init=None,
        stork_like=True,
):
    output_size = _feedback_readout_output_size(key, default_output_size)
    if str(key) in _AUX_READOUT_OUTPUT_SIZES:
        return _FlatLinearReadout(get_matrix_elem_num(in_features), output_size, bias=False)
    return readout_module(
        in_features=in_features,
        nb_readout_heads=nb_readout_heads,
        output_size=output_size,
        tau_mem_readouts=tau_mem_readouts,
        tau_syn_readouts=tau_syn_readouts,
        surrogate=surrogate,
        dt=dt,
        readout_init=readout_init,
        stork_like=stork_like,
    )


class basic_Module(nn.Module):

    def __init__(
            self,
            Module_class,
            Module_kwargs,
            neuron_kwargs,
            name="none",
            initer=None,
            neuron_class=CustomSynaptic,
    ):
        super().__init__()
        self.cons = nn.ModuleList()
        self.batch_size = neuron_kwargs["batch_size"]
        self.name = name

        if isinstance(Module_class, list):
            for m_class, m_kwargs in zip(Module_class, Module_kwargs):
                con = m_class(**m_kwargs)
                con.name = "con_" + name
                self.cons.append(con)
        else:
            con = Module_class(**Module_kwargs)
            con.name = "con_" + name
            self.cons.append(con)
        self.neuron = neuron_class(
            **neuron_kwargs
        )
        self.neuron.name = "neuron_" + name
        # initialize hidden weights
        if initer is not None:
            for con in self.cons:
                initer.initialize((self.neuron, con))

        return

    def forward(self, x):
        x_con = []
        for con in self.cons:
            x_con.append(con(x))
        x_con = torch.stack(x_con).sum(dim=0)
        if x_con.shape[1:] != self.neuron.shape:
            x_con = x_con.reshape((x_con.shape[0],) + self.neuron.shape)

        x_neuron = self.neuron(x_con)

        return x_neuron

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size
        self.neuron.reset_neuron_state(self.batch_size, neuro_state_reset)


class qkv_Module(nn.Module):

    def __init__(self, neuron_kwargs,
                 flatten_input=True,
                 initer=None,
                 propagate_gradients=True,
                 MultiBN_domains=None,
                 feedback_shape=(1, 400, 400),
                 feedback_query_fusion="env_only",
                 feedback_query_fusion_alpha_init=0.0,
                 feedback_query_fusion_alpha_trainable=True,
                 feedback_mlp_from_q_env_only=False,
                 feedback_qkv_from_ar=False,
                 ):
        super().__init__()

        self.neuron_kwargs = neuron_kwargs
        self.initer = initer
        self.flatten_input = flatten_input
        self.propagate_gradients = propagate_gradients
        self.batch_size = neuron_kwargs["batch_size"]
        self.feedback_query_fusion = str(feedback_query_fusion or "env_only")
        self.feedback_mlp_from_q_env_only = bool(feedback_mlp_from_q_env_only)
        self.feedback_qkv_from_ar = bool(feedback_qkv_from_ar)
        if self.feedback_qkv_from_ar and self.feedback_query_fusion != "env_only":
            raise ValueError(
                "feedback_qkv_from_ar=True requires "
                "feedback_query_fusion='env_only'."
            )
        if self.feedback_query_fusion not in {
            "env_only",
            "spike_env_add",
            "spike_query_feedback_shortcut",
        }:
            raise ValueError(
                "feedback_query_fusion must be 'env_only', 'spike_env_add', or "
                "'spike_query_feedback_shortcut', "
                f"got {self.feedback_query_fusion!r}."
            )
        self.uses_spike_query = self.feedback_query_fusion in {
            "spike_env_add",
            "spike_query_feedback_shortcut",
        }
        if self.feedback_query_fusion == "spike_env_add":
            self.feedback_query_alpha = nn.Parameter(
                torch.tensor(float(feedback_query_fusion_alpha_init)),
                requires_grad=bool(feedback_query_fusion_alpha_trainable),
            )
        self.last_q_spike = None
        self.last_q_env = None
        self.last_q_fused = None

        # self.feedback_pool_before = nn.MaxPool2d(kernel_size=2, stride=2)
        self.feedback_pool_before = nn.MaxPool2d(kernel_size=4, stride=4)
        self.feedback_shape = calculate_simple_pool(
            feedback_shape[0], feedback_shape[1], feedback_shape[2],
            kernel=self.feedback_pool_before.kernel_size,
            stride=self.feedback_pool_before.stride, )

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

    def _detach_feedback(self, feedback):
        if torch.is_tensor(feedback):
            return feedback.detach()
        if isinstance(feedback, dict):
            return {
                key: self._detach_feedback(value)
                for key, value in feedback.items()
            }
        return feedback

    def _forward_feedback_query(self, module, feedback):
        if isinstance(module, __feedback_Encoder__):
            return module(feedback)
        return module(self.feedback_pool_before(feedback))

    def get_feedback_shortcut_query(self, attention_query):
        """返回 MLP from_q 分支应使用的 feedback query。"""
        if (
            self.feedback_mlp_from_q_env_only
            or self.feedback_query_fusion == "spike_query_feedback_shortcut"
        ):
            if self.last_q_env is None:
                raise RuntimeError(
                    "feedback query is unavailable; run qkv_Module.forward() first."
                )
            return self.last_q_env
        return attention_query

    def forward(self, x):
        if not self.propagate_gradients:
            x["spike"] = x["spike"].detach()
            x["feedback"] = self._detach_feedback(x["feedback"])

        if self.feedback_qkv_from_ar:
            if not hasattr(self, "module_ar_feedback"):
                raise RuntimeError(
                    "feedback_qkv_from_ar=True requires module_ar_feedback."
                )
            ar_state = self._forward_feedback_query(
                self.module_ar_feedback, x["feedback"]
            )
            q = self.module_q(ar_state)
            k = self.module_k(ar_state)
            v = self.module_v(ar_state)
            self.last_q_spike = None
            self.last_q_env = q
            self.last_q_fused = q
        elif self.uses_spike_query:
            if not hasattr(self, "module_q_feedback"):
                raise RuntimeError(
                    f"feedback_query_fusion={self.feedback_query_fusion!r} "
                    "requires module_q_feedback."
                )
            q_spike = self.module_q(x["spike"])
            q_env = self._forward_feedback_query(self.module_q_feedback, x["feedback"])
            if self.feedback_query_fusion == "spike_env_add":
                alpha = self.feedback_query_alpha.to(
                    device=q_spike.device,
                    dtype=q_spike.dtype,
                )
                q = q_spike + alpha * q_env
            else:
                q = q_spike
            self.last_q_spike = q_spike
            self.last_q_env = q_env
            self.last_q_fused = q
        else:
            q = self._forward_feedback_query(self.module_q, x["feedback"])
            self.last_q_spike = None
            self.last_q_env = q
            self.last_q_fused = q
            k = self.module_k(x["spike"])
            v = self.module_v(x["spike"])

        return (q, k, v)

    def set_qkv_up(self, Module_class, Module_kwargs, neuron_kwargs, initer):
        ## q Layer##
        self.module_q = basic_Module(Module_class, Module_kwargs, neuron_kwargs,
                                     "q", initer)

        ## k Layer##
        self.module_k = basic_Module(Module_class, Module_kwargs, neuron_kwargs,
                                     "k", initer)

        ## v Layer##
        self.module_v = basic_Module(Module_class, Module_kwargs, neuron_kwargs,
                                     "v", initer)

    def set_kv_up(self, Module_class, Module_kwargs, neuron_kwargs, initer):
        ## k Layer##
        self.module_k = basic_Module(Module_class, Module_kwargs, neuron_kwargs,
                                     "k", initer)

        ## v Layer##
        self.module_v = basic_Module(Module_class, Module_kwargs, neuron_kwargs,
                                     "v", initer)

    def set_ar_qkv_up(self, neuron_kwargs, initer, bias=False):
        """从共享任务/位置状态建立三个独立的 Q/K/V 投影。"""
        ar_linear_kwargs = {
            "in_features": get_matrix_elem_num(self.output_shape),
            "out_features": get_matrix_elem_num(self.output_shape),
            "out_channels": self.output_shape[0],
            "bias": bias,
            "flatten_input": True,
            "identity": False,
            "domains": self.MultiBN_domains,
        }
        self.set_qkv_up(
            RepVGGLinearBlock1d,
            ar_linear_kwargs,
            neuron_kwargs,
            initer,
        )

    def set_feedback_q_up(self, Module_class, Module_kwargs, neuron_kwargs, initer):
        ## q Layer##
        if self.feedback_qkv_from_ar:
            target_name = "module_ar_feedback"
            module_name = "ar_feedback"
        elif self.uses_spike_query:
            target_name = "module_q_feedback"
            module_name = "q_feedback"
        else:
            target_name = "module_q"
            module_name = "q"
        setattr(
            self,
            target_name,
            basic_Module(Module_class, Module_kwargs, neuron_kwargs, module_name, initer),
        )

    def _set_feedback_query_module(self, module):
        if self.feedback_qkv_from_ar:
            self.module_ar_feedback = module
        elif self.uses_spike_query:
            self.module_q_feedback = module
        else:
            self.module_q = module

    def _reset_module(self, module, batch_size, neuro_state_reset):
        if isinstance(module, (nn.Sequential, nn.ModuleList)):
            for submodule in module:
                if hasattr(submodule, 'reset'):
                    submodule.reset(batch_size, neuro_state_reset)
        elif hasattr(module, 'reset'):
            module.reset(batch_size, neuro_state_reset)

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size

        self._reset_module(self.module_q, self.batch_size, neuro_state_reset)
        if self.feedback_qkv_from_ar:
            self._reset_module(
                self.module_ar_feedback, self.batch_size, neuro_state_reset
            )
        elif self.uses_spike_query:
            self._reset_module(self.module_q_feedback, self.batch_size, neuro_state_reset)
        self.module_k.reset(self.batch_size, neuro_state_reset)
        self.module_v.reset(self.batch_size, neuro_state_reset)
        self.last_q_spike = None
        self.last_q_env = None
        self.last_q_fused = None

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)
                for module in self.modules():
                    if hasattr(module, 'add_domain') and isinstance(module, MultiBatchNorm):
                        module.add_domain(domain)
            else:
                for module in self.modules():
                    if hasattr(module, 'set_domain') and isinstance(module, MultiBatchNorm):
                        module.set_domain(domain)
        else:
            raise NotImplementedError

    def rep(self):
        for module in self.modules():
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()


class qkv_Linear(qkv_Module):
    def __init__(self,
                 input_shape,  # (input_channels, input_length)
                 output_shape,  # (output_channels, output_length)
                 neuron_kwargs,
                 bias=False,
                 flatten_input=True,
                 initer=None,
                 RepFlag=True,
                 propagate_gradients=True,
                 MultiBN_domains=None,
                 feedback_shape=(1, 400, 400),
                 feedback_kernel=[7],
                 feedback_stride=[2],
                 feedback_padding=0,
                 feedback_depth=1,
                 feedback_query_fusion="env_only",
                 feedback_query_fusion_alpha_init=0.0,
                 feedback_query_fusion_alpha_trainable=True,
                 feedback_mlp_from_q_env_only=False,
                 feedback_qkv_from_ar=False,
                 ):
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.feedback_depth = feedback_depth
        neuron_kwargs = {
            **neuron_kwargs,
            "shape": self.output_shape,
        }

        super().__init__(
            neuron_kwargs=neuron_kwargs,
            flatten_input=flatten_input,
            initer=initer,
            propagate_gradients=propagate_gradients,
            MultiBN_domains=MultiBN_domains,
            feedback_shape=feedback_shape,
            feedback_query_fusion=feedback_query_fusion,
            feedback_query_fusion_alpha_init=feedback_query_fusion_alpha_init,
            feedback_query_fusion_alpha_trainable=feedback_query_fusion_alpha_trainable,
            feedback_mlp_from_q_env_only=feedback_mlp_from_q_env_only,
            feedback_qkv_from_ar=feedback_qkv_from_ar,
        )

        if input_shape == output_shape and RepFlag:
            Linear = RepVGGLinearBlock1d
            Linear_kwargs = {
                "in_features": get_matrix_elem_num(input_shape),
                "out_features": get_matrix_elem_num(output_shape),
                "out_channels": output_shape[0],
                "bias": bias,
                "flatten_input": self.flatten_input,
                "domains": self.MultiBN_domains,
            }
        else:
            Linear = linear_reshape
            Linear_kwargs = {
                "in_features": get_matrix_elem_num(input_shape),
                "out_features": get_matrix_elem_num(output_shape),
                "out_channels": output_shape[0],
                "bias": bias,
                "flatten_input": self.flatten_input,
            }

        if self.feedback_qkv_from_ar:
            self.set_ar_qkv_up(neuron_kwargs, initer, bias=bias)
        elif self.uses_spike_query:
            self.set_qkv_up(Linear, Linear_kwargs, neuron_kwargs, initer)
        else:
            self.set_kv_up(Linear, Linear_kwargs, neuron_kwargs, initer)

        # feedback query 仍从环境图编码到与 K/V 相同的输出形状。
        if self.feedback_depth == 1:
            FeedbackLinear = RepConv2dToLinear
            FeedbackLinear_kwargs = {
                "in_channels": self.feedback_shape[0],
                "out_features": self.output_shape[0] * self.output_shape[1],
                "intermediate_channels": 4,
                "kernel_size": feedback_kernel[0],
                "img_size": self.feedback_shape[1:],
                "stride": feedback_stride[0],
                "bias": bias,
                "padding": feedback_padding,
            }
            self.set_feedback_q_up(
                FeedbackLinear,
                FeedbackLinear_kwargs,
                neuron_kwargs,
                initer,
            )
        else:
            feedback_q_module = nn.Sequential()
            current_output_shape = self.feedback_shape
            current_channels = self.feedback_shape[0]
            feedback_neuron_kwargs = dict(neuron_kwargs)
            for depth_i in range(self.feedback_depth - 1):
                FeedbackConv = RepVGGplusBlock2dV2
                FeedbackConv_kwargs = {
                    "in_channels": current_channels,
                    "out_channels": current_channels,
                    "kernel_size": feedback_kernel[depth_i],
                    "stride": feedback_stride[depth_i],
                    "dilation": 1,
                    "groups": 1,
                    "bias": bias,
                    "padding_mode": "zeros",
                    "out_groups": 1,
                    "domains": self.MultiBN_domains,
                }
                current_output_shape = qkv_Conv_Linear.get_output_shape_2d(
                    feedback_kernel[depth_i],
                    current_channels,
                    current_output_shape,
                    feedback_stride[depth_i],
                )
                feedback_neuron_kwargs["shape"] = current_output_shape
                feedback_q_module.append(
                    basic_Module(
                        FeedbackConv,
                        FeedbackConv_kwargs,
                        feedback_neuron_kwargs,
                        "feedback" + str(depth_i),
                        initer,
                    )
                )

            FeedbackLinear = RepVGGLinearBlock1d
            FeedbackLinear_kwargs = {
                "in_features": get_matrix_elem_num(current_output_shape),
                "out_features": get_matrix_elem_num(output_shape),
                "out_channels": output_shape[0],
                "bias": bias,
                "flatten_input": self.flatten_input,
                "domains": self.MultiBN_domains,
            }
            feedback_neuron_kwargs["shape"] = output_shape
            feedback_q_module.append(
                basic_Module(
                    FeedbackLinear,
                    FeedbackLinear_kwargs,
                    feedback_neuron_kwargs,
                    "feedback_last",
                    initer,
                )
            )
            self._set_feedback_query_module(feedback_q_module)


class qkv_Conv_Linear(qkv_Module):
    def __init__(self,
                 input_shape,  # (input_channels, input_length))
                 output_shape,  # (output_channels, output_length) or output_channels
                 kernel_size,
                 neuron_kwargs,
                 bias=False,
                 dilation=1, groups=1,
                 out_groups=1,  # outputgroup仅针对输出分组
                 padding_mode='zeros',
                 flatten_input=False,
                 initer=None,
                 RepFlag=True,
                 # RepFlag=False,
                 propagate_gradients=True,
                 MultiBN_domains=None,
                 feedback_shape=(1, 400, 400),
                 feedback_kernel=[7],
                 feedback_stride=[2],
                 feedback_padding=0,
                 feedback_depth=1,
                 feedback_query_fusion="env_only",
                 feedback_query_fusion_alpha_init=0.0,
                 feedback_query_fusion_alpha_trainable=True,
                 feedback_mlp_from_q_env_only=False,
                 feedback_qkv_from_ar=False,
                 ):
        self.input_shape = input_shape
        self.feedback_depth = feedback_depth
        if isinstance(output_shape, tuple):
            # output_shape=(output_channels, output_length)
            self.check_output_shape(output_shape, kernel_size, output_shape[0], input_shape)
            self.output_shape = output_shape
        else:
            # output_shape=output_channels
            self.output_shape = self.get_output_shape(kernel_size, output_shape, input_shape)
        neuron_kwargs = {
            **neuron_kwargs,
            "shape": self.output_shape,
            # "linear_features": get_matrix_elem_num(self.output_shape)
        }

        super().__init__(
            neuron_kwargs=neuron_kwargs,
            flatten_input=flatten_input,
            initer=initer,
            propagate_gradients=propagate_gradients,
            MultiBN_domains=MultiBN_domains,
            feedback_shape=feedback_shape,
            feedback_query_fusion=feedback_query_fusion,
            feedback_query_fusion_alpha_init=feedback_query_fusion_alpha_init,
            feedback_query_fusion_alpha_trainable=feedback_query_fusion_alpha_trainable,
            feedback_mlp_from_q_env_only=feedback_mlp_from_q_env_only,
            feedback_qkv_from_ar=feedback_qkv_from_ar,
        )

        con_class = []
        con_kwargs = []
        if RepFlag:
            Conv = RepVGGplusBlock1dV2
            Conv_kwargs = {
                "in_channels": self.input_shape[0],
                "out_channels": self.output_shape[0],
                "kernel_size": kernel_size,
                "dilation": dilation,
                "groups": groups,
                "bias": bias,
                "padding_mode": padding_mode,
                "out_groups": out_groups,
                "domains": self.MultiBN_domains,
            }
        else:
            Conv = nn.Conv1d
            Conv_kwargs = {
                "in_channels": self.input_shape[0],
                "out_channels": self.output_shape[0],
                "kernel_size": kernel_size,
                "dilation": dilation,
                "groups": groups,
                "bias": bias,
                "padding_mode": padding_mode,
            }
        con_class.append(Conv)
        con_kwargs.append(Conv_kwargs)

        if RepFlag:
            Linear = RepVGGLinearBlock1d
            Linear_kwargs = {
                "in_features": get_matrix_elem_num(input_shape),
                "out_features": get_matrix_elem_num(output_shape),
                "out_channels": output_shape[0],
                "bias": bias,
                "flatten_input": True,
                "identity": False,
                "domains": self.MultiBN_domains,
            }
        else:
            Linear = linear_reshape
            Linear_kwargs = {
                "in_features": get_matrix_elem_num(input_shape),
                "out_features": get_matrix_elem_num(output_shape),
                "out_channels": output_shape[0],
                "bias": bias,
                "flatten_input": True,
                "identity": False,
            }
        con_class.append(Linear)
        con_kwargs.append(Linear_kwargs)
        if self.feedback_qkv_from_ar:
            self.set_ar_qkv_up(neuron_kwargs, initer, bias=bias)
        elif self.uses_spike_query:
            self.set_qkv_up(con_class, con_kwargs, neuron_kwargs, initer)
        else:
            self.set_kv_up(con_class, con_kwargs, neuron_kwargs, initer)

        # for feedback q
        if self.feedback_depth == 1:
            con_class = []
            con_kwargs = []
            neuron_kwargs_feedback = []

            Conv = RepConv2dToLinear
            Conv_kwargs = {
                "in_channels": self.feedback_shape[0],
                "out_features": self.output_shape[0] * self.output_shape[1],
                "intermediate_channels": 4,
                "kernel_size": feedback_kernel[0],
                "img_size": self.feedback_shape[1:],
                "stride": feedback_stride[0],
                "bias": bias,
                "padding": feedback_padding,
            }
            con_class.append(Conv)
            con_kwargs.append(Conv_kwargs)
            neuron_kwargs_feedback.append(neuron_kwargs)

            self.set_feedback_q_up(Conv, Conv_kwargs, neuron_kwargs, initer)
        else:
            feedback_q_module = nn.Sequential()
            current_output_shape = self.feedback_shape
            current_channels = self.feedback_shape[0]
            for depth_i in range(self.feedback_depth - 1):
                con_class = []
                con_kwargs = []
                neuron_kwargs_feedback = []

                Conv = RepVGGplusBlock2dV2
                Conv_kwargs = {
                    "in_channels": current_channels,
                    "out_channels": current_channels,
                    "kernel_size": feedback_kernel[depth_i],
                    "stride": feedback_stride[depth_i],
                    "dilation": dilation,
                    "groups": groups,
                    "bias": bias,
                    "padding_mode": padding_mode,
                    "out_groups": out_groups,
                    "domains": self.MultiBN_domains,
                }
                con_class.append(Conv)
                con_kwargs.append(Conv_kwargs)
                current_output_shape = self.get_output_shape_2d(
                    feedback_kernel[depth_i],
                    current_channels,
                    current_output_shape,
                    feedback_stride[depth_i],
                )
                neuron_kwargs["shape"] = current_output_shape
                feedback_q_module.append(
                    basic_Module(
                        con_class,
                        con_kwargs,
                        neuron_kwargs,
                        "feedback" + str(depth_i),
                        initer))

            # last layer
            Linear = RepVGGLinearBlock1d
            Linear_kwargs = {
                "in_features": get_matrix_elem_num(current_output_shape),
                "out_features": get_matrix_elem_num(output_shape),
                "out_channels": output_shape[0],
                "bias": bias,
                "flatten_input": self.flatten_input,
                "domains": self.MultiBN_domains,
            }
            current_output_shape = output_shape
            neuron_kwargs["shape"] = output_shape
            feedback_q_module.append(basic_Module(Linear, Linear_kwargs, neuron_kwargs, "feedback_last", initer))
            self._set_feedback_query_module(feedback_q_module)

    def _fold_conv_linear_basic_module(self, module, module_name, basis_chunk_size=256):
        """将 basic_Module 内并行的 Conv1d + Linear 精确折叠为单个 Linear。

        两条连接在进入 LIF 前仅做仿射变换并相加，因此可以把卷积展开为
        稀疏全连接矩阵，再与全局 Linear 的权重和偏置相加。这里通过分块
        单位基向量计算等效矩阵，能够自然覆盖 padding、groups 等卷积配置。
        """
        if not isinstance(module, basic_Module):
            return False
        if getattr(module, "conv_linear_folded", False):
            return False
        if len(module.cons) != 2:
            return False

        input_size = get_matrix_elem_num(self.input_shape)
        output_size = get_matrix_elem_num(self.output_shape)
        parameters = list(module.cons.parameters())
        if not parameters:
            raise ValueError(
                f"{module_name} Conv+Linear folding requires parameterized connections."
            )
        device = parameters[0].device
        dtype = parameters[0].dtype
        trainable = any(parameter.requires_grad for parameter in parameters)

        with torch.no_grad():
            zero = torch.zeros(
                1, *self.input_shape, device=device, dtype=dtype
            )
            equivalent_bias = sum(
                connection(zero).reshape(1, -1)
                for connection in module.cons
            ).squeeze(0)
            if equivalent_bias.numel() != output_size:
                raise ValueError(
                    f"{module_name} folded output size mismatch: "
                    f"got {equivalent_bias.numel()}, expected {output_size}."
                )

            equivalent_weight = torch.empty(
                output_size, input_size, device=device, dtype=dtype
            )
            for start in range(0, input_size, basis_chunk_size):
                end = min(start + basis_chunk_size, input_size)
                basis = torch.eye(
                    input_size, device=device, dtype=dtype
                )[start:end].reshape(end - start, *self.input_shape)
                basis_output = sum(
                    connection(basis).reshape(end - start, -1)
                    for connection in module.cons
                )
                equivalent_weight[:, start:end] = (
                    basis_output - equivalent_bias.unsqueeze(0)
                ).transpose(0, 1)

            equivalent = linear_reshape(
                in_features=input_size,
                out_features=output_size,
                out_channels=self.output_shape[0],
                bias=True,
                flatten_input=True,
            ).to(device=device, dtype=dtype)
            equivalent.weight.copy_(equivalent_weight)
            equivalent.bias.copy_(equivalent_bias)

        equivalent.requires_grad_(trainable)
        equivalent.name = f"con_{module_name}_folded"
        module.cons = nn.ModuleList([equivalent])
        module.conv_linear_folded = True
        return True

    def fold_conv_linear_branches(self):
        """折叠神经输入侧 Q/K/V 中的并行 Conv1d + Linear 分支。"""
        branch_names = ["module_k", "module_v"]
        if self.uses_spike_query or self.feedback_qkv_from_ar:
            branch_names.insert(0, "module_q")

        for branch_name in branch_names:
            branch = getattr(self, branch_name, None)
            self._fold_conv_linear_basic_module(
                branch,
                branch_name.removeprefix("module_"),
            )
        return self

    def rep(self):
        # 先完成各 RepConv/RepLinear 内部的 BN/多分支融合，再把并行的
        # Conv + 全局 Linear 进一步折叠为一个等效 Linear。
        super().rep()
        self.fold_conv_linear_branches()
        return self

    def check_output_shape(self, output_shape, kernel_size, out_channels, input_shape):
        assert output_shape == self.get_output_shape(kernel_size, out_channels, input_shape), \
            (f"output_shape not match, got {output_shape}, "
             f"expected {self.get_output_shape(kernel_size, out_channels, input_shape)}")

    @staticmethod
    def get_output_shape(kernel_size, out_channels, input_shape, stride=1):
        # assert kernel_size % 2 != 0, "kernel_size must be odd"
        # stride = 1
        padding = (kernel_size - 1) // 2  # make sure output length = input length

        assert isinstance(
            out_channels, int
        ), "Must provide nb_filters to calculate ConvLayer shape"

        def convlayer_size(nb_inputs, kernel_size, padding, stride):
            """
            Calculates output size of convolutional layer
            """
            res = ((np.array(nb_inputs) - kernel_size + 2 * padding) / stride) + 1
            return res

        shape = convlayer_size(
            nb_inputs=input_shape[1:],
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
        )
        shape_dim = len(input_shape) - 1
        if shape_dim == 1:
            shape = tuple([out_channels, int(shape[0])])
        else:
            shape = tuple([out_channels] + [int(i) for i in shape])

        return shape

    @staticmethod
    def get_output_shape_2d(kernel_size, out_channels, input_shape, stride=1):
        """
        计算 2D 卷积层的输出形状。
        支持输入 kernel_size 和 stride 为整数或元组 (h, w)。

        Args:
            kernel_size (int or tuple): 卷积核大小，如 3 或 (3, 3)
            out_channels (int): 输出通道数
            input_shape (tuple): 输入形状 (C, H, W)
            stride (int or tuple): 步长，如 1 或 (1, 2)

        Returns:
            tuple: (out_channels, H_out, W_out)
        """
        # 1. 解析输入形状 (C, H, W)
        if len(input_shape) == 2:
            input_shape = (1, input_shape[0], input_shape[1])
        assert len(input_shape) == 3, "2D input shape must be (C, H, W)"
        c_in, h_in, w_in = input_shape

        # 2. 统一处理 kernel_size 和 stride，使其转为 (h, w) 格式
        if isinstance(kernel_size, int):
            k_h = k_w = kernel_size
        else:
            k_h, k_w = kernel_size

        if isinstance(stride, int):
            s_h = s_w = stride
        else:
            s_h, s_w = stride

        # 3. 计算 Padding (对应 RepVGG 模块中的逻辑: padding = (k-1)//2)
        # 注意：这保证了 input 和 output 尺寸在 stride=1 时一致 (Same Padding 逻辑)
        pad_h = (k_h - 1) // 2
        pad_w = (k_w - 1) // 2

        # 4. 定义尺寸计算函数 (向下取整)
        # 公式: floor((Input - Kernel + 2*Padding) / Stride) + 1
        def get_dim(d_in, k, p, s):
            return int((d_in - k + 2 * p) / s) + 1

        h_out = get_dim(h_in, k_h, pad_h, s_h)
        w_out = get_dim(w_in, k_w, pad_w, s_w)

        return (out_channels, h_out, w_out)


class multihead_attention_op(nn.Module):
    def __init__(self, num_heads, scale=1, propagate_gradients=True, linearAttention=True, ):
        super(multihead_attention_op, self).__init__()
        self.num_heads = num_heads
        self.scale = scale
        self.propagate_gradients = propagate_gradients
        self.LinearAttention = linearAttention

    def forward(self, preact):
        if len(preact) == 3:
            preact_q = preact[0]
            preact_k = preact[1]
            preact_v = preact[2]

            assert preact_q.shape == preact_k.shape == preact_v.shape and len(preact) == 3, \
                "The shape of input group q, k, v must be the same."
            B, C, N = preact_q.shape

            if not self.propagate_gradients:
                preact_q = preact_q.detach()
                preact_k = preact_k.detach()
                preact_v = preact_v.detach()

            preact_q = (
                preact_q.transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )  # B, self.num_heads, N, C//self.num_heads
            preact_k = (
                preact_k.transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            preact_v = (
                preact_v.transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )

            if self.LinearAttention:
                x = preact_k.transpose(-2, -1) @ preact_v
                x = (preact_q @ x) * self.scale
            else:
                x = preact_q @ preact_k.transpose(-2, -1)
                x = (x @ preact_v) * self.scale
            out = x.transpose(2, 3).reshape(B, C, N).contiguous()
            return out
        elif len(preact) == 2:
            preact_k = preact[0]
            preact_v = preact[1]

            assert preact_k.shape == preact_v.shape and len(preact) == 2, \
                "The shape of input group q, k, v must be the same."
            B, C, N = preact_k.shape

            preact_k = (
                preact_k.transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            preact_v = (
                preact_v.transpose(-1, -2)
                .reshape(B, N, self.num_heads, C // self.num_heads)
                .permute(0, 2, 1, 3)
                .contiguous()
            )
            x = preact_v * preact_k
            out = x.reshape(B, C, N)
            return out


class multihead_attention_module(nn.Module):
    def __init__(self, input_shape, neuron_kwargs, num_heads,
                 scale=1,
                 propagate_gradients=True,
                 linearAttention=True,
                 RepFlag=True,
                 bias=False,
                 flatten_input=True,
                 MultiBN_domains=None,
                 initer=None,
                 ):
        super().__init__()
        self.input_shape = input_shape
        self.batch_size = neuron_kwargs["batch_size"]
        self.flatten_input = flatten_input

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

        self.con_attention = multihead_attention_op(num_heads, scale, propagate_gradients, linearAttention)

        neuron_kwargs = {
            **neuron_kwargs,
            "shape": input_shape,
            # "linear_features": get_matrix_elem_num(self.input_shape)
        }

        if RepFlag:
            Linear = RepVGGLinearBlock1d
            Linear_kwargs = {
                "in_features": get_matrix_elem_num(input_shape),
                "out_features": get_matrix_elem_num(input_shape),
                "out_channels": input_shape[0],
                "bias": bias,
                "flatten_input": self.flatten_input,
                "identity": False,
                "domains": self.MultiBN_domains,
            }
        else:
            Linear = linear_reshape
            Linear_kwargs = {
                "in_features": get_matrix_elem_num(input_shape),
                "out_features": get_matrix_elem_num(input_shape),
                "out_channels": input_shape[0],
                "bias": bias,
                "flatten_input": self.flatten_input,
                "identity": False,
            }
        self.fc_recurrent_attention = Linear(**Linear_kwargs)

        self.lif_attention = CustomSynaptic(
            **neuron_kwargs
        )

        # initialize hidden weights
        if initer is not None:
            initer.initialize((self.lif_attention, self.fc_recurrent_attention))

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size

        self.out = None

        self.lif_attention.reset_neuron_state(self.batch_size, neuro_state_reset)

    def forward(self, qkv):

        preact = self.con_attention(qkv)
        if self.out is None:
            self.out = torch.zeros(self.batch_size, *self.input_shape, device=preact.device)
        recurrent_out = self.fc_recurrent_attention(self.out)
        preact = preact + recurrent_out
        self.out = self.lif_attention(preact)

        return self.out

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)
                for module in self.modules():
                    if hasattr(module, 'add_domain') and isinstance(module, MultiBatchNorm):
                        module.add_domain(domain)
            else:
                for module in self.modules():
                    if hasattr(module, 'set_domain') and isinstance(module, MultiBatchNorm):
                        module.set_domain(domain)
        else:
            raise NotImplementedError

    def rep(self):
        for module in self.modules():
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()


class mlp_module(nn.Module):
    def __init__(self, input_shapes, neuron_kwargs, mlp_shape,
                 flatten_input=True,
                 propagate_gradients=True,
                 initer=None,
                 RepFlag=True,
                 bias=False,
                 MultiBN_domains=None,
                 Module_Name=None,
                 feedback_kwargs=None,
                 neuron_class=CustomSynaptic,
                 ):
        super().__init__()
        self.flatten_input = flatten_input
        self.propagate_gradients = propagate_gradients
        self.batch_size = neuron_kwargs["batch_size"]
        self.Module_Name = Module_Name
        self.feedback_kwargs = feedback_kwargs

        if isinstance(mlp_shape, numbers.Integral):
            self.mlp_shape = (int(mlp_shape),)
        elif isinstance(mlp_shape, torch.Size):
            self.mlp_shape = tuple(mlp_shape)
        elif isinstance(mlp_shape, (list, tuple)):
            self.mlp_shape = tuple(mlp_shape)
        else:
            raise TypeError(f"mlp_shape 类型不受支持: {type(mlp_shape)}")

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

        if self.Module_Name is not None:
            assert isinstance(self.Module_Name, list) and len(Module_Name) == len(input_shapes), \
                "When Module_Name is provided, it must be a list with the same length as input_shapes."
            self.cons_mlp = nn.ModuleDict()
            if RepFlag:
                Linear = RepVGGLinearBlock1d
                for name, input_shape in zip(self.Module_Name, input_shapes):

                    if name == "feedback_shortcut" and feedback_kwargs is not None:
                        self.feedback_shape = feedback_kwargs["feedback_shape"]
                        self.feedback_kernel = feedback_kwargs["feedback_kernel"][0]
                        self.feedback_stride = feedback_kwargs["feedback_stride"][0]
                        self.feedback_padding = feedback_kwargs["feedback_padding"]

                        self.feedback_pool_before = nn.MaxPool2d(kernel_size=4, stride=4)
                        self.feedback_shape = calculate_simple_pool(
                            self.feedback_shape[0], self.feedback_shape[1], self.feedback_shape[2],
                            kernel=self.feedback_pool_before.kernel_size,
                            stride=self.feedback_pool_before.stride, )

                        Conv = RepConv2dToLinear
                        Conv_kwargs = {
                            "in_channels": self.feedback_shape[0],
                            "out_features": get_matrix_elem_num(self.mlp_shape),
                            "intermediate_channels": 4,
                            "kernel_size": self.feedback_kernel,
                            "img_size": self.feedback_shape[1:],
                            "stride": self.feedback_stride,
                            "bias": bias,
                            "padding": self.feedback_padding,
                        }
                        con_mlp = nn.Sequential(
                            self.feedback_pool_before,
                            Conv(**Conv_kwargs),
                        )
                        self.cons_mlp[name] = con_mlp

                    else:
                        Linear_kwargs = {
                            "in_features": get_matrix_elem_num(input_shape),
                            "out_features": get_matrix_elem_num(self.mlp_shape),
                            "out_channels": self.mlp_shape[0],
                            "bias": bias,
                            "flatten_input": self.flatten_input,
                            "identity": False,
                            "domains": self.MultiBN_domains,
                        }
                        con_mlp = Linear(**Linear_kwargs)
                        self.cons_mlp[name] = con_mlp

                Linear_kwargs = {
                    "in_features": get_matrix_elem_num(self.mlp_shape),
                    "out_features": get_matrix_elem_num(self.mlp_shape),
                    "out_channels": self.mlp_shape[0],
                    "bias": bias,
                    "flatten_input": self.flatten_input,
                    "identity": False,
                    "domains": self.MultiBN_domains,
                }
                self.fc_recurrent_mlp = Linear(**Linear_kwargs)


            else:
                Linear = linear_reshape
                for name, input_shape in zip(self.Module_Name, input_shapes):
                    Linear_kwargs = {
                        "in_features": get_matrix_elem_num(input_shape),
                        "out_features": get_matrix_elem_num(self.mlp_shape),
                        "out_channels": self.mlp_shape[0],
                        "bias": bias,
                        "flatten_input": self.flatten_input,
                        "identity": False,
                    }
                    con_mlp = Linear(**Linear_kwargs)
                    self.cons_mlp[name] = con_mlp

                Linear_kwargs = {
                    "in_features": get_matrix_elem_num(self.mlp_shape),
                    "out_features": get_matrix_elem_num(self.mlp_shape),
                    "out_channels": self.mlp_shape[0],
                    "bias": bias,
                    "flatten_input": self.flatten_input,
                    "identity": False,
                }
                self.fc_recurrent_mlp = Linear(**Linear_kwargs)
        else:
            self.cons_mlp = nn.ModuleList()
            if RepFlag:
                Linear = RepVGGLinearBlock1d
                for input_shape in input_shapes:
                    Linear_kwargs = {
                        "in_features": get_matrix_elem_num(input_shape),
                        "out_features": get_matrix_elem_num(self.mlp_shape),
                        "out_channels": self.mlp_shape[0],
                        "bias": bias,
                        "flatten_input": self.flatten_input,
                        "identity": False,
                        "domains": self.MultiBN_domains,
                    }
                    con_mlp = Linear(**Linear_kwargs)
                    self.cons_mlp.append(con_mlp)

                Linear_kwargs = {
                    "in_features": get_matrix_elem_num(self.mlp_shape),
                    "out_features": get_matrix_elem_num(self.mlp_shape),
                    "out_channels": self.mlp_shape[0],
                    "bias": bias,
                    "flatten_input": self.flatten_input,
                    "identity": False,
                    "domains": self.MultiBN_domains,
                }
                self.fc_recurrent_mlp = Linear(**Linear_kwargs)


            else:
                Linear = linear_reshape
                for input_shape in input_shapes:
                    Linear_kwargs = {
                        "in_features": get_matrix_elem_num(input_shape),
                        "out_features": get_matrix_elem_num(self.mlp_shape),
                        "out_channels": self.mlp_shape[0],
                        "bias": bias,
                        "flatten_input": self.flatten_input,
                        "identity": False,
                    }
                    con_mlp = Linear(**Linear_kwargs)
                    self.cons_mlp.append(con_mlp)

                Linear_kwargs = {
                    "in_features": get_matrix_elem_num(self.mlp_shape),
                    "out_features": get_matrix_elem_num(self.mlp_shape),
                    "out_channels": self.mlp_shape[0],
                    "bias": bias,
                    "flatten_input": self.flatten_input,
                    "identity": False,
                }
                self.fc_recurrent_mlp = Linear(**Linear_kwargs)

        neuron_kwargs = {
            **neuron_kwargs,
            "shape": self.mlp_shape,
        }
        self.lif_mlp = neuron_class(
            **neuron_kwargs
        )

        # initialize hidden weights
        if initer is not None:
            if isinstance(self.cons_mlp, nn.ModuleDict):
                for name in self.cons_mlp.keys():
                    if isinstance(self.cons_mlp[name], nn.Sequential):
                        initer.initialize((self.lif_mlp, self.cons_mlp[name][-1]))
                    else:
                        initer.initialize((self.lif_mlp, self.cons_mlp[name]))
            else:
                for con_mlp in self.cons_mlp:
                    initer.initialize((self.lif_mlp, con_mlp))

    def forward(self, inps: list):
        for x in inps:
            if not self.propagate_gradients:
                x = x.detach()
            if self.flatten_input:
                shp = x.shape
                x = x.reshape(shp[:1] + (-1,))

        preact = []
        if isinstance(self.cons_mlp, nn.ModuleList):
            for con_mlp, x in zip(self.cons_mlp, inps):
                preact.append(con_mlp(x))
            if self.out is None:
                self.out = torch.zeros(self.batch_size, *self.mlp_shape, device=preact[0].device)
            recurrent_out = self.fc_recurrent_mlp(self.out)
            preact = sum(preact) + recurrent_out
        else:
            for name, x in zip(self.cons_mlp.keys(), inps):
                preact.append(self.cons_mlp[name](x))
            if self.out is None:
                self.out = torch.zeros(self.batch_size, *self.mlp_shape, device=preact[0].device)
            recurrent_out = self.fc_recurrent_mlp(self.out)
            preact = sum(preact) + recurrent_out

        self.out = self.lif_mlp(preact)

        return self.out

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size

        self.out = None
        self.lif_mlp.reset_neuron_state(self.batch_size, neuro_state_reset)

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)
                for module in self.modules():
                    if hasattr(module, 'add_domain') and isinstance(module, MultiBatchNorm):
                        module.add_domain(domain)
            else:
                for module in self.modules():
                    if hasattr(module, 'set_domain') and isinstance(module, MultiBatchNorm):
                        module.set_domain(domain)
        else:
            raise NotImplementedError

    def rep(self):
        for module in self.modules():
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()


class readout_module(nn.Module):
    def __init__(
            self,
            in_features,
            nb_readout_heads: int,
            output_size: int,
            tau_mem_readouts,
            tau_syn_readouts,
            surrogate,
            dt: float,
            readout_init=None,
            stork_like: bool = True,
    ):
        super().__init__()
        assert in_features is not None, "in_features 不能为空"
        self.nb_readout_heads = nb_readout_heads
        self.output_size = output_size

        self.lif_readouts = nn.ModuleList()
        self.fc_outputs = nn.ModuleList()
        self.mem_readouts, self.syn_readouts = (
            [None] * self.nb_readout_heads,
            [None] * self.nb_readout_heads,
        )

        for i in range(self.nb_readout_heads):
            # con_ro = RepVGGLinearBlock1d(
            #     in_features,
            #     output_size,
            #     out_channels=output_size,
            #     bias=False,
            #     identity=False,
            # )
            con_ro = nn.Linear(
                in_features,
                output_size,
                bias=False,
            )
            self.fc_outputs.append(con_ro)

            lif_ro = CustomLI(
                time_step=dt,
                shape=self.output_size,
                tau_mem=tau_mem_readouts[i],
                tau_syn=tau_syn_readouts[i],
                spike_grad=surrogate,
                reset_mechanism="zero",
                stork_like=stork_like,
                init_hidden=True,
                initial_state={
                    "spk": 0,
                    "syn": 0,
                    "mem": -1e-2,
                }
            )
            self.lif_readouts.append(lif_ro)

            if readout_init is not None:
                readout_init.initialize((lif_ro, con_ro))

    def forward(self, x):

        batch_size = x.shape[0]
        # Readout layers
        self.mem_readouts = []

        new_output = x.new_zeros((batch_size, self.output_size))

        for i in range(self.nb_readout_heads):
            inp_readout = self.fc_outputs[i](x)

            new_mem_out = self.lif_readouts[i](inp_readout)

            self.mem_readouts.append(new_mem_out)

            new_output += new_mem_out

        new_output = new_output / self.nb_readout_heads

        return new_output

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size

        for i in range(self.nb_readout_heads):
            self.mem_readouts[i] = None
            self.lif_readouts[i].reset_neuron_state(self.batch_size, neuro_state_reset)

    def rep(self):
        for module in self.modules():
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()


def calculate_simple_pool(channel, input_h, input_w, kernel=2, stride=2, padding=0):
    """
    快速计算池化输出尺寸

    参数:
        input_h: 输入高度
        input_w: 输入宽度
        kernel: 核大小
        stride: 步长
        padding: 填充

    返回:
        (output_h, output_w)
    """
    output_h = (input_h + 2 * padding - kernel) // stride + 1
    output_w = (input_w + 2 * padding - kernel) // stride + 1
    return channel, output_h, output_w


class __feedback_Encoder__(nn.Module):
    def __init__(self):
        super().__init__()


class Trial_map_AE(nn.Module):
    def __init__(
            self,
            # neuron
            tau_mem_hidden,
            tau_syn_hidden,
            tau_mem_readouts,
            tau_syn_readouts,
            # hidden layer:　qkv
            qkv_shape,
            qkv_kernel_size,
            # hidden layer: attention
            attention_heads=4,
            # hidden layer: mlp
            mlp_shape=4,
            # other
            act_fn=None,
            SG_beta=20,
            dt=4e-3,
            dropout_p=0.0,
            device="cpu",
            neruon_regs=None,
            stork_like=True,
            hidden_init=None,
            readout_init=None,
            Attention_qkv="conv_linear",
            batch_size=800,
            MultiBN_domains=None,
            predict_value="velocity",
            kvOnly=False,
            qkv_mix=False,
            record_inp_pred=False,
            feedback_shape=(400, 400),
            feedback_max_epoch_ratio=0.75,
            feedback_teacher_forcing_ratio_start=0.8,
            feedback_teacher_forcing_ratio_end=0,
            feedback_teacher_forcing_max_epochs=800,
            feedback_dataWapper=None,
            feedback_deploy=False,
            feedback_multi_channel_map=False,
    ):
        super().__init__()

        self.device = device

        # input layer
        self.record_inp_pred = record_inp_pred
        # hidden layer:　qkv
        self.qkv_shape = qkv_shape
        self.qkv_kernel_size = qkv_kernel_size
        self.kvOnly = kvOnly

        self.predict_value = predict_value
        self.dropout_p = dropout_p

        # other
        self.stork_like = stork_like
        self.time_step = dt
        self.attention_qkv = Attention_qkv
        self.qkv_mix = qkv_mix

        # feedback
        self.current_epoch = 0
        self.feedback_max_epoch_ratio = feedback_max_epoch_ratio
        self.feedback_teacher_forcing_ratio_start = feedback_teacher_forcing_ratio_start
        self.feedback_teacher_forcing_ratio_end = feedback_teacher_forcing_ratio_end
        self.feedback_teacher_forcing_max_epochs = feedback_teacher_forcing_max_epochs
        self.feedback_dataWapper = feedback_dataWapper
        self.feedback_deploy = feedback_deploy
        self.feedback_multi_channel_map = feedback_multi_channel_map
        if self.feedback_multi_channel_map:
            self.feedback_shape = (3, feedback_shape[0], feedback_shape[1])
        else:
            self.feedback_shape = (1, feedback_shape[0], feedback_shape[1])

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

        # Surrogate gradient
        if act_fn is None:
            self.surrogate = surrogate.fast_sigmoid(slope=SG_beta)
        else:
            self.surrogate = act_fn

        # initializer
        if hidden_init is not None:
            self.hidden_init = hidden_init
        else:
            self.hidden_init = None

        ## Input Layer##
        if self.dropout_p:
            self.input_dropout = nn.Dropout(dropout_p)
        else:
            self.input_dropout = None

        ## Hidden Layer##
        ''''''
        hidden_neuron_kwargs = {
            "time_step": dt,
            # "shape": hidden_size,
            "tau_mem": tau_mem_hidden,
            "tau_syn": tau_syn_hidden,
            "threshold": 1,
            "spike_grad": self.surrogate,
            "reset_mechanism": "zero",
            "regs": neruon_regs,
            "stork_like": stork_like,
            "init_hidden": True,
            "batch_size": batch_size,
            "dropout_p": dropout_p,
        }

        self.encoder = feedback_Encoder(
            neuron_kwargs=hidden_neuron_kwargs,
            initer=self.hidden_init,
            output_shape=qkv_shape,
            kernel_size=qkv_kernel_size,
            MultiBN_domains=self.MultiBN_domains,
            feedback_shape=self.feedback_shape,
            feedback_kernel=7,
            feedback_stride=4,
            feedback_padding=0,
            feedback_deploy=self.feedback_deploy,
        )

        # --- Decoder (仅用于预训练，后续丢弃) ---
        self.decoder = nn.Sequential(
            # 假设 qkv_shape (latent dim) 展平后的总维度是 input_dim
            # 假设我们要先映射回 16通道 的 25x25 小图
            nn.Linear(get_matrix_elem_num(qkv_shape), 16 * 25 * 25),
            nn.ReLU(),
            nn.Unflatten(1, (16, 25, 25)),

            # 核心：上采样 + 卷积
            nn.Upsample(size=(100, 100), mode='nearest'),
            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),

            nn.Sigmoid()
        )

        print("total parameters:", count_parameters(self))
        self.reset(batch_size)

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size

        self.out = None
        self.current_epoch = 0

        self.encoder.reset(self.batch_size, neuro_state_reset)

        # Init recording lists
        if self.record_inp_pred:
            self.inp_rec = []
            self.pred = []
        self.inp = None
        self.out = None

    # def forward(self, x):
    #     # x["barrier_pos"]: [Batch, Time, ...]
    #     # x["target_pos"]:  [Batch, Time, ...]
    #
    #     batch_size = x["barrier_pos"].shape[0]
    #     time_steps = x["barrier_pos"].shape[1]
    #
    #     # -----------------------------------------------------------
    #     # 修改点 3: 移除时间循环，并行生成地图
    #     # -----------------------------------------------------------
    #
    #     # 1. 将 Batch 和 Time 维度展平 (Flatten)
    #     # 变成一个超级大的 Batch: [Batch * Time, ...]
    #     flat_barrier = x["barrier_pos"].reshape(-1, x["barrier_pos"].shape[-1])
    #     flat_target = x["target_pos"].reshape(-1, x["target_pos"].shape[-1])
    #     flat_cursor_pos = x["ground_truth"].reshape(-1, x["ground_truth"].shape[-1])
    #
    #     # 2. 并行生成所有时刻的地图
    #     # 你的 feedback_dataWapper 需要支持一次性生成 N 张图
    #     # 输出: [Batch * Time, 1, 100, 100]
    #     # 注意：这里我们不需要 Teacher Forcing 的逻辑，因为 AE 的任务是 "Reconstruction"
    #     # 只要给它一张图，看它能不能还原即可。直接用 GT 生成图是最稳的。
    #     flat_maps = self.feedback_dataWapper.get_trial_map(flat_barrier, flat_target)
    #     flat_maps = self.feedback_dataWapper.update_position(flat_maps, flat_cursor_pos)
    #
    #     # 3. 前向传播 (一次性跑完所有数据)
    #     # Encoder 输出: [Batch * Time, Latent_Dim]
    #     # 注意：这里需要确保 encoder 里的 basic_Module 不会尝试做状态累积 (reset state)
    #     # 或者因为我们要提取静态特征，所以把 temporal dimension 视为 1 也没问题
    #     latent = self.encoder(flat_maps)
    #
    #     # Decoder 输出: [Batch * Time, 1, 100, 100]
    #     recon_maps = self.decoder(latent)
    #
    #     # 4. 如果需要，可以 Reshape 回去 (但在计算 Loss 时其实不需要)
    #     # recon_maps = recon_maps.reshape(batch_size, time_steps, 1, 100, 100)
    #
    #     # 为了配合 Dataset 的 target (即输入本身)，直接返回 flatten 的结果最方便
    #     # Loss = MSE(recon_maps, flat_maps)
    #
    #     return recon_maps

    def single_forward(self, x):

        if self.dropout_p:
            inp = self.input_dropout(x["feedback"])
        else:
            inp = x["feedback"]
        self.inp = inp

        x_qkv, gt = self.encoder(self.inp)
        x_qkv_flat = x_qkv.reshape(x_qkv.shape[0], -1)

        self.out = self.decoder(x_qkv_flat)

        return self.out, gt

    def forward(self, x):

        batch_size = x["spikes"].shape[0]
        t_step = x["spikes"].shape[1]
        # 优先检测输入数据是否已在 GPU (DataParallel 场景)，若全在 CPU 则跟随模型参数 (Evaluate 场景)
        device = None
        for v in x.values():
            if torch.is_tensor(v) and v.device.type != 'cpu':
                device = v.device
                break

        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        for key in x:
            if torch.is_tensor(x[key]):
                x[key] = x[key].to(device)
        self.device = device
        pos_mean = x.get("pos_mean", None)
        pos_std = x.get("pos_std", None)
        pos_shift = x.get("pos_shift", None)

        self.reset(batch_size)

        # here x is expected to be shape (batch_size, time_steps, input_dim)
        predictions = []
        ground_truth = []

        if batch_size != 1:
            last_trial_map = self.feedback_dataWapper.get_trial_map(
                x["barrier_pos"][:, -1],
                x["target_pos"][:, -1],
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )

        for time_step in range(t_step):

            if time_step == 0:
                trial_map = self.feedback_dataWapper.get_trial_map(
                    x["barrier_pos"][:, time_step],
                    x["target_pos"][:, time_step],
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    pos_shift=pos_shift,
                )
            else:
                env_change_indices, trial_boundary_indices = resolve_trial_reset_indices(x, time_step)
                if len(env_change_indices) > 0 or len(trial_boundary_indices) > 0:
                    # env_change_indices 驱动环境编码更新（旧语义）；trial_boundary_indices 驱动神经/预测重置。
                    mismatch_indices = env_change_indices

                    if batch_size != 1:
                        trial_map[mismatch_indices] = last_trial_map[mismatch_indices]
                    else:
                        new_trial_map = self.feedback_dataWapper.get_trial_map(
                            x["barrier_pos"][:, time_step],
                            x["target_pos"][:, time_step],
                            pos_mean=pos_mean,
                            pos_std=pos_std,
                            pos_shift=pos_shift,
                        )
                        trial_map[mismatch_indices] = new_trial_map[mismatch_indices]

            current_pos = self.get_current_pos(x, time_step)

            trial_map = self.feedback_dataWapper.update_position(
                trial_map,
                current_pos,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )
            current_feedback = trial_map.detach()
            x_t = {"feedback": current_feedback}

            pred, ground = self.single_forward(x_t)
            predictions.append(pred)
            ground_truth.append(ground)

        predictions = torch.stack(predictions, dim=1)
        predictions = predictions.view(batch_size, t_step, *predictions.shape[3:])
        ground_truth = torch.stack(ground_truth, dim=1)
        ground_truth = ground_truth.view(batch_size, t_step, *ground_truth.shape[3:])

        out = {}
        out["decoder_map"] = predictions
        out["gt_map"] = ground_truth

        return out

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)

            self.qkv_module.Multi_BN_switch(domain)
            self.attention_module.Multi_BN_switch(domain)
            self.mlp_module.Multi_BN_switch(domain)
        else:
            raise NotImplementedError

    def rep(self):
        self.qkv_module.rep()
        self.attention_module.rep()
        self.mlp_module.rep()
        print("Rep Done")

        return self

    def get_current_pos(self, x, time_step):
        # Scheduled Sampling 决策
        # 决定下一个时间步的 feedback 是来自真实数据
        current_pos = x["ground_truth"][:, time_step, :]
        return current_pos

    def to(self, *args, **kwargs):
        """Override nn.Module.to to同步self.device.

        Accepts the same signatures as nn.Module.to; after moving parameters,
        we record the target device so forward/initializers can reference it.
        """

        target_device = None
        if args:
            # Common patterns: to(device), to(dtype), to(device, dtype)
            for a in args:
                if isinstance(a, (torch.device, str)):
                    target_device = torch.device(a)
                    break
        if target_device is None and "device" in kwargs:
            target_device = torch.device(kwargs["device"])

        # Move module parameters/buffers
        super_result = super().to(*args, **kwargs)

        if target_device is None:
            # Fallback: infer from first parameter after move
            try:
                target_device = next(self.parameters()).device
            except StopIteration:
                target_device = torch.device("cpu")

        self.device = target_device
        return super_result

    # DataParallel.to 会调用子模块的 _apply；覆盖 _apply 以确保 self.device 同步
    def _apply(self, fn: callable, **kwargs):
        result = super()._apply(fn, **kwargs)
        try:
            # 更新当前设备到第一个参数所在位置
            self.device = next(self.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")
        return result

    def set_epoch(self, epoch=None, feedback_max_epoch_ratio=None):

        return


class feedback_Encoder(__feedback_Encoder__):
    def __init__(self,
                 output_shape,  # (output_channels, output_length) or output_channels
                 kernel_size,
                 neuron_kwargs,
                 bias=False,
                 flatten_input=False,
                 initer=None,
                 propagate_gradients=True,
                 MultiBN_domains=None,
                 feedback_shape=(1, 400, 400),
                 feedback_kernel=7,
                 feedback_stride=2,
                 feedback_padding=1,
                 feedback_deploy=False,
                 ):
        super().__init__()

        self.output_shape = output_shape

        neuron_kwargs = {
            **neuron_kwargs,
            "shape": self.output_shape,
            # "linear_features": get_matrix_elem_num(self.output_shape)
        }

        self.neuron_kwargs = neuron_kwargs
        self.initer = initer
        self.flatten_input = flatten_input
        self.propagate_gradients = propagate_gradients
        self.batch_size = neuron_kwargs["batch_size"]

        # self.feedback_pool_before = nn.MaxPool2d(kernel_size=2, stride=2)
        self.feedback_pool_before = nn.MaxPool2d(kernel_size=4, stride=4)
        self.feedback_shape = calculate_simple_pool(
            feedback_shape[0], feedback_shape[1], feedback_shape[2],
            kernel=self.feedback_pool_before.kernel_size,
            stride=self.feedback_pool_before.stride, )
        self.feedback_deploy = feedback_deploy

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

        # for feedback q
        con_class = []
        con_kwargs = []
        neuron_kwargs_feedback = []

        Conv = RepConv2dToLinear
        Conv_kwargs = {
            "in_channels": self.feedback_shape[0],
            "out_features": self.output_shape[0] * self.output_shape[1],
            "intermediate_channels": 4,
            "kernel_size": feedback_kernel,
            "img_size": self.feedback_shape[1:],
            "stride": feedback_stride,
            "bias": bias,
            "padding": feedback_padding,
        }
        con_class.append(Conv)
        con_kwargs.append(Conv_kwargs)
        neuron_kwargs_feedback.append(neuron_kwargs)

        self.encoder = basic_Module(Conv, Conv_kwargs, neuron_kwargs,
                                    "encoder", initer)

    def forward(self, x):
        gt = self.feedback_pool_before(x)
        x__ = self.encoder(gt)
        if self.feedback_deploy:
            return x__
        else:
            return self.encoder.neuron.syn, gt

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)
                for module in self.modules():
                    if hasattr(module, 'add_domain') and isinstance(module, MultiBatchNorm):
                        module.add_domain(domain)
            else:
                for module in self.modules():
                    if hasattr(module, 'set_domain') and isinstance(module, MultiBatchNorm):
                        module.set_domain(domain)
        else:
            raise NotImplementedError

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size
        self.encoder.reset(self.batch_size, neuro_state_reset)


def get_Trial_map_AE_V5(cfg, nb_inputs, data=None, stateFlag="fine-tune"):
    # Get the model configuration
    model_cfg = cfg.model
    logger.info("\n%s", describe_feedback_ae_training_mode(model_cfg))

    # Get the device
    device = cfg.device

    dtype = getattr(torch, cfg.dtype)

    act_fn = get_actfn(cfg)

    # Get nitializers
    # Compute mean firing rates for initializer 计算输入数据的平均发放率
    if data is not None:
        mean1, mean2 = compute_input_firing_rates(data, cfg, nb_inputs)
    else:
        mean1 = None

    hidden_init, readout_init = get_initializers(cfg, mean1, dtype)  # 根据配置和输入脉冲频率获取隐藏层和输出层的初始化器

    # Get regularizers
    neruon_regs = get_regularizers(cfg)

    # Get readouts param
    tau_syn_readouts = []
    tau_mem_readouts = []
    for key, d in model_cfg.readouts.items():
        # check if tau_syn and tau_mem are keys of d
        if "tau_syn" in d.keys():
            tau_syn_readouts.append(d["tau_syn"])
        else:
            tau_syn_readouts.append(model_cfg.tau_syn_readout)

        if "tau_mem" in d.keys():
            tau_mem_readouts.append(d["tau_mem"])
        else:
            tau_mem_readouts.append(model_cfg.tau_mem_readout)

    if cfg.model.multi_BN:
        MultiBN_domains = cfg.pretrain_monkeys
    else:
        MultiBN_domains = None

    feedback_dataWapper = MultiTaskDataWapper(
        data,
        mark_targetFlag=cfg.model.feedback_mark_target,
        multi_channel_map=cfg.model.feedback_multi_channel_map,
        normalize_ae_input_env=cfg.model.feedback_AE_Renderer_normalize_ae_input_env,
        feedback_velocity_history=getattr(cfg.model, "feedback_AE_velocity_aux", False),
    )

    # Build the snnTorch model
    torch_model = Trial_map_AE_V5(
        tau_mem_hidden=cfg.model.tau_mem,
        tau_syn_hidden=cfg.model.tau_syn,
        tau_mem_readouts=tau_mem_readouts,
        tau_syn_readouts=tau_syn_readouts,
        qkv_shape=(cfg.model.nb_Attention_embed[0], cfg.model.Attention_hidden_size[0]),
        qkv_kernel_size=cfg.model.Attention_kernel_size[0],
        attention_heads=cfg.model.nb_Attention_head[0],
        mlp_shape=cfg.model.MLP_size[0],
        act_fn=act_fn,
        SG_beta=cfg.training.SG_beta,
        dt=float(cfg.data.dt),
        dropout_p=cfg.model.dropout_p,
        device=device,
        neruon_regs=neruon_regs,
        hidden_init=hidden_init,
        readout_init=readout_init,
        Attention_qkv=cfg.model.Attention_qkv,
        batch_size=cfg.training.batchsize_pretrain if stateFlag == "pretrain"
        else cfg.training.batchsize_finetuning,
        MultiBN_domains=MultiBN_domains,
        predict_value=_feedback_predict_value_for_cfg(cfg),
        kvOnly=cfg.model.kvOnly,
        qkv_mix=cfg.model.Attention_qkv_mix,
        feedback_max_epoch_ratio=cfg.model.feedback_max_epoch_ratio,
        feedback_teacher_forcing_ratio_start=cfg.model.feedback_teacher_forcing_ratio_start,
        feedback_teacher_forcing_ratio_end=cfg.model.feedback_teacher_forcing_ratio_end,
        feedback_teacher_forcing_max_epochs=_resolve_feedback_teacher_forcing_max_epochs(cfg, stateFlag),
        feedback_dataWapper=feedback_dataWapper,
        feedback_multi_channel_map=cfg.model.feedback_multi_channel_map,
        feedback_seq_len=cfg.model.feedback_AE_Renderer_seq_len,
        feedback_intermediate_channels=getattr(
            cfg.model,
            "feedback_AE_RendererV5_hidden_size",
            cfg.model.feedback_intermediate_channels,
        ),
        feedback_trial_reset=cfg.model.feedback_trial_reset,
        feedback_AE_RendererV5_static_step=getattr(
            cfg.model, "feedback_AE_RendererV5_static_step", False
        ),
        feedback_AE_RendererV5_static_RLIF=getattr(
            cfg.model, "feedback_AE_RendererV5_static_RLIF", False
        ),
        feedback_AE_RendererV5_RLIF=getattr(cfg.model, "feedback_AE_RendererV5_RLIF", True),
        feedback_AE_RendererV5_dynamic_position_history_len=getattr(
            cfg.model,
            "feedback_AE_RendererV5_dynamic_position_history_len",
            False,
        ),
        feedback_Target_add=getattr(cfg.model, "feedback_Target_add", False),
        feedback_dynamic_map=cfg.model.dynamic_map,
        feedback_AE_match_gt_history_to_input=getattr(cfg.model, "feedback_AE_match_gt_history_to_input", False),
        feedback_AE_velocity_aux=getattr(cfg.model, "feedback_AE_velocity_aux", False),
        feedback_AE_velocity_aux_weight=getattr(cfg.model, "feedback_AE_velocity_aux_weight", 0.0),
        feedback_AE_velocity_aux_hidden=getattr(cfg.model, "feedback_AE_velocity_aux_hidden", 64),
        feedback_source_ablation=getattr(cfg.model, "feedback_source_ablation", "static_dynamic"),
    )

    return torch_model


class Trial_map_AE_V5(nn.Module):
    def __init__(
            self,
            # neuron
            tau_mem_hidden,
            tau_syn_hidden,
            tau_mem_readouts,
            tau_syn_readouts,
            # hidden layer:　qkv
            qkv_shape,
            qkv_kernel_size,
            # hidden layer: attention
            attention_heads=4,
            # hidden layer: mlp
            mlp_shape=4,
            # other
            act_fn=None,
            SG_beta=20,
            dt=4e-3,
            dropout_p=0.0,
            device="cpu",
            neruon_regs=None,
            stork_like=True,
            hidden_init=None,
            readout_init=None,
            Attention_qkv="conv_linear",
            batch_size=800,
            MultiBN_domains=None,
            predict_value="velocity",
            kvOnly=False,
            qkv_mix=False,
            record_inp_pred=False,
            feedback_shape=(400, 400),
            feedback_max_epoch_ratio=0.75,
            feedback_teacher_forcing_ratio_start=0.8,
            feedback_teacher_forcing_ratio_end=0,
            feedback_teacher_forcing_max_epochs=800,
            feedback_dataWapper=None,
            feedback_deploy=False,
            feedback_multi_channel_map=False,
            feedback_seq_len=36,
            feedback_intermediate_channels=128,
            feedback_trial_reset=False,
            feedback_AE_RendererV5_static_step=False,
            feedback_AE_RendererV5_static_RLIF=False,
            feedback_AE_RendererV5_RLIF=True,
            feedback_AE_RendererV5_dynamic_position_history_len=False,
            feedback_Target_add=False,
            feedback_dynamic_map=False,
            feedback_AE_match_gt_history_to_input=False,
            feedback_AE_velocity_aux=False,
            feedback_AE_velocity_aux_weight=0.0,
            feedback_AE_velocity_aux_hidden=64,
            feedback_source_ablation="static_dynamic",
    ):
        super().__init__()

        self.device = device

        # input layer
        self.record_inp_pred = record_inp_pred
        # hidden layer:　qkv
        self.qkv_shape = qkv_shape
        self.qkv_kernel_size = qkv_kernel_size
        self.kvOnly = kvOnly

        self.predict_value = predict_value
        self.dropout_p = dropout_p

        # other
        self.stork_like = stork_like
        self.time_step = dt
        self.attention_qkv = Attention_qkv
        self.qkv_mix = qkv_mix

        # feedback
        self.current_epoch = 0
        self.feedback_max_epoch_ratio = feedback_max_epoch_ratio
        self.feedback_teacher_forcing_ratio_start = feedback_teacher_forcing_ratio_start
        self.feedback_teacher_forcing_ratio_end = feedback_teacher_forcing_ratio_end
        self.feedback_teacher_forcing_max_epochs = feedback_teacher_forcing_max_epochs
        self.feedback_dataWapper = feedback_dataWapper
        self.feedback_deploy = feedback_deploy
        self.feedback_multi_channel_map = feedback_multi_channel_map
        if self.feedback_multi_channel_map:
            self.feedback_shape = (3, feedback_shape[0], feedback_shape[1])
        else:
            self.feedback_shape = (1, feedback_shape[0], feedback_shape[1])
        self.feedback_seq_len = feedback_seq_len
        self.feedback_pool_before = nn.MaxPool2d(kernel_size=4, stride=4)
        self.intermediate_channels = feedback_intermediate_channels
        self.feedback_trial_reset = feedback_trial_reset
        self.feedback_AE_RendererV5_static_step = feedback_AE_RendererV5_static_step
        self.feedback_AE_RendererV5_static_RLIF = feedback_AE_RendererV5_static_RLIF
        self.feedback_AE_RendererV5_RLIF = feedback_AE_RendererV5_RLIF
        self.feedback_AE_RendererV5_dynamic_position_history_len = (
            feedback_AE_RendererV5_dynamic_position_history_len
        )
        self.feedback_Target_add = feedback_Target_add
        self.feedback_dynamic_map = feedback_dynamic_map
        self.feedback_AE_match_gt_history_to_input = feedback_AE_match_gt_history_to_input
        self.feedback_AE_velocity_aux = bool(feedback_AE_velocity_aux)
        self.feedback_AE_velocity_aux_weight = float(feedback_AE_velocity_aux_weight)
        self.feedback_AE_velocity_aux_hidden = int(feedback_AE_velocity_aux_hidden)
        self.feedback_source_ablation = _normalize_feedback_source_ablation(feedback_source_ablation)

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

        # Surrogate gradient
        if act_fn is None:
            self.surrogate = surrogate.fast_sigmoid(slope=SG_beta)
        else:
            self.surrogate = act_fn

        # initializer
        if hidden_init is not None:
            self.hidden_init = hidden_init
        else:
            self.hidden_init = None

        ## Input Layer##
        if self.dropout_p:
            self.input_dropout = nn.Dropout(dropout_p)
        else:
            self.input_dropout = None

        ## Hidden Layer##
        hidden_neuron_kwargs = {
            "time_step": dt,
            "tau_mem": tau_mem_hidden,
            "tau_syn": tau_syn_hidden,
            "threshold": 1,
            "spike_grad": self.surrogate,
            "reset_mechanism": "zero",
            "regs": neruon_regs,
            "stork_like": stork_like,
            "init_hidden": True,
            "batch_size": batch_size,
            "dropout_p": dropout_p,
        }

        self.encoder = feedback_Encoder_V5(
            neuron_kwargs=hidden_neuron_kwargs,
            initer=self.hidden_init,
            output_shape=qkv_shape,
            kernel_size=qkv_kernel_size,
            MultiBN_domains=self.MultiBN_domains,
            feedback_seq_len=self.feedback_seq_len,
            feedback_deploy=self.feedback_deploy,
            feedback_intermediate_channels=self.intermediate_channels,
            feedback_AE_RendererV5_static_step=self.feedback_AE_RendererV5_static_step,
            feedback_AE_RendererV5_static_RLIF=self.feedback_AE_RendererV5_static_RLIF,
            feedback_AE_RendererV5_RLIF=self.feedback_AE_RendererV5_RLIF,
            feedback_AE_RendererV5_dynamic_position_history_len=(
                self.feedback_AE_RendererV5_dynamic_position_history_len
            ),
            feedback_dynamic_channels=4 if self.feedback_AE_velocity_aux else 2,
            feedback_source_ablation=self.feedback_source_ablation,
        )

        # --- Decoder (仅用于预训练，后续丢弃) ---
        self.decoder = nn.Sequential(
            nn.Linear(get_matrix_elem_num(qkv_shape), 16 * 25 * 25),
            nn.ReLU(),
            nn.Unflatten(1, (16, 25, 25)),
            nn.Upsample(size=(100, 100), mode='nearest'),
            nn.Conv2d(16, self.feedback_shape[0], kernel_size=3, stride=1, padding=1),

        )
        if self.feedback_AE_velocity_aux:
            latent_dim = get_matrix_elem_num(qkv_shape)
            self.velocity_history_decoder = nn.Sequential(
                nn.Linear(latent_dim, self.feedback_AE_velocity_aux_hidden),
                nn.ReLU(),
                nn.Linear(self.feedback_AE_velocity_aux_hidden, 2 * self.feedback_seq_len),
            )
        else:
            self.velocity_history_decoder = None

        print("total parameters:", count_parameters(self))
        self.reset(batch_size)

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size

        self.out = None
        self.current_epoch = 0

        self.encoder.reset(self.batch_size, neuro_state_reset)

        # Init recording lists
        if self.record_inp_pred:
            self.inp_rec = []
            self.pred = []
        self.inp = None
        self.out = None
        self.velocity_aux_current = None
        self._prev_cursor_pos = None
        self._prev_feedback_target_cursor_pos = None

    def _prepare_feedback_environment(
            self,
            barrier_pos,
            target_pos,
            pos_mean=None,
            pos_std=None,
            pos_shift=None,
    ):
        """用同一组合成目标构造 V5 静态输入与重建监督图。"""
        target_add = self.feedback_Target_add
        if isinstance(target_add, int) and target_add > 0:
            target_pos = self.feedback_dataWapper._add_synthetic_targets(
                barrier_pos,
                target_pos,
                target_add,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
            )

        trial_map = self.feedback_dataWapper.get_trial_map(
            barrier_pos,
            target_pos,
            target_add=False,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )
        trial_detail = self.feedback_dataWapper.prepare_AE_inputV4(
            barrier_pos,
            target_pos,
            target_add=False,
            pos_mean=pos_mean,
            pos_std=pos_std,
            pos_shift=pos_shift,
        )
        return trial_map, trial_detail

    def neuro_reset_between_trial(self, batch_indices=None):
        for module in self.modules():
            if hasattr(module, "reset_between_trial"):
                module.reset_between_trial(batch_indices)

    def single_forward(self, x):

        inp = x["feedback"]
        if self.dropout_p and torch.is_tensor(inp):
            inp = self.input_dropout(inp)
        self.inp = inp

        x_qkv = self.encoder(self.inp)
        x_qkv_flat = x_qkv.reshape(x_qkv.shape[0], -1)
        self.velocity_aux_current = None
        velocity_decoder = getattr(self, "velocity_history_decoder", None)
        if getattr(self, "feedback_AE_velocity_aux", False) and velocity_decoder is not None:
            velocity_history = velocity_decoder(x_qkv_flat)
            velocity_seq_len = int(getattr(self, "feedback_seq_len", inp["dynamic_detail"].shape[-1]))
            self.velocity_aux_current = velocity_history.reshape(
                x_qkv_flat.shape[0], 2, velocity_seq_len
            )

        # V5 trial-map decoder 的数值契约固定为 [0, 1]。将 Sigmoid
        # 放在 forward 中，避免 Sequential 构造或 checkpoint 版本差异绕过它。
        self.out = torch.sigmoid(self.decoder(x_qkv_flat))

        return self.out

    def forward(self, x):

        batch_size = x["spikes"].shape[0]
        t_step = x["spikes"].shape[1]
        # 优先检测输入数据是否已在 GPU (DataParallel 场景)，若全在 CPU 则跟随模型参数 (Evaluate 场景)
        device = None
        for v in x.values():
            if torch.is_tensor(v) and v.device.type != 'cpu':
                device = v.device
                break

        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        for key in x:
            if torch.is_tensor(x[key]):
                x[key] = x[key].to(device)

        self.device = device
        pos_mean = x.get("pos_mean", None)
        pos_std = x.get("pos_std", None)
        pos_shift = x.get("pos_shift", None)

        def _select_batch_stat(stat, batch_indices):
            if torch.is_tensor(stat) and stat.dim() > 0 and stat.shape[0] == batch_size:
                return stat[batch_indices]
            return stat

        self.reset(batch_size)

        predictions = []
        ground_truth = []
        velocity_predictions = []
        velocity_targets = []
        velocity_aux_enabled = bool(getattr(self, "feedback_AE_velocity_aux", False))
        if velocity_aux_enabled and "ground_truth_velocity" not in x:
            raise KeyError(
                "ground_truth_velocity is required when feedback_AE_velocity_aux=True"
            )
        static_context = None
        (
            env_change_indices_by_time,
            trial_boundary_indices_by_time,
        ) = precompute_trial_reset_indices(x)

        if not self.feedback_dynamic_map:
            if batch_size != 1:
                last_trial_map, last_trial_detail = self._prepare_feedback_environment(
                    x["barrier_pos"][:, -1],
                    x["target_pos"][:, -1],
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    pos_shift=pos_shift,
                )
        for time_step in range(t_step):

            if time_step == 0:
                trial_map, trial_detail = self._prepare_feedback_environment(
                    x["barrier_pos"][:, time_step],
                    x["target_pos"][:, time_step],
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    pos_shift=pos_shift,
                )
                static_context = self.encoder.encode_static_context(trial_detail)
                target_trial_map = trial_map.clone()
                target_static_map = trial_map.clone()
                target_dynamic_map = torch.zeros_like(trial_map)
                target_trial_detail = trial_detail.clone()
            else:
                env_change_indices = env_change_indices_by_time[time_step]
                trial_boundary_indices = trial_boundary_indices_by_time[time_step]
                if len(env_change_indices) > 0 or len(trial_boundary_indices) > 0:
                    # env_change_indices 驱动环境编码更新（旧语义）；trial_boundary_indices 驱动神经/预测重置。
                    mismatch_indices = env_change_indices

                    if self.feedback_trial_reset:
                        self.neuro_reset_between_trial(trial_boundary_indices)
                    if len(trial_boundary_indices) > 0:
                        target_dynamic_map[trial_boundary_indices] = 0

                    if self.feedback_dynamic_map:
                        if len(mismatch_indices) > 0:
                            triggered_barrier = x["barrier_pos"][mismatch_indices, time_step]
                            triggered_target = x["target_pos"][mismatch_indices, time_step]

                            new_trial_map, new_trial_detail = self._prepare_feedback_environment(
                                triggered_barrier,
                                triggered_target,
                                pos_mean=_select_batch_stat(pos_mean, mismatch_indices),
                                pos_std=_select_batch_stat(pos_std, mismatch_indices),
                                pos_shift=_select_batch_stat(pos_shift, mismatch_indices),
                            )
                            trial_map[mismatch_indices] = new_trial_map
                            target_trial_map[mismatch_indices] = new_trial_map
                            target_static_map[mismatch_indices] = new_trial_map
                            target_dynamic_map[mismatch_indices] = 0
                            trial_detail[mismatch_indices] = new_trial_detail
                            target_trial_detail[mismatch_indices] = new_trial_detail
                            static_context = static_context.clone()
                            static_context[mismatch_indices] = self.encoder.encode_static_context(new_trial_detail)
                    else:
                        if batch_size != 1:
                            trial_map[mismatch_indices] = last_trial_map[mismatch_indices]
                            trial_detail[mismatch_indices] = last_trial_detail[mismatch_indices]
                            target_trial_map[mismatch_indices] = last_trial_map[mismatch_indices]
                            target_static_map[mismatch_indices] = last_trial_map[mismatch_indices]
                            target_dynamic_map[mismatch_indices] = 0
                            target_trial_detail[mismatch_indices] = last_trial_detail[mismatch_indices]
                            static_context = static_context.clone()
                            static_context[mismatch_indices] = self.encoder.encode_static_context(
                                last_trial_detail[mismatch_indices]
                            )
                        else:
                            new_trial_map, new_trial_detail = self._prepare_feedback_environment(
                                x["barrier_pos"][:, time_step],
                                x["target_pos"][:, time_step],
                                pos_mean=pos_mean,
                                pos_std=pos_std,
                                pos_shift=pos_shift,
                            )
                            trial_map[mismatch_indices] = new_trial_map[mismatch_indices]
                            target_trial_map[mismatch_indices] = new_trial_map[mismatch_indices]
                            target_static_map[mismatch_indices] = new_trial_map[mismatch_indices]
                            target_dynamic_map[mismatch_indices] = 0
                            trial_detail[mismatch_indices] = new_trial_detail[mismatch_indices]
                            target_trial_detail[mismatch_indices] = new_trial_detail[mismatch_indices]
                            static_context = static_context.clone()
                            static_context[mismatch_indices] = self.encoder.encode_static_context(new_trial_detail)[mismatch_indices]

            current_pos = self.get_current_pos(x, time_step)
            current_velocity = self.get_current_velocity(x, time_step) if velocity_aux_enabled else None
            target_current_pos = self.get_feedback_target_pos(x, time_step)
            target_current_velocity = self.get_feedback_target_velocity(x, time_step) if velocity_aux_enabled else None

            # cursor 插值补点：画布撑大后相邻步会拉开，插值填空隙防止轨迹变虚线。
            # trial 刚切换的样本把 prev 置 NaN，update_position 内部会退化为只画当前点，不跨 trial 连线。
            _interp = getattr(self.feedback_dataWapper, "trial_map_cursor_interp", 1)
            _prev_cursor = None
            _prev_target_cursor = None
            _cursor_boundary_mask = None
            if time_step > 0 and _interp and _interp > 1:
                _prev_cursor = getattr(self, "_prev_cursor_pos", None)
                _prev_target_cursor = getattr(self, "_prev_feedback_target_cursor_pos", None)
                if _prev_cursor is not None:
                    # cursor 断连须跟随「真 trial 边界」：RTT 同一 trial 内 target 变化时光标连续、不应断开。
                    # 有显式 trial_id 时用其判定边界，否则回退到 barrier/target 变化（旧行为）。
                    if "trial_id" in x:
                        _cursor_boundary_mask = (
                            x["trial_id"][:, time_step] != x["trial_id"][:, time_step - 1]
                        ).any(dim=1)
                    else:
                        _cursor_boundary_mask = (
                            (x["barrier_pos"][:, time_step] != x["barrier_pos"][:, time_step - 1]).any(dim=(1, 2))
                            | (x["target_pos"][:, time_step] != x["target_pos"][:, time_step - 1]).any(dim=(1, 2))
                        )
                    if _cursor_boundary_mask.any():
                        _prev_cursor = _prev_cursor.clone()
                        _prev_cursor[_cursor_boundary_mask] = float('nan')
                        if _prev_target_cursor is not None:
                            _prev_target_cursor = _prev_target_cursor.clone()
                            _prev_target_cursor[_cursor_boundary_mask] = float('nan')

            trial_map = self.feedback_dataWapper.update_position(
                trial_map,
                current_pos,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
                prev_position=_prev_cursor,
                interp=_interp,
            )
            self._prev_cursor_pos = current_pos.detach().clone()
            trial_detail = self.feedback_dataWapper.upadta_AE_inputV4(
                trial_detail, current_pos, current_velocity
            )
            target_trial_map = self.feedback_dataWapper.update_position(
                target_trial_map,
                target_current_pos,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
                prev_position=_prev_target_cursor,
                interp=_interp,
            )
            target_dynamic_map = self.feedback_dataWapper.update_position(
                target_dynamic_map,
                target_current_pos,
                pos_mean=pos_mean,
                pos_std=pos_std,
                pos_shift=pos_shift,
                prev_position=_prev_target_cursor,
                interp=_interp,
            )
            self._prev_feedback_target_cursor_pos = target_current_pos.detach().clone()
            target_trial_detail = self.feedback_dataWapper.upadta_AE_inputV4(
                target_trial_detail, target_current_pos, target_current_velocity
            )
            current_feedback = {
                "static_context": static_context,
                "dynamic_detail": trial_detail[:, 2:, :].detach(),
            }
            x_t = {"feedback": current_feedback}

            pred = self.single_forward(x_t)
            source_ablation = getattr(
                self, "feedback_source_ablation", "static_dynamic"
            )
            if source_ablation == "static_only":
                gt_map = target_static_map
            elif source_ablation == "dynamic_only":
                gt_map = target_dynamic_map
            elif getattr(self, "feedback_AE_match_gt_history_to_input", False):
                map_trial_detail = (
                    target_trial_detail[:, :4, :]
                    if target_trial_detail.shape[1] == 6
                    else target_trial_detail
                )
                gt_map = self.feedback_dataWapper.rebuild_trial_map_from_detail(
                    map_trial_detail,
                    pos_mean=pos_mean,
                    pos_std=pos_std,
                    pos_shift=pos_shift,
                )
            else:
                gt_map = target_trial_map
            ground = self.feedback_pool_before(gt_map)
            predictions.append(pred)
            ground_truth.append(ground)
            if velocity_aux_enabled:
                if self.velocity_aux_current is None:
                    raise RuntimeError(
                        "velocity_history_decoder did not produce a prediction for this timestep"
                    )
                velocity_predictions.append(self.velocity_aux_current)
                velocity_targets.append(target_trial_detail[:, 4:6, :].detach())
            # 该结果未参与任何计算；保留注释以避免每个时间步的 GPU 同步。
            # if self.feedback_dataWapper.check_barrier_collision(ground).any():
            #     pass  # print("Time step:", time_step, "Barrier collision")

            # if time_step == 700:
            #     aaa = ground.detach().clone()
            #     pos860 = x["ground_truth"][:, time_step, :].detach().clone()
            #
            # if time_step == 900:
            #     pos900 = x["ground_truth"][:, time_step, :]
            #     print("pos equal:", torch.equal(pos860, pos900))
            #     print("pos max diff:", (pos900 - pos860).abs().max())
            #     print("map equal:", torch.equal(aaa, ground))
            #     print("map diff count:", (aaa != ground).sum())

        # idx = 100
        # show_trial_map(ground_truth[idx])
        # show_trial_map(predictions[idx])

        predictions = torch.stack(predictions, dim=1)
        predictions = predictions.view(batch_size, t_step, *predictions.shape[2:])
        ground_truth = torch.stack(ground_truth, dim=1)
        ground_truth = ground_truth.view(batch_size, t_step, *ground_truth.shape[2:])

        out = {}
        out["decoder_map"] = predictions
        out["gt_map"] = ground_truth
        if velocity_aux_enabled:
            out["velocity_aux_pred"] = torch.stack(velocity_predictions, dim=1)
            out["velocity_aux_target"] = torch.stack(velocity_targets, dim=1)

        return out

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)

            self.qkv_module.Multi_BN_switch(domain)
            self.attention_module.Multi_BN_switch(domain)
            self.mlp_module.Multi_BN_switch(domain)
        else:
            raise NotImplementedError

    def rep(self):
        self.encoder.switch_to_deploy()
        print("Rep Done")

        return self

    def get_current_pos(self, x, time_step):
        current_pos = x["ground_truth"][:, time_step, :]
        return current_pos

    def get_current_velocity(self, x, time_step):
        return x["ground_truth_velocity"][:, time_step, :2]

    def get_feedback_target_pos(self, x, time_step):
        target = x.get("ground_truth_feedback_target", None)
        if target is None:
            return self.get_current_pos(x, time_step)
        return target[:, time_step, :2]

    def get_feedback_target_velocity(self, x, time_step):
        target = x.get("ground_truth_velocity_feedback_target", None)
        if target is None:
            return self.get_current_velocity(x, time_step)
        return target[:, time_step, :2]

    def to(self, *args, **kwargs):
        """Override nn.Module.to to同步self.device."""

        target_device = None
        if args:
            # Common patterns: to(device), to(dtype), to(device, dtype)
            for a in args:
                if isinstance(a, (torch.device, str)):
                    target_device = torch.device(a)
                    break
        if target_device is None and "device" in kwargs:
            target_device = torch.device(kwargs["device"])

        super_result = super().to(*args, **kwargs)

        if target_device is None:
            try:
                target_device = next(self.parameters()).device
            except StopIteration:
                target_device = torch.device("cpu")

        self.device = target_device
        return super_result

    def _apply(self, fn: callable, **kwargs):
        result = super()._apply(fn, **kwargs)
        try:
            self.device = next(self.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")
        return result

    def set_epoch(self, epoch=None, feedback_max_epoch_ratio=None):

        return


class feedback_Encoder_V5(__feedback_Encoder__):
    def __init__(self,
                 output_shape,  # (output_channels, output_length) or output_channels
                 kernel_size,
                 neuron_kwargs,
                 bias=False,
                 flatten_input=False,
                 initer=None,
                 propagate_gradients=True,
                 MultiBN_domains=None,
                 feedback_kernel=3,
                 feedback_stride=1,
                 feedback_padding=0,
                 feedback_seq_len=36,
                 feedback_deploy=False,
                 feedback_intermediate_channels=128,
                 feedback_AE_RendererV5_static_step=False,
                 feedback_AE_RendererV5_static_RLIF=False,
                 feedback_AE_RendererV5_RLIF=True,
                 feedback_AE_RendererV5_dynamic_position_history_len=False,
                 feedback_dynamic_channels=2,
                 feedback_source_ablation="static_dynamic",
                 ):
        super().__init__()

        self.feedback_source_ablation = _normalize_feedback_source_ablation(feedback_source_ablation)
        self.uses_static_feedback = self.feedback_source_ablation in ("static_dynamic", "static_only")
        self.uses_dynamic_feedback = self.feedback_source_ablation in ("static_dynamic", "dynamic_only")
        self.output_shape = output_shape
        self.input_shape = (2 + int(feedback_dynamic_channels), feedback_seq_len)
        self.static_input_shape = (2, feedback_seq_len)
        self.dynamic_input_shape = (int(feedback_dynamic_channels), feedback_seq_len)

        self.neuron_kwargs = neuron_kwargs
        self.initer = initer
        self.flatten_input = flatten_input
        self.propagate_gradients = propagate_gradients
        self.batch_size = neuron_kwargs["batch_size"]
        self.feedback_seq_len = feedback_seq_len
        self.feedback_deploy = feedback_deploy
        self.feedback_intermediate_channels = feedback_intermediate_channels
        self.feedback_AE_RendererV5_static_step = (
            int(feedback_AE_RendererV5_static_step)
            if feedback_AE_RendererV5_static_step
            else 0
        )
        if self.feedback_AE_RendererV5_static_step < 0:
            raise ValueError("feedback_AE_RendererV5_static_step must be non-negative.")
        self.feedback_AE_RendererV5_static_RLIF = bool(
            feedback_AE_RendererV5_static_RLIF
        )
        self.uses_static_spiking_encoder = bool(
            self.feedback_AE_RendererV5_static_step
            or self.feedback_AE_RendererV5_static_RLIF
        )
        self.feedback_AE_RendererV5_RLIF = feedback_AE_RendererV5_RLIF
        self.dynamic_position_history_len = (
            _normalize_v5_dynamic_position_history_len(
                feedback_AE_RendererV5_dynamic_position_history_len,
                feedback_seq_len,
            )
        )
        # 该标志只描述 static/dynamic encoder 与 fusion 是否已折叠；
        # feedback_deploy 仍保留原有的“输出 spike 而非 membrane”语义。
        self.feedback_fusion_folded = False

        # MultiBN
        if MultiBN_domains is not None:
            self.multiBN = True
            self.MultiBN_domains = MultiBN_domains
        else:
            self.multiBN = False
            self.MultiBN_domains = None

        self.encoder = nn.Module()
        hidden_size = self.feedback_intermediate_channels
        static_steps = max(self.feedback_AE_RendererV5_static_step, 1)
        static_features = (
            self.static_input_shape[0] * self.static_input_shape[1] * static_steps
        )
        dynamic_features = self.dynamic_input_shape[0] * self.dynamic_input_shape[1]
        output_features = get_matrix_elem_num(self.output_shape)

        if self.uses_static_feedback:
            if self.uses_static_spiking_encoder:
                static_neuron_kwargs = {
                    **neuron_kwargs,
                    "shape": self.static_input_shape,
                }
                if self.feedback_AE_RendererV5_static_RLIF:
                    static_neuron_kwargs["linear_features"] = (
                        self.static_input_shape[0] * self.static_input_shape[1]
                    )
                static_neuron_class = (
                    CustomRSynaptic
                    if self.feedback_AE_RendererV5_static_RLIF
                    else CustomSynaptic
                )
                self.encoder.static_input_lif = static_neuron_class(
                    **static_neuron_kwargs
                )
                self.encoder.static_input_lif.name = "neuron_feedback_v5_static"
            self.encoder.static_context_encoder = nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.Linear(static_features, hidden_size, bias=bias),
            )
        if self.uses_dynamic_feedback:
            self.encoder.dynamic_state_encoder = nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.Linear(dynamic_features, hidden_size, bias=bias),
            )
        fusion_inputs = int(self.uses_static_feedback) + int(self.uses_dynamic_feedback)
        self.encoder.fusion = nn.Linear(hidden_size * fusion_inputs, output_features, bias=bias)

        fusion_neuron_kwargs = {
            **neuron_kwargs,
            "shape": self.output_shape,
        }
        if self.feedback_AE_RendererV5_RLIF:
            fusion_neuron_kwargs["linear_features"] = output_features
        fusion_neuron_class = (
            CustomRSynaptic
            if self.feedback_AE_RendererV5_RLIF
            else CustomSynaptic
        )
        self.encoder.fusion_lif = fusion_neuron_class(**fusion_neuron_kwargs)
        self.encoder.fusion_lif.name = "neuron_feedback_v5_fusion"

    def _get_static_detail(self, x):
        if isinstance(x, dict):
            if "static_detail" in x:
                return x["static_detail"].clone()
            if "trial_detail" in x:
                return x["trial_detail"][:, :2, :].clone()
        return x[:, :2, :].clone()

    def _get_dynamic_detail(self, x):
        if isinstance(x, dict):
            dynamic_detail = x.get("dynamic_detail", None)
            if dynamic_detail is None and "trial_detail" in x:
                dynamic_detail = x["trial_detail"][:, 2:, :]
            if dynamic_detail is None:
                raise KeyError("V5 feedback dict requires 'dynamic_detail' or 'trial_detail'.")
        else:
            dynamic_detail = x[:, 2:, :]
        if dynamic_detail.shape[1] == 4 and self.dynamic_input_shape[0] == 2:
            dynamic_detail = dynamic_detail[:, 2:, :]
        dynamic_detail = dynamic_detail.clone()
        if self.dynamic_position_history_len is not None:
            if self.dynamic_position_history_len == 0:
                dynamic_detail[:, :2, :] = 0
            else:
                dynamic_detail[:, :2, :-self.dynamic_position_history_len] = 0
        return dynamic_detail

    @staticmethod
    def _reset_static_lif_preserving_sequences(static_input_lif, batch_size):
        """重置 static LIF 状态，但保留当前 forward 内的正则化活动记录。"""
        stored_sequences = dict(static_input_lif.stored_sequences_)
        static_input_lif.reset_neuron_state(batch_size, True)
        static_input_lif.stored_sequences_.update(stored_sequences)

    def encode_static_context(self, x):
        if not self.uses_static_feedback:
            if isinstance(x, dict):
                source = x.get("trial_detail", x.get("dynamic_detail", x.get("static_detail", None)))
            else:
                source = x
            batch_size = source.shape[0]
            return torch.zeros(
                batch_size,
                self.feedback_intermediate_channels,
                device=source.device,
                dtype=source.dtype,
            )
        static_detail = self._get_static_detail(x)
        if not self.uses_static_spiking_encoder:
            return self.encoder.static_context_encoder(static_detail)

        # static context 按 trial/环境缓存；每次重编码都从独立神经状态开始，
        # 同时支持仅更新 batch 子集时输入 batch size 发生变化。
        self._reset_static_lif_preserving_sequences(
            self.encoder.static_input_lif, static_detail.shape[0]
        )
        if self.feedback_AE_RendererV5_static_step:
            static_spikes = [
                self.encoder.static_input_lif(static_detail)
                for _ in range(self.feedback_AE_RendererV5_static_step)
            ]
            static_encoder_input = torch.stack(static_spikes, dim=2).reshape(
                static_detail.shape[0],
                self.feedback_AE_RendererV5_static_step * self.static_input_shape[0],
                self.static_input_shape[1],
            )
        else:
            static_encoder_input = self.encoder.static_input_lif(static_detail)
        static_context = self.encoder.static_context_encoder(static_encoder_input)
        if static_detail.shape[0] != self.batch_size:
            # 子集编码结束后恢复完整 batch 状态尺寸，避免后续 trial reset 的索引失配。
            self._reset_static_lif_preserving_sequences(
                self.encoder.static_input_lif, self.batch_size
            )
        return static_context

    def encode_dynamic_state(self, x):
        if not self.uses_dynamic_feedback:
            if isinstance(x, dict):
                source = x.get("trial_detail", x.get("static_detail", x.get("dynamic_detail", None)))
            else:
                source = x
            batch_size = source.shape[0]
            return torch.zeros(
                batch_size,
                self.feedback_intermediate_channels,
                device=source.device,
                dtype=source.dtype,
            )
        dynamic_detail = self._get_dynamic_detail(x)
        return self.encoder.dynamic_state_encoder(dynamic_detail)

    def forward(self, x):
        encoded = []
        if self.uses_static_feedback and isinstance(x, dict) and x.get("static_context", None) is not None:
            static_context = x["static_context"]
        elif self.uses_static_feedback:
            static_context = self.encode_static_context(x)
        else:
            static_context = None
        if static_context is not None:
            encoded.append(static_context)

        if self.uses_dynamic_feedback:
            encoded.append(self.encode_dynamic_state(x))

        if self.feedback_fusion_folded:
            # 折叠后每个输入源已经直接投影到 Q 的 pre-activation 空间。
            # static contribution 可以继续按 trial 缓存，dynamic contribution
            # 则逐时间步计算，二者相加后进入同一个 fusion LIF。
            fused = encoded[0]
            for contribution in encoded[1:]:
                fused = fused + contribution
        else:
            fused = encoded[0] if len(encoded) == 1 else torch.cat(encoded, dim=-1)
            fused = self.encoder.fusion(fused)
        fused = fused.reshape((fused.shape[0],) + tuple(self.output_shape))
        x__ = self.encoder.fusion_lif(fused)

        if self.feedback_deploy:
            return x__
        else:
            return self.encoder.fusion_lif.mem.clone()

    def use_spike_output_for_e2e(self):
        """在完整 RAT_SNN 中将 V5 的脉冲输出接入 Q 分支。"""
        self.feedback_deploy = True
        return self

    @staticmethod
    def _get_branch_linear(branch, branch_name):
        if not isinstance(branch, nn.Sequential) or not isinstance(branch[-1], nn.Linear):
            raise TypeError(
                f"V5 {branch_name} encoder must end with nn.Linear before folding; "
                f"got {type(branch).__name__}."
            )
        return branch[-1]

    def fold_static_dynamic_fusion(self):
        """将 static/dynamic 两级线性编码精确折叠为到 Q 的直接投影。

        训练态为 ``branch -> hidden``、``concat -> fusion -> Q``。由于两级
        线性层之间没有非线性，可将 fusion 的对应权重分块左乘到各 branch：

        ``static -> Linear(static_features, output_features)``
        ``dynamic -> Linear(dynamic_features, output_features)``

        两个 contribution 相加后与原 fusion 输出完全等价，同时保留 static
        context 按 trial 缓存的能力。该转换是幂等的，并保持原参数的 device、
        dtype、训练模式与 requires_grad 状态。
        """
        if self.feedback_fusion_folded:
            return self

        fusion = getattr(self.encoder, "fusion", None)
        if not isinstance(fusion, nn.Linear):
            raise TypeError(
                "V5 feedback fusion must be nn.Linear before folding; "
                f"got {type(fusion).__name__}."
            )

        branches = []
        if self.uses_static_feedback:
            branches.append(("static_context_encoder", "static"))
        if self.uses_dynamic_feedback:
            branches.append(("dynamic_state_encoder", "dynamic"))

        branch_linears = []
        total_hidden_features = 0
        for attr_name, branch_name in branches:
            branch = getattr(self.encoder, attr_name)
            branch_linear = self._get_branch_linear(branch, branch_name)
            branch_linears.append((attr_name, branch_linear))
            total_hidden_features += branch_linear.out_features

        if total_hidden_features != fusion.in_features:
            raise ValueError(
                "V5 feedback branch dimensions do not match fusion input: "
                f"branches={total_hidden_features}, fusion={fusion.in_features}."
            )

        has_equivalent_bias = fusion.bias is not None or any(
            branch_linear.bias is not None for _, branch_linear in branch_linears
        )
        offset = 0
        folded_branches = {}
        with torch.no_grad():
            for branch_index, (attr_name, branch_linear) in enumerate(branch_linears):
                next_offset = offset + branch_linear.out_features
                fusion_slice = fusion.weight[:, offset:next_offset]
                equivalent_weight = fusion_slice @ branch_linear.weight

                equivalent = nn.Linear(
                    branch_linear.in_features,
                    fusion.out_features,
                    bias=has_equivalent_bias,
                ).to(device=fusion.weight.device, dtype=fusion.weight.dtype)
                equivalent.weight.copy_(equivalent_weight)

                if equivalent.bias is not None:
                    equivalent_bias = torch.zeros_like(equivalent.bias)
                    if branch_linear.bias is not None:
                        equivalent_bias.add_(fusion_slice @ branch_linear.bias)
                    # fusion bias 只分配给第一条启用的支路，保证多支路求和时只加一次。
                    if branch_index == 0 and fusion.bias is not None:
                        equivalent_bias.add_(fusion.bias)
                    equivalent.bias.copy_(equivalent_bias)

                equivalent.weight.requires_grad_(
                    branch_linear.weight.requires_grad or fusion.weight.requires_grad
                )
                if equivalent.bias is not None:
                    branch_bias_trainable = (
                        branch_linear.bias is not None
                        and branch_linear.bias.requires_grad
                    )
                    fusion_bias_trainable = (
                        fusion.bias is not None and fusion.bias.requires_grad
                    )
                    equivalent.bias.requires_grad_(
                        branch_bias_trainable or fusion_bias_trainable
                    )

                folded_branch = nn.Sequential(
                    nn.Flatten(start_dim=1),
                    equivalent,
                )
                folded_branch.train(self.training)
                folded_branches[attr_name] = folded_branch
                offset = next_offset

        for attr_name, folded_branch in folded_branches.items():
            setattr(self.encoder, attr_name, folded_branch)
        delattr(self.encoder, "fusion")
        self.feedback_fusion_folded = True

        return self

    def switch_to_deploy(self):
        """折叠 V5 前馈路径，并切换 fusion/static RLIF 的递归 RepLinear。"""
        self.fold_static_dynamic_fusion()

        # 原 fusion RLIF 始终保留；启用新 static RLIF 时一并切换到部署态。
        fusion_recurrent = getattr(self.encoder.fusion_lif, "recurrent", None)
        static_input_lif = getattr(self.encoder, "static_input_lif", None)
        static_recurrent = getattr(static_input_lif, "recurrent", None)
        for recurrent in (fusion_recurrent, static_recurrent):
            if recurrent is None or not hasattr(recurrent, "switch_to_deploy"):
                continue
            recurrent_trainable = any(
                parameter.requires_grad for parameter in recurrent.parameters()
            )
            recurrent.switch_to_deploy()
            recurrent.requires_grad_(recurrent_trainable)

        return self

    def rep(self):
        return self.switch_to_deploy()

    def Multi_BN_switch(self, domain):
        if self.multiBN:
            if domain not in self.MultiBN_domains:
                self.MultiBN_domains.append(domain)
                for module in self.modules():
                    if hasattr(module, 'add_domain') and isinstance(module, MultiBatchNorm):
                        module.add_domain(domain)
            else:
                for module in self.modules():
                    if hasattr(module, 'set_domain') and isinstance(module, MultiBatchNorm):
                        module.set_domain(domain)
        else:
            raise NotImplementedError

    def reset(self, batch_size=None, neuro_state_reset=True):
        if batch_size is not None:
            self.batch_size = batch_size
        static_input_lif = getattr(self.encoder, "static_input_lif", None)
        if static_input_lif is not None:
            static_input_lif.reset_neuron_state(self.batch_size, neuro_state_reset)
        self.encoder.fusion_lif.reset_neuron_state(self.batch_size, neuro_state_reset)


class Trial_map_AE_withLoss(nn.Module):
    def __init__(
            self,
            Trial_map_AE,
            loss,
    ):
        super().__init__()
        self.Trial_map_AE = Trial_map_AE
        self.loss = loss

    def forward(self, x):
        out = self.Trial_map_AE(x)
        out_loss, reg_loss, total_loss = self.get_total_loss(self.loss, out)

        # 每个值保持为长度为 1 的张量，便于 DataParallel 在 GPU 维度上
        # gather；训练循环再分别取均值。此前只返回 total_loss，导致日志
        # 将总损失误记为 reconstruction loss，并把 reg_loss 固定显示为 0。
        decoder_min, decoder_max = torch.aminmax(out["decoder_map"].detach())
        target_min, target_max = torch.aminmax(out["gt_map"].detach())
        if not torch.isfinite(decoder_min) or not torch.isfinite(decoder_max):
            raise FloatingPointError(
                "Trial-map decoder produced non-finite values before loss "
                f"evaluation: range=[{decoder_min.item()},{decoder_max.item()}]."
            )
        range_eps = 16 * torch.finfo(out["decoder_map"].dtype).eps
        if decoder_min < -range_eps or decoder_max > 1.0 + range_eps:
            raise FloatingPointError(
                "Trial-map decoder must output values in [0,1], got "
                f"range=[{decoder_min.item():.6g},{decoder_max.item():.6g}]. "
                "Ensure the active V5 implementation applies torch.sigmoid "
                "in Trial_map_AE_V5.single_forward()."
            )
        configured_weights = getattr(self.loss, "channel_weights", None)
        if configured_weights is not None:
            diagnostic_weights = out_loss.new_tensor(configured_weights)
            weight_sum = diagnostic_weights.sum().reshape(1)
            weight_max = diagnostic_weights.max().reshape(1)
        else:
            weights = getattr(self.loss, "weights", None)
            if torch.is_tensor(weights):
                diagnostic_weights = weights.detach().to(
                    device=out_loss.device,
                    dtype=out_loss.dtype,
                )
                weight_sum = diagnostic_weights.sum().reshape(1)
                weight_max = diagnostic_weights.max().reshape(1)
            else:
                weight_sum = torch.full(
                    (1,), float("nan"), device=out_loss.device
                )
                weight_max = torch.full(
                    (1,), float("nan"), device=out_loss.device
                )
        return {
            "out_loss": out_loss.reshape(1),
            "reg_loss": reg_loss.reshape(1),
            "total_loss": total_loss.reshape(1),
            "decoder_min": decoder_min.reshape(1),
            "decoder_max": decoder_max.reshape(1),
            "target_min": target_min.reshape(1),
            "target_max": target_max.reshape(1),
            "weight_sum": weight_sum,
            "weight_max": weight_max,
        }

    def get_total_loss(self, loss_stack, output, regularized=True):
        device = output["decoder_map"].device
        self.device = device

        out_loss = loss_stack(output["decoder_map"], output["gt_map"])
        task_loss = out_loss
        aux_weight = float(getattr(self.Trial_map_AE, "feedback_AE_velocity_aux_weight", 0.0))
        if (
                aux_weight > 0
                and "velocity_aux_pred" in output
                and "velocity_aux_target" in output
        ):
            velocity_target = output["velocity_aux_target"].to(
                device=output["velocity_aux_pred"].device,
                dtype=output["velocity_aux_pred"].dtype,
            )
            velocity_loss = F.smooth_l1_loss(
                output["velocity_aux_pred"],
                velocity_target,
            )
            task_loss = task_loss + aux_weight * velocity_loss

        if regularized:
            reg_loss = self.compute_regularizer_losses()
            total_loss = task_loss + reg_loss
        else:
            reg_loss = torch.zeros(1, device=device)
            total_loss = task_loss

        return out_loss, reg_loss, total_loss

    def compute_regularizer_losses(self):
        device = self.device
        reg_loss = torch.zeros(1, device=device)
        for module in self.modules():
            if not hasattr(module, "get_regularizer_loss"):
                continue

            # strength=0 必须语义等价于完全关闭正则项。直接调用零强度
            # activity regularizer 仍可能先对空/异常状态求 mean 得到 NaN，
            # 随后 0 * NaN 依然为 NaN。
            regularizers = getattr(module, "regularizers", None)
            if regularizers is not None and not any(
                float(getattr(regularizer, "strength", 1.0)) != 0.0
                for regularizer in regularizers
            ):
                continue

            module_reg_loss = module.get_regularizer_loss()
            if not torch.isfinite(module_reg_loss.detach()).all():
                raise FloatingPointError(
                    "Active regularizer produced NaN or Inf in "
                    f"{module.__class__.__name__}."
                )
            reg_loss = reg_loss + module_reg_loss
        return reg_loss

    def set_epoch(self, epoch=None, feedback_max_epoch_ratio=None):

        if hasattr(self.loss, 'set_epoch'):
            self.loss.set_epoch(epoch, feedback_max_epoch_ratio)  # 将 epoch 信息传递给 loss（如果需要）

        return


def adapt_load_state_dict(load_dict):
    # Check for wrapped model keys and unwrap
    new_state_dict = {}
    filtered_or_unwrapped = False
    for k, v in load_dict.items():
        while k.startswith("module."):
            filtered_or_unwrapped = True
            k = k[len("module."):]
        if k.startswith("Trial_map_AE."):
            filtered_or_unwrapped = True
            new_key = k.replace("Trial_map_AE.", "")
            if "loss_function.weights" in new_key or new_key.startswith("velocity_aux_head."):
                continue
            new_state_dict[new_key] = v
        elif k.startswith("Trial_map_AE_V3."):
            filtered_or_unwrapped = True
            new_key = k.replace("Trial_map_AE_V3.", "")
            if "loss_function.weights" in new_key or new_key.startswith("velocity_aux_head."):
                continue
            new_state_dict[new_key] = v
        elif k.startswith("Trial_map_AE_V4."):
            filtered_or_unwrapped = True
            new_key = k.replace("Trial_map_AE_V4.", "")
            if "loss_function.weights" in new_key or new_key.startswith("velocity_aux_head."):
                continue
            new_state_dict[new_key] = v
        elif k.startswith("Trial_map_AE_V5."):
            filtered_or_unwrapped = True
            new_key = k.replace("Trial_map_AE_V5.", "")
            if "loss_function.weights" in new_key or new_key.startswith("velocity_aux_head."):
                continue
            new_state_dict[new_key] = v
        elif k.startswith("loss."):
            filtered_or_unwrapped = True
            continue
        elif k.startswith("velocity_aux_head."):
            filtered_or_unwrapped = True
            continue
        else:
            new_state_dict[k] = v
    if len(new_state_dict) > 0 or filtered_or_unwrapped:
        load_dict = new_state_dict
    for k in list(load_dict.keys()):
        if k.startswith("loss_function."):
            print(f"Removing key from state dict: {k}")
            del load_dict[k]
    return load_dict
