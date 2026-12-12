import torch


def compute_input_firing_rates(data, cfg, nb_inputs):
    """计算输入脉冲率的优化版本，通过向量化操作加速计算"""

    if isinstance(data, list):
        data = data[0]

    # 检查输出反馈设置
    output_feedback = hasattr(cfg.model, "output_feedback") and cfg.model.output_feedback

    # 特殊情况：nb_inputs=16的快速路径
    if nb_inputs == 16:
        # 向量化操作：直接计算所有样本的总和然后归一化
        inputs_data = torch.stack([d[0][:, :nb_inputs] for d in data])
        mean1 = inputs_data.sum() / (cfg.data.sample_duration * nb_inputs * len(data))
        return mean1, None

    if isinstance(data[0][0],dict):
        device = data[0][0]["spikes"].device
        num_inputs = data[0][0]["spikes"].shape[1]
    else:
        device = data[0][0].device
        num_inputs = data[0][0].shape[1]
    # 一般情况处理
    # 预分配张量以存储每个样本的结果
    first_channel_sums = torch.zeros(len(data), device=device)
    second_channel_sums = torch.zeros(len(data), device=device)
    valid_second_channels = torch.zeros(len(data), dtype=torch.bool, device=device)

    # 单次循环处理所有数据
    for i, sample in enumerate(data):
        if isinstance(sample[0], dict):
            # 计算第一通道
            first_channel_sums[i] = sample[0]["spikes"][:, :96].sum()

            # 尝试计算第二通道，但避免使用try-except
            if sample[0]["spikes"].shape[1] > 96:
                try:
                    second_channel_sums[i] = sample[0]["spikes"][:, 96:193].sum()
                    valid_second_channels[i] = True
                except:
                    pass
        else:
            # 计算第一通道
            first_channel_sums[i] = sample[0][:, :96].sum()

            # 尝试计算第二通道，但避免使用try-except
            if sample[0].shape[1] > 96:
                try:
                    second_channel_sums[i] = sample[0][:, 96:193].sum()
                    valid_second_channels[i] = True
                except:
                    pass

    # 计算平均值
    mean1 = first_channel_sums.sum() / (cfg.data.sample_duration * 96 * len(data))
    mean2 = second_channel_sums.sum() / (cfg.data.sample_duration * 96 * valid_second_channels.sum().item()) if valid_second_channels.any() else 0

    # 处理输出反馈情况
    if (
        output_feedback
        and not isinstance(data[0][0], dict)
        and not isinstance(data[0][1], dict)
    ):
        # 向量化计算mean3
        feedback_sums = torch.stack([d[1].sum() for d in data])
        mean3 = feedback_sums.sum() / (cfg.data.sample_duration * 2 * len(data))

        # 基于数据特征返回结果
        if hasattr(cfg.data, "data_len") and cfg.data.data_len == 192 or data[0][0].shape[1] >= 192:
            return mean1, mean2, mean3
        else:
            return mean1, None, mean3
    else:
        # 预训练情况
        if len(data) > 12000:
            return mean1, None

        # 基于数据特征返回结果
        if hasattr(cfg.data, "data_len") and cfg.data.data_len == 192 or num_inputs >= 192:
            return mean1, mean2
        else:
            return mean1, None
