import torch


import torch.nn as nn


from stork.loss_stacks import LossStack


import stork


import matplotlib.pyplot as plt


class CSTLossStack(LossStack):
    def __init__(self, 
                 mask=None, 
                 density_weighting_func=False):
        super().__init__()
        self.mask = mask
        self.loss_fn = None  # to be defined in the child class
        self.density_weighting_func = density_weighting_func
        self.compute_metrics = True
        self.metrics = []

    def set_compute_metrics(self, flag=True):
        self.compute_metrics = bool(flag)
        for value in vars(self).values():
            if value is self:
                continue
            if hasattr(value, "set_compute_metrics"):
                value.set_compute_metrics(flag)

    def _metric_output_dim(self, pred=None):
        if isinstance(pred, dict):
            pred = pred.get("velocity", None)
        if torch.is_tensor(pred) and pred.dim() > 0:
            return int(pred.shape[-1])
        return 2

    def _nan_metrics(self, pred=None):
        return [float("nan")] * len(self.get_metric_names(self._metric_output_dim(pred)))

    def get_R2(self, pred, target):
        # Julian Rossbroich
        # modified july 2024
        """
        Args:
            pred: Predicted series of the model (batch_size * timestep * nb_outputs),
            target: Ground truth series (batch_size * timestep * nb_outputs).

        Return:
            r2: R-squared between the inputs along consecutive axis, over a batch.
        """

        # For each feature, calculate R2
        # We use the mean across all samples to calculate sst
        if isinstance(target, dict):
            target = target['velocity']
        if isinstance(pred, dict):
            pred = pred['velocity']
        ssr = torch.sum((target - pred) ** 2, dim=(0, 1))
        sst = torch.sum((target - torch.mean(target, dim=(0, 1))) ** 2, dim=(0, 1))
        r2 = (1 - ssr / sst).detach().cpu().numpy()

        if r2.shape[0]==1:
            return [float(r2[0].round(3)), float(r2.mean().round(3))]
        else:
            return [float(r2[0].round(3)), float(r2[1].round(3)), float(r2.mean().round(3))]
        # return [float(r2[0].round(3)), float(r2[1].round(3)), float(r2.mean().round(3))]

    def get_metric_names(self, outputnum=2):
        # Julian Rossbroich
        # modified july 2024
        if outputnum==2:
            return ["r2x", "r2y", "r2"]
        else:
            return ["r2x", "r2"]

    def compute_loss(self, output, target):
        """Computes MSQE loss between output and target."""

        if self.mask is not None:
            output = output * self.mask.expand_as(output)
            target = target * self.mask.expand_as(output)
            
        if self.density_weighting_func:
            weight = self.density_weighting_func(target)
        else:
            weight = None

        if self.compute_metrics:
            self.metrics = self.get_R2(output, target)
        else:
            self.metrics = self._nan_metrics(output)
        return self.loss_fn(output, target, weight=weight)

    def predict(self, output):
        return output

    def __call__(self, output, targets):
        return self.compute_loss(output, targets)


class MeanSquareError(CSTLossStack):
    def __init__(self, mask=None, density_weighting_func=False):
        super().__init__(mask=mask, density_weighting_func=density_weighting_func)
        self.loss_fn = self._weighted_MSEloss
        
    def _weighted_MSEloss(self, output, target, weight=None):
        if weight is not None:
            return torch.mean(weight * (output - target) ** 2)
        else:
            return torch.mean((output - target) ** 2)


class RootMeanSquareError(CSTLossStack):

    def __init__(self, mask=None, density_weighting_func=False):
        super().__init__(mask=mask, density_weighting_func=density_weighting_func)
        self.loss_fn = self._weighted_RMSEloss

    def _weighted_RMSEloss(self, output, target, weight=None):
        if weight is not None:
            return torch.sqrt(torch.mean(weight * (output - target) ** 2))
        else:
            return torch.sqrt(torch.mean((output - target) ** 2))


class MeanAbsoluteError(CSTLossStack):
    def __init__(self, mask=None, density_weighting_func=False):
        super().__init__(mask=mask, density_weighting_func=density_weighting_func)
        self.loss_fn = self._weighted_MAEloss

    def _weighted_MAEloss(self, output, target, weight=None):
        if weight is not None:
            return torch.mean(weight * torch.abs(output - target))
        else:
            return torch.mean(torch.abs(output - target))


class HuberLoss(CSTLossStack):
    def __init__(self, delta=1.0, mask=None, density_weighting_func=False):
        
        if density_weighting_func:
            raise ValueError("Density weighting not supported for Huber loss.")
        
        super().__init__(mask=mask)
        self.loss_fn = nn.SmoothL1Loss(beta=delta)
        self.delta = delta


class RootMeanSquareError_with_dict_target(CSTLossStack):

    def __init__(self, mask=None, density_weighting_func=False, dt=0.004,
                 predict_value=None, tv_weight=0.0, tv_p=1, tv_eps=1e-6,
                 loss_weights=None, temporal_confidence_positive_weight=1.0,
                 temporal_confidence_gamma=1.0,
                 integrated_position_loss_weight=0.0):
        super().__init__(mask=mask, density_weighting_func=density_weighting_func)
        self.loss_fn = self._weighted_RMSEloss
        self.dt = dt
        if predict_value is None:
            self.predict_value = []
        elif isinstance(predict_value, str):
            self.predict_value = [predict_value]
        else:
            try:
                self.predict_value = [str(v) for v in list(predict_value)]
            except TypeError:
                self.predict_value = [str(predict_value)]
        self.tv_weight = tv_weight
        self.tv_p = tv_p
        self.tv_eps = tv_eps
        self.loss_weights = dict(loss_weights) if loss_weights is not None else {}
        self.temporal_confidence_positive_weight = float(temporal_confidence_positive_weight)
        self.temporal_confidence_gamma = float(temporal_confidence_gamma)
        self.integrated_position_loss_weight = float(integrated_position_loss_weight)

    def _weighted_RMSEloss(self, output, target, weight=None):
        assert isinstance(target, dict), "Target must be a dictionary with keys like 'velocity', 'position', 'acceleration'."
        loss = 0.0
        if isinstance(output, dict):
            if self.predict_value:
                for key in self.predict_value:
                    if key in target and key in output:
                        loss += self._weighted_key_loss(key, output[key], target[key], weight)
                        if key=="key_frame_pos" and "key_frame_pos_raw" in output:
                            loss += self._get_loss_weight(key) * self.count_RMSE(
                                output["key_frame_pos_raw"], target[key], weight)

            else:
                if 'position' in target:
                    assert 'position' in output, "Output dictionary must contain 'position' key."
                    loss += self._weighted_key_loss('position', output['position'], target['position'], weight)
                if 'velocity' in target:
                    assert 'velocity' in output, "Output dictionary must contain 'velocity' key."
                    loss += self._weighted_key_loss('velocity', output['velocity'], target['velocity'], weight)
                if 'acceleration' in target:
                    assert 'acceleration' in output, "Output dictionary must contain 'acceleration' key."
                    loss += self._weighted_key_loss('acceleration', output['acceleration'], target['acceleration'], weight)

            if self.integrated_position_loss_weight > 0.0:
                loss += self._integrated_position_from_velocity_loss(output, target, weight)

        else:
            if self.predict_value and len(self.predict_value) == 1:
                single_key = self.predict_value[0]
                if single_key in target and single_key == "position":
                    loss += self._weighted_key_loss(single_key, output, target[single_key], weight)
                    return loss
                if single_key in target and single_key == "velocity":
                    loss += self._weighted_key_loss(single_key, output, target[single_key], weight)
                    return loss
                if single_key in target and single_key == "acceleration":
                    loss += self._weighted_key_loss(single_key, output, target[single_key], weight)
                    return loss
                if single_key in target:
                    loss += self._weighted_key_loss(single_key, output, target[single_key], weight)
                    return loss

            if 'position' in target:
                delta_pos = torch.cumsum(output, dim=1) * self.dt
                output_pos = delta_pos+target['position'][:, :1, :]

                delta_target_pos = torch.cumsum(target['velocity'], dim=1) * self.dt
                target_pos = delta_target_pos + target['position'][:, :1, :]
                loss += self.count_RMSE(output_pos, target_pos, weight)
                # loss += self.count_RMSE(output_pos, target['position'], weight)


            if 'velocity' in target:
                loss += self.count_RMSE(output, target['velocity'], weight)



            if 'acceleration' in target:
                acc = torch.gradient(output, spacing=self.dt, dim=1)[0]

                target_acc = torch.gradient(target['velocity'], spacing=self.dt, dim=1)[0]

                loss += self.count_RMSE(acc, target_acc, weight)
                # loss += self.count_RMSE(acc, target['acceleration'], weight)

        # Lp-TV loss: 只针对 key_frame_pos 对应的输出（training 中 local_y["velocity"] = local_y["key_frame_pos"]）
        if 'key_frame_pos' in target and self.tv_weight > 0:
            if isinstance(output, dict) and 'key_frame_pos' in output:
                # pred = output['key_frame_pos']  # [B, T, C]
                # diff = pred[:, 1:] - pred[:, :-1]  # [B, T-1, C]
                # tv_loss = torch.mean((torch.abs(diff) + self.tv_eps) ** self.tv_p)
                # loss = loss + self.tv_weight * tv_loss

                # ---------------- TV Loss (平稳期惩罚) ----------------
                pred_kf = output['key_frame_pos']
                target_kf = target['key_frame_pos']

                pred_diff = pred_kf[:, 1:] - pred_kf[:, :-1]
                target_diff = target_kf[:, 1:] - target_kf[:, :-1]

                flat_mask = (torch.abs(target_diff) < 1e-4).float()

                # 计算绝对误差掩码，带有容忍度的 TV Loss
                abs_error = torch.abs(pred_kf[:, :-1] - target_kf[:, :-1]) # 计算对应时刻的绝对误差
                # 设定一个可容忍的误差阈值，例如 0.05。只有误差小于阈值时，才施加 TV Loss 追求绝对平滑
                error_tolerance = 0.05 
                smooth_mask = (abs_error < error_tolerance).float() 

                # 只有既是目标平稳期，且当前绝对误差在容忍范围内，才抑制抖动
                final_tv_mask = flat_mask * smooth_mask
                tv_elements = final_tv_mask * (torch.abs(pred_diff) + self.tv_eps) ** self.tv_p

                # 计算均值时除以 final_tv_mask 的数量
                tv_loss = torch.sum(tv_elements) / (torch.sum(final_tv_mask) + 1e-8)
                loss = loss + self.tv_weight * tv_loss

                # ---------------- 动态跳变点加权 (跳变期激励) ----------------
                jump_mask = 1.0 - flat_mask  # 1表示发生跳变


                # 计算 Mask 覆盖的元素总数，防止除以 0
                jump_count = torch.sum(jump_mask) + 1e-8

                # 仅在跳变点计算 MSE 平均值
                jump_mse_elements = jump_mask * (pred_kf[:, 1:] - target_kf[:, 1:]) ** 2
                jump_mse_loss = torch.sum(jump_mse_elements) / jump_count

                # 因为现在是真实的局部均值，jump_weight 不需要设得特别夸张，可以从 1.0 或 2.0 开始调
                jump_weight = 2.0
                loss = loss + jump_weight * jump_mse_loss

        if isinstance(output, dict) and self.tv_weight > 0:
            temporal_confidence = None
            if isinstance(target, dict):
                temporal_confidence = target.get("temporal_confidence", None)
            for rolling_key in ("rolling_spatial_coords", "rolling_velocity_coords"):
                if rolling_key in target and rolling_key in output:
                    loss = loss + self._rolling_plan_plateau_tv_loss(
                        rolling_key,
                        output[rolling_key],
                        target[rolling_key],
                        temporal_confidence=temporal_confidence,
                    )

        return loss

    def _integrated_position_from_velocity_loss(self, output, target, weight=None):
        assert isinstance(output, dict), "Integrated position loss requires dictionary output."
        assert isinstance(target, dict), "Integrated position loss requires dictionary target."
        assert "velocity" in output, "Integrated position loss requires output['velocity']."
        assert "position" in target, "Integrated position loss requires target['position']."

        pred_vel = output["velocity"]
        target_pos = target["position"]
        if pred_vel.dim() < 3 or target_pos.dim() < 3:
            raise AssertionError("Integrated position loss expects [B, T, C] tensors.")

        min_batch = min(pred_vel.shape[0], target_pos.shape[0])
        min_time = min(pred_vel.shape[1], target_pos.shape[1])
        min_dim = min(pred_vel.shape[2], target_pos.shape[2])
        if min_batch == 0 or min_time == 0 or min_dim == 0:
            return pred_vel.sum() * 0.0

        pred_vel = pred_vel[:min_batch, :min_time, :min_dim]
        target_pos = target_pos[:min_batch, :min_time, :min_dim].to(
            device=pred_vel.device, dtype=pred_vel.dtype)

        integrated_delta = torch.zeros_like(pred_vel)
        if min_time > 1:
            integrated_delta[:, 1:] = torch.cumsum(pred_vel[:, :-1] * self.dt, dim=1)
        pred_pos = target_pos[:, :1, :] + integrated_delta

        if weight is not None and torch.is_tensor(weight):
            weight = weight[:min_batch, :min_time, :min_dim].to(
                device=pred_vel.device, dtype=pred_vel.dtype)

        return self.integrated_position_loss_weight * self.count_RMSE(
            pred_pos, target_pos, weight)

    def _rolling_plan_plateau_tv_loss(
            self,
            key,
            pred_plan,
            target_plan,
            temporal_confidence=None,
    ):
        if pred_plan.shape[1] < 2 or target_plan.shape[1] < 2:
            return pred_plan.sum() * 0.0

        min_time = min(pred_plan.shape[1], target_plan.shape[1])
        confidence_flat = self._format_temporal_confidence(
            temporal_confidence,
            batch_size=pred_plan.shape[0],
            device=pred_plan.device,
            dtype=pred_plan.dtype,
        )
        if confidence_flat is not None:
            min_time = min(min_time, confidence_flat.shape[1])

        pred_flat = pred_plan[:, :min_time].reshape(pred_plan.shape[0], min_time, -1)
        target_flat = target_plan[:, :min_time].reshape(target_plan.shape[0], min_time, -1)
        target_flat = target_flat.to(device=pred_flat.device, dtype=pred_flat.dtype)

        min_dim = min(pred_flat.shape[-1], target_flat.shape[-1])
        if min_dim == 0:
            return pred_plan.sum() * 0.0

        pred_flat = pred_flat[..., :min_dim]
        target_flat = target_flat[..., :min_dim]

        pair_valid = (
            torch.isfinite(pred_flat[:, 1:])
            & torch.isfinite(pred_flat[:, :-1])
            & torch.isfinite(target_flat[:, 1:])
            & torch.isfinite(target_flat[:, :-1])
        ).float()

        pred_clean = torch.nan_to_num(pred_flat, nan=0.0, posinf=0.0, neginf=0.0)
        target_clean = torch.nan_to_num(target_flat, nan=0.0, posinf=0.0, neginf=0.0)

        pred_diff = pred_clean[:, 1:] - pred_clean[:, :-1]
        target_diff = target_clean[:, 1:] - target_clean[:, :-1]

        flat_mask = (torch.abs(target_diff) < 1e-4).float()
        if confidence_flat is not None:
            confidence_flat = confidence_flat[:, :min_time]
            pair_confidence = torch.maximum(
                confidence_flat[:, 1:],
                confidence_flat[:, :-1],
            )
            pair_confidence = torch.mean(pair_confidence, dim=-1, keepdim=True)
            confidence_mask = torch.pow(
                torch.clamp(1.0 - pair_confidence, 0.0, 1.0),
                self.temporal_confidence_gamma,
            )
            final_tv_mask = confidence_mask * pair_valid
        else:
            abs_error = torch.abs(pred_clean[:, :-1] - target_clean[:, :-1])
            smooth_mask = (abs_error < 0.05).float()
            final_tv_mask = flat_mask * smooth_mask * pair_valid

        tv_elements = final_tv_mask * (torch.abs(pred_diff) + self.tv_eps) ** self.tv_p
        tv_loss = torch.sum(tv_elements) / (torch.sum(final_tv_mask) + 1e-8)

        jump_mask = (1.0 - flat_mask) * pair_valid
        jump_mse_elements = jump_mask * (pred_clean[:, 1:] - target_clean[:, 1:]) ** 2
        jump_mse_loss = torch.sum(jump_mse_elements) / (torch.sum(jump_mask) + 1e-8)

        plan_weight = self._get_loss_weight(key)
        jump_weight = 2.0
        return plan_weight * self.tv_weight * (tv_loss + jump_weight * jump_mse_loss)

    @staticmethod
    def _format_temporal_confidence(temporal_confidence, batch_size, device, dtype):
        if temporal_confidence is None:
            return None
        if not torch.is_tensor(temporal_confidence):
            temporal_confidence = torch.as_tensor(temporal_confidence)
        if temporal_confidence.dim() == 0:
            return None

        confidence = temporal_confidence.to(device=device, dtype=dtype)
        if confidence.dim() == 1:
            confidence = confidence.reshape(1, -1, 1)
        elif confidence.dim() == 2:
            confidence = confidence.unsqueeze(-1)
        else:
            confidence = confidence.reshape(confidence.shape[0], confidence.shape[1], -1)

        if confidence.shape[0] == 1 and batch_size != 1:
            confidence = confidence.expand(batch_size, -1, -1)
        elif confidence.shape[0] != batch_size:
            return None

        confidence = torch.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0)
        return torch.clamp(confidence, 0.0, 1.0)

    def _get_loss_weight(self, key):
        return float(self.loss_weights.get(key, 1.0))

    def _weighted_key_loss(self, key, output_value, target_value, weight=None):
        loss_weight = self._get_loss_weight(key)
        if loss_weight == 0.0:
            return output_value.sum() * 0.0

        if key == "temporal_confidence" and self.temporal_confidence_positive_weight > 1.0:
            target_clean = torch.nan_to_num(target_value, nan=0.0, posinf=1.0, neginf=0.0)
            target_clean = torch.clamp(target_clean, 0.0, 1.0)
            peak_weight = 1.0 + (
                self.temporal_confidence_positive_weight - 1.0
            ) * torch.pow(target_clean, self.temporal_confidence_gamma)
            if weight is not None:
                peak_weight = peak_weight * weight
            return loss_weight * self.count_RMSE(output_value, target_value, peak_weight)

        return loss_weight * self.count_RMSE(output_value, target_value, weight)

    @staticmethod
    def count_RMSE(output_value, target_value, weight=None):
        """计算RMSE值"""
        if weight is not None:
            return torch.sqrt(torch.mean(weight * (output_value - target_value) ** 2))
        else:
            return torch.sqrt(torch.mean((output_value - target_value) ** 2))

    @staticmethod
    # 定义一个简单的平滑函数 (例如移动平均)
    def smooth(x, window_size=5):
        # x: (Batch, Time, Channels)
        # 需要调整维度以适应 conv1d: (Batch, Channels, Time)
        x = x.permute(0, 2, 1)
        padding = window_size // 2
        avg = torch.nn.functional.avg_pool1d(x, kernel_size=window_size, stride=1, padding=padding, count_include_pad=False)
        return avg.permute(0, 2, 1)


class GaussianTargetMSELoss(nn.Module):
    def __init__(self, channels_to_blur=None, kernel_size=15, sigma=2.0, base_loss=None):
        """
        GaussianTargetMSELoss with Memory Optimization.
        
        Args:
            channels_to_blur (list): List of channel indices to blur.
            kernel_size (int or list): Size of Gaussian kernel. Single int or list matching channels_to_blur.
            sigma (float or list): Standard deviation. Single float or list matching channels_to_blur.
            base_loss: Optional base loss function. If None or MSELoss, optimized channel-wise computation is used.
        """
        super(GaussianTargetMSELoss, self).__init__()
        if channels_to_blur is None:
            self.channels_to_blur = [1] 
        else:
            self.channels_to_blur = channels_to_blur
            
        # Normalize kernel_size to list
        if isinstance(kernel_size, int):
            self.kernel_sizes = [kernel_size] * len(self.channels_to_blur)
        else:
            assert len(kernel_size) == len(self.channels_to_blur), "kernel_size list must match channels_to_blur length"
            self.kernel_sizes = kernel_size
            
        # Normalize sigma to list
        if isinstance(sigma, (float, int)):
            self.sigmas = [float(sigma)] * len(self.channels_to_blur)
        else:
            assert len(sigma) == len(self.channels_to_blur), "sigma list must match channels_to_blur length"
            self.sigmas = sigma
            
        self.base_loss = base_loss
            
        # Pre-compute and register separate Gaussian Kernels for each channel
        for i, c in enumerate(self.channels_to_blur):
            ks = self.kernel_sizes[i]
            s = self.sigmas[i]
            k = self._create_kernel(ks, s)
            
            # Register buffer with unique name: kernel_{channel_index}
            self.register_buffer(f'kernel_{c}', k)
            # Store padding for this kernel
            setattr(self, f'padding_{c}', ks // 2)

    def _create_kernel(self, kernel_size, sigma):
        x_coord = torch.arange(kernel_size).float()
        x_grid = x_coord.repeat(kernel_size).view(kernel_size, kernel_size)
        y_grid = x_grid.t()
        
        mean = (kernel_size - 1)/2.
        variance = sigma**2.
        
        dist_sq = (x_grid - mean)**2 + (y_grid - mean)**2
        gaussian_kernel = torch.exp(-dist_sq / (2*variance))
        
        if gaussian_kernel.max() > 0:
            gaussian_kernel = gaussian_kernel / gaussian_kernel.max()
            
        # Shape: (1, 1, K, K) for depthwise conv
        return gaussian_kernel.view(1, 1, kernel_size, kernel_size)

    def forward(self, input, target):
        # Handle 5D input (B, T, C, H, W)
        if input.dim() == 5:
            B, T, C, H, W = input.shape
            input_reshaped = input.view(B*T, C, H, W)
            target_reshaped = target.view(B*T, C, H, W)
        else:
            input_reshaped = input
            target_reshaped = target
        
        # Memory Optimization:
        # If base_loss is standard MSE or None, calculate channel-wise to avoid allocating 
        # a full copy of target_reshaped (which doubles memory usage).
        is_mse = self.base_loss is None or isinstance(self.base_loss, nn.MSELoss)
        
        if is_mse:
            total_loss_sum = torch.tensor(0.0, device=input_reshaped.device)
            num_elements = input_reshaped.numel()
            
            # Iterate over all channels in the data
            for c in range(target_reshaped.shape[1]):
                # View Slice (No Copy)
                t_c = target_reshaped[:, c:c+1]
                i_c = input_reshaped[:, c:c+1]
                
                # Apply blur if channel is in the list
                if c in self.channels_to_blur:
                    kernel = getattr(self, f'kernel_{c}')
                    padding = getattr(self, f'padding_{c}')
                    # Conv2d creates a new tensor for this channel only
                    t_c = torch.nn.functional.conv2d(t_c, kernel, padding=padding)
                    
                    # Normalize to 0-1
                    t_c_max = t_c.view(t_c.size(0), -1).max(dim=1, keepdim=True)[0].view(t_c.size(0), 1, 1, 1)
                    t_c = t_c / (t_c_max + 1e-8)
                    
                # Calculate term sum
                total_loss_sum += ((i_c - t_c) ** 2).sum()
                
            return total_loss_sum / num_elements
            
        else:
            # Fallback for complex base_loss: Create modified target (Higher Memory)
            target_modified = target_reshaped.clone()
            
            # Apply specific kernel to each channel
            for c in self.channels_to_blur:
                if c < target_modified.shape[1]:
                    t_c = target_reshaped[:, c:c+1, :, :]
                    
                    # Retrieve specific kernel and padding
                    kernel = getattr(self, f'kernel_{c}')
                    padding = getattr(self, f'padding_{c}')
                    
                    t_c_blurred = torch.nn.functional.conv2d(
                        t_c, 
                        kernel, 
                        padding=padding
                    )

                    # Normalize to 0-1
                    t_c_max = t_c_blurred.view(t_c_blurred.size(0), -1).max(dim=1, keepdim=True)[0].view(t_c_blurred.size(0), 1, 1, 1)
                    t_c_blurred = t_c_blurred / (t_c_max + 1e-8)

                    target_modified[:, c:c+1, :, :] = t_c_blurred
                    
            return self.base_loss(input_reshaped, target_modified)


class GaussianTarget_weighted_MSELoss(GaussianTargetMSELoss):
    def __init__(self, channels_to_blur=None, kernel_size=15, sigma=2.0, weights=None):
        super(GaussianTarget_weighted_MSELoss, self).__init__(channels_to_blur=channels_to_blur, kernel_size=kernel_size, sigma=sigma)
        if weights is None:
            weights = [1.0, 1.0, 1.0]
        self.channel_weights = tuple(float(weight) for weight in weights)
        if any(weight < 0 for weight in self.channel_weights):
            raise ValueError("Channel weights must be non-negative.")
        # 保留 buffer 仅用于兼容旧接口/状态检查；forward 从不可变 tuple
        # 重建权重，避免 DataParallel replica 上的可变 buffer 污染损失。
        self.register_buffer(
            "weights",
            torch.tensor(self.channel_weights, dtype=torch.float32).view(
                1, -1, 1, 1
            ),
        )

    def forward(self, input, target):
        if input.dim() not in (4, 5) or target.dim() != input.dim():
            raise ValueError(
                "Weighted Gaussian reconstruction expects matching 4D or 5D "
                f"tensors, got input shape {tuple(input.shape)} and target "
                f"shape {tuple(target.shape)}."
            )
        if input.shape != target.shape:
            raise ValueError(
                "Decoder and trial-map target shapes must match exactly: "
                f"input={tuple(input.shape)}, target={tuple(target.shape)}."
            )
        if not input.is_floating_point() or not target.is_floating_point():
            raise TypeError(
                "Decoder and trial-map target must be floating-point tensors."
            )
        range_eps = 16 * torch.finfo(input.dtype).eps
        for tensor_name, tensor in (("decoder", input), ("target", target)):
            detached = tensor.detach()
            if not torch.isfinite(detached).all():
                raise FloatingPointError(
                    f"Trial-map {tensor_name} contains NaN or Inf before loss."
                )
            tensor_min, tensor_max = torch.aminmax(detached)
            if tensor_min < -range_eps or tensor_max > 1.0 + range_eps:
                raise FloatingPointError(
                    f"Trial-map {tensor_name} must be in [0,1] on each GPU "
                    f"replica, got range=[{tensor_min.item():.6g},"
                    f"{tensor_max.item():.6g}]."
                )
        if input.dim() == 5:
            batch_size, time_steps, channels, height, width = input.shape
            input_reshaped = input.reshape(
                batch_size * time_steps, channels, height, width
            )
            target_reshaped = target.reshape(
                batch_size * time_steps, channels, height, width
            )
        else:
            input_reshaped = input
            target_reshaped = target

        channel_count = input_reshaped.shape[1]
        weights = input_reshaped.new_tensor(self.channel_weights).reshape(-1)
        if weights.numel() < channel_count:
            raise ValueError(
                f"Expected at least {channel_count} channel weights, "
                f"got {weights.numel()}."
            )
        if (weights[:channel_count] < 0).any():
            raise ValueError("Channel weights must be non-negative.")

        total_loss = input_reshaped.new_zeros(())
        for channel in range(channel_count):
            target_channel = target_reshaped[:, channel:channel + 1]
            input_channel = input_reshaped[:, channel:channel + 1]

            if channel in self.channels_to_blur:
                kernel = getattr(self, f"kernel_{channel}").to(
                    device=input_reshaped.device,
                    dtype=input_reshaped.dtype,
                )
                padding = getattr(self, f"padding_{channel}")
                target_channel = torch.nn.functional.conv2d(
                    target_channel,
                    kernel,
                    padding=padding,
                )
                channel_max = target_channel.amax(
                    dim=(1, 2, 3), keepdim=True
                )
                target_channel = torch.where(
                    channel_max > 0,
                    target_channel / channel_max.clamp_min(
                        torch.finfo(target_channel.dtype).eps
                    ),
                    torch.zeros_like(target_channel),
                )
                target_channel = target_channel.clamp_(0.0, 1.0)

            channel_loss = torch.nn.functional.mse_loss(
                input_channel,
                target_channel,
                reduction="mean",
            )
            total_loss = total_loss + weights[channel] * channel_loss

        # 对通道取平均，与普通 MSE 对所有 B/T/C/H/W 元素取平均一致。
        return total_loss / channel_count


class CurriculumGaussianTarget_weighted_MSELoss(GaussianTarget_weighted_MSELoss):
    """
    GaussianTarget_weighted_MSELoss that gradually reduces kernel_size and sigma over epochs.
    Uses cosine annealing schedule.
    """
    def __init__(self, channels_to_blur=None, kernel_size=15, sigma=2.0, weights=None,
                 end_kernel_size=3, end_sigma=0.5, total_epochs=100):
        super(CurriculumGaussianTarget_weighted_MSELoss, self).__init__(
            channels_to_blur=channels_to_blur, kernel_size=kernel_size, sigma=sigma, weights=weights)

        # Store start values from the processed ones in super
        self.start_kernel_sizes = self.kernel_sizes
        self.start_sigmas = self.sigmas
        
        self.total_epochs = total_epochs
        self.current_epoch = 0

        # Process end_kernel_size
        if isinstance(end_kernel_size, int):
            self.end_kernel_sizes = [end_kernel_size] * len(self.channels_to_blur)
        else:
            assert len(end_kernel_size) == len(self.channels_to_blur), "end_kernel_size list must match channels_to_blur length"
            self.end_kernel_sizes = end_kernel_size
            
        # Process end_sigma
        if isinstance(end_sigma, (float, int)):
            self.end_sigmas = [float(end_sigma)] * len(self.channels_to_blur)
        else:
            assert len(end_sigma) == len(self.channels_to_blur), "end_sigma list must match channels_to_blur length"
            self.end_sigmas = end_sigma

    def set_epoch(self, epoch=None, feedback_max_epoch_ratio=None):
        import math
        if epoch is None:
            self.current_epoch += 1
        else:
            self.current_epoch = epoch
            
        ratio = feedback_max_epoch_ratio if feedback_max_epoch_ratio is not None else 1.0
        max_epochs_adjusted = self.total_epochs * ratio
        
        if self.current_epoch >= max_epochs_adjusted:
            factor = 0.0 # Target reached
        else:
            # Cosine decay: Starts at 1 (Epoch 0), ends at 0 (Epoch Max)
            factor = (1 + math.cos(math.pi * self.current_epoch / max_epochs_adjusted)) / 2
            
        for i, c in enumerate(self.channels_to_blur):
            start_k = self.start_kernel_sizes[i]
            end_k = self.end_kernel_sizes[i]
            
            # Update Kernel Size
            curr_k_float = end_k + (start_k - end_k) * factor
            curr_k = int(round(curr_k_float))
            if curr_k % 2 == 0:
                curr_k += 1
            curr_k = max(1, curr_k)
            
            start_s = self.start_sigmas[i]
            end_s = self.end_sigmas[i]
            
            # Update Sigma
            curr_s = end_s + (start_s - end_s) * factor
            
            # Update Buffer
            if hasattr(self, f'kernel_{c}'):
                # Keep existing device
                device = getattr(self, f'kernel_{c}').device
                # _create_kernel is from GaussianTargetMSELoss, self has it via MRO
                # Use _create_kernel from super (it only depends on torch operations)
                new_kernel = self._create_kernel(curr_k, curr_s).to(device)
                self.register_buffer(f'kernel_{c}', new_kernel)
                setattr(self, f'padding_{c}', curr_k // 2)

            # print(c)
            # print("current kernel size:", new_kernel.shape[-1])
            # print("current sigma:", curr_s)
        return
