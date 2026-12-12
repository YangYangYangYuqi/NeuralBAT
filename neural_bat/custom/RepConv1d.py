import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

class RepClassModule(nn.Module):
    def __init__(self):
        super(RepClassModule, self).__init__()

def conv_bn(in_channels, out_channels, kernel_size, stride, padding,
            groups=1, bias=False, domains=None):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv1d(
        in_channels=in_channels, out_channels=out_channels,
        kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=bias))
    if domains is not None:
        result.add_module('bn', MultiBatchNorm(num_features=out_channels, domains=domains))
    else:
        result.add_module('bn', nn.BatchNorm1d(num_features=out_channels))
    return result

def conv_bn_2d(in_channels, out_channels, kernel_size, stride, padding,
               groups=1, bias=False, domains=None):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv2d(
        in_channels=in_channels, out_channels=out_channels,
        kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=bias))
    if domains is not None:
        # 显式传入 nn.BatchNorm2d
        result.add_module('bn', MultiBatchNorm(num_features=out_channels, domains=domains, bn_class=nn.BatchNorm2d))
    else:
        result.add_module('bn', nn.BatchNorm2d(num_features=out_channels))
    return result

def conv_ln(in_channels, out_channels, out_dim, kernel_size, stride, padding, groups=1, bias=False):
    result = nn.Sequential()
    result.add_module('conv', nn.Conv1d(in_channels=in_channels, out_channels=out_channels,
                                                  kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=bias))
    # result.add_module('bn', nn.LayerNorm(normalized_shape=[out_channels, out_dim]))
    result.add_module('bn', nn.LayerNorm(normalized_shape=out_dim))
    return result

class RepVGGplusBlock1d(RepClassModule):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=False, padding_mode='zeros',
                 deploy=False,
                 use_post_se=False,
                 domains=None,
                 **kwargs
                 ):
        super(RepVGGplusBlock1d, self).__init__()
        self.deploy = deploy
        self.groups = groups
        self.in_channels = in_channels

        kernel_size=3
        padding=1
        stride=1
        # self.bias = bias
        # bias = True
        assert kernel_size == 3
        assert padding == 1

        if deploy:
            self.rbr_reparam = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                                      padding=padding, dilation=dilation, groups=groups, bias=True, padding_mode=padding_mode)
        else:
            if out_channels == in_channels and stride == 1:
                if domains is not None:
                    self.rbr_identity = MultiBatchNorm(num_features=out_channels, domains=domains)
                else:
                    self.rbr_identity = nn.BatchNorm1d(num_features=out_channels)
            else:
                self.rbr_identity = None
            self.rbr_dense = conv_bn(
                in_channels=in_channels, out_channels=out_channels,
                kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=bias,
                domains=domains,
            )
            padding_11 = padding - kernel_size // 2
            self.rbr_1x1 = conv_bn(
                in_channels=in_channels, out_channels=out_channels,
                kernel_size=1, stride=stride, padding=padding_11, groups=groups, bias=bias,
                domains=domains,
            )
            self.weight = self.rbr_dense[0].weight
            self.bias = self.rbr_dense[0].bias

    def forward(self, x, L2=None):

        if self.deploy:
            return self.rbr_reparam(x)

        out = self.rbr_dense(x)
        out += self.rbr_1x1(x)
        if self.rbr_identity is not None:
             out += self.rbr_identity(x)

        if L2 is not None:
            #   Custom L2
            t3 = (self.rbr_dense.bn.weight / ((self.rbr_dense.bn.running_var + self.rbr_dense.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()
            t1 = (self.rbr_1x1.bn.weight / ((self.rbr_1x1.bn.running_var + self.rbr_1x1.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()
            K3 = self.rbr_dense.conv.weight
            K1 = self.rbr_1x1.conv.weight

            l2_loss_circle = (K3 ** 2).sum() - (K3[:, :, 1:2, 1:2] ** 2).sum()
            eq_kernel = K3[:,:,1:2,1:2] * t3 + K1 * t1
            l2_loss_eq_kernel = (eq_kernel ** 2 / (t3 ** 2 + t1 ** 2)).sum()

            return out, L2 + l2_loss_circle + l2_loss_eq_kernel
        else:
            return out


    #   This func derives the equivalent kernel and bias in a DIFFERENTIABLE way.
    #   You can get the equivalent kernel and bias at any time and do whatever you want,
    #   for example, apply some penalties or constraints during training, just like you do to the other models.
    #   May be useful for quantization or pruning.
    def get_equivalent_kernel_bias(self):
        kernel3x1, bias3x1 = self._fuse_bn_tensor(self.rbr_dense)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.rbr_1x1)
        kernelid, biasid = self._fuse_bn_tensor(self.rbr_identity)
        return kernel3x1 + self._pad_1x1_to_3x1_tensor(kernel1x1) + kernelid, bias3x1 + bias1x1 + biasid

    def _pad_1x1_to_3x1_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            #   For the 1x1 or 3x3 branch
            kernel, running_mean, running_var, gamma, beta, eps = branch.conv.weight, branch.bn.running_mean, branch.bn.running_var, branch.bn.weight, branch.bn.bias, branch.bn.eps
            # 检查卷积层是否有偏置
            if hasattr(branch.conv, 'bias') and branch.conv.bias is not None:
                conv_bias = branch.conv.bias
            else:
                conv_bias = torch.zeros_like(beta)
        else:
            #   For the identity branch
            assert isinstance(branch, nn.BatchNorm1d)
            if not hasattr(self, 'id_tensor'):
                #   Construct and store the identity kernel in case it is used multiple times
                input_dim = self.in_channels // self.groups
                kernel_value = np.zeros((self.in_channels, input_dim, 3), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel, running_mean, running_var, gamma, beta, eps = self.id_tensor, branch.running_mean, branch.running_var, branch.weight, branch.bias, branch.eps
            conv_bias = torch.zeros_like(beta)
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1)
        return kernel * t, ((conv_bias - running_mean) * gamma / std) + beta

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        self.multiBN2BN()
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv1d(in_channels=self.rbr_dense.conv.in_channels,
                                     out_channels=self.rbr_dense.conv.out_channels,
                                     kernel_size=self.rbr_dense.conv.kernel_size, stride=self.rbr_dense.conv.stride,
                                     padding=self.rbr_dense.conv.padding, dilation=self.rbr_dense.conv.dilation,
                                     groups=self.rbr_dense.conv.groups, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        self.__delattr__('rbr_dense')
        self.__delattr__('rbr_1x1')
        if hasattr(self, 'rbr_identity'):
            self.__delattr__('rbr_identity')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True
        self.weight = self.rbr_reparam.weight
        self.bias = self.rbr_reparam.bias

    def multiBN2BN(self):
        if hasattr(self, 'rbr_identity') and isinstance(self.rbr_identity, MultiBatchNorm):
            self.rbr_identity = self.rbr_identity.bns[self.rbr_identity.current_domain]

        if hasattr(self, 'rbr_dense') and hasattr(self.rbr_dense, 'bn') and isinstance(self.rbr_dense.bn, MultiBatchNorm):
            self.rbr_dense.bn = self.rbr_dense.bn.bns[self.rbr_dense.bn.current_domain]

        if hasattr(self, 'rbr_1x1') and hasattr(self.rbr_1x1, 'bn') and isinstance(self.rbr_1x1.bn, MultiBatchNorm):
            self.rbr_1x1.bn = self.rbr_1x1.bn.bns[self.rbr_1x1.bn.current_domain]


# 用于layer norm
class RepVGGplusBlock1d_ln(RepClassModule):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=False, padding_mode='zeros',
                 deploy=False,
                 use_post_se=False,
                 out_dim=48,
                 **kwargs
                 ):
        super(RepVGGplusBlock1d_ln, self).__init__()
        self.deploy = deploy
        self.groups = groups
        self.in_channels = in_channels

        kernel_size=3
        padding=1
        stride=1
        # self.bias = bias
        # bias = True
        assert kernel_size == 3
        assert padding == 1

        if deploy:
            self.rbr_reparam = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                                      padding=padding, dilation=dilation, groups=groups, bias=True, padding_mode=padding_mode)
        else:
            if out_channels == in_channels and stride == 1:
                self.rbr_identity = nn.LayerNorm(normalized_shape=[out_channels, out_dim])
            else:
                self.rbr_identity = None
            self.rbr_dense = conv_ln(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=bias, out_dim=out_dim)
            padding_11 = padding - kernel_size // 2
            self.rbr_1x1 = conv_ln(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride, padding=padding_11, groups=groups, bias=bias, out_dim=out_dim)
            self.weight = self.rbr_dense[0].weight
            self.bias = self.rbr_dense[0].bias

    def forward(self, x, L2=None):

        if self.deploy:
            return self.rbr_reparam(x)

        out = self.rbr_dense(x)
        out += self.rbr_1x1(x)
        if self.rbr_identity is not None:
             out += self.rbr_identity(x)

        if L2 is not None:
            #   Custom L2
            t3 = (self.rbr_dense.bn.weight / ((self.rbr_dense.bn.running_var + self.rbr_dense.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()
            t1 = (self.rbr_1x1.bn.weight / ((self.rbr_1x1.bn.running_var + self.rbr_1x1.bn.eps).sqrt())).reshape(-1, 1, 1, 1).detach()
            K3 = self.rbr_dense.conv.weight
            K1 = self.rbr_1x1.conv.weight

            l2_loss_circle = (K3 ** 2).sum() - (K3[:, :, 1:2, 1:2] ** 2).sum()
            eq_kernel = K3[:,:,1:2,1:2] * t3 + K1 * t1
            l2_loss_eq_kernel = (eq_kernel ** 2 / (t3 ** 2 + t1 ** 2)).sum()

            return out, L2 + l2_loss_circle + l2_loss_eq_kernel
        else:
            return out


    #   This func derives the equivalent kernel and bias in a DIFFERENTIABLE way.
    #   You can get the equivalent kernel and bias at any time and do whatever you want,
    #   for example, apply some penalties or constraints during training, just like you do to the other models.
    #   May be useful for quantization or pruning.
    def get_equivalent_kernel_bias(self):
        kernel3x1, bias3x1 = self._fuse_bn_tensor(self.rbr_dense)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.rbr_1x1)
        kernelid, biasid = self._fuse_bn_tensor(self.rbr_identity)
        return kernel3x1 + self._pad_1x1_to_3x1_tensor(kernel1x1) + kernelid, bias3x1 + bias1x1 + biasid

    def _pad_1x1_to_3x1_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            #   For the 1x1 or 3x3 branch
            kernel, running_mean, running_var, gamma, beta, eps = branch.conv.weight, branch.bn.running_mean, branch.bn.running_var, branch.bn.weight, branch.bn.bias, branch.bn.eps
            # 检查卷积层是否有偏置
            if hasattr(branch.conv, 'bias') and branch.conv.bias is not None:
                conv_bias = branch.conv.bias
            else:
                conv_bias = torch.zeros_like(beta)
        else:
            #   For the identity branch
            assert isinstance(branch, nn.LayerNorm)
            if not hasattr(self, 'id_tensor'):
                #   Construct and store the identity kernel in case it is used multiple times
                input_dim = self.in_channels // self.groups
                kernel_value = np.zeros((self.in_channels, input_dim, 3), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel, running_mean, running_var, gamma, beta, eps = self.id_tensor, branch.running_mean, branch.running_var, branch.weight, branch.bias, branch.eps
            conv_bias = torch.zeros_like(beta)
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1)
        return kernel * t, ((conv_bias - running_mean) * gamma / std) + beta

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv1d(in_channels=self.rbr_dense.conv.in_channels,
                                     out_channels=self.rbr_dense.conv.out_channels,
                                     kernel_size=self.rbr_dense.conv.kernel_size, stride=self.rbr_dense.conv.stride,
                                     padding=self.rbr_dense.conv.padding, dilation=self.rbr_dense.conv.dilation,
                                     groups=self.rbr_dense.conv.groups, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        self.__delattr__('rbr_dense')
        self.__delattr__('rbr_1x1')
        if hasattr(self, 'rbr_identity'):
            self.__delattr__('rbr_identity')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True
        self.weight = self.rbr_reparam.weight
        self.bias = self.rbr_reparam.bias


class linear_bn(nn.Module):
    def __init__(self, in_features, out_features, out_channels,
                 bias=False, flatten_input=True, domains=None,
                 **kwargs):
        super(linear_bn, self).__init__()
        self.flatten_input=flatten_input
        self.linear = nn.Linear(in_features=in_features, out_features=out_features, bias=bias, **kwargs)
        if domains is not None:
            self.bn = MultiBatchNorm(num_features=out_channels, domains=domains, **kwargs)
        else:
            self.bn = nn.BatchNorm1d(num_features=out_channels, **kwargs)
        if out_features==out_channels or out_channels==1:
            self.output_shape=out_channels
        else:
            self.output_shape = (out_channels, int(out_features/out_channels))

    def forward(self, x):
        if self.flatten_input:
            shp = x.shape
            x = x.reshape(shp[:1] + (-1,))
        x = self.linear(x)
        if isinstance(self.output_shape,tuple):
            x = x.reshape(x.shape[0], self.output_shape[0], self.output_shape[1])
        x = self.bn(x)
        return x

class linear_reshape(nn.Module):
    def __init__(self, in_features, out_features, out_channels,
                 bias=False, flatten_input=True, **kwargs):
        super(linear_reshape, self).__init__()
        self.flatten_input=flatten_input
        self.linear = nn.Linear(in_features=in_features, out_features=out_features, bias=bias, **kwargs)
        if out_features==out_channels:
            self.output_shape=out_channels
        else:
            self.output_shape = (out_channels, int(out_features/out_channels))

        self.weight = self.linear.weight
        self.bias = self.linear.bias

    def forward(self, x):
        if self.flatten_input:
            shp = x.shape
            x = x.reshape(shp[:1] + (-1,))
        x = self.linear(x)
        if isinstance(self.output_shape,tuple) and self.output_shape[0]!=1:
            x = x.reshape(x.shape[0], self.output_shape[0], self.output_shape[1])
        return x

# 重参数线性层
class RepVGGLinearBlock1d(RepClassModule):

    def __init__(self, in_features, out_features, out_channels,
                 bias=False, flatten_input=True, deploy=False, identity=True,
                 domains=None,
                 **kwargs):
        super(RepVGGLinearBlock1d, self).__init__()

        self.deploy = deploy
        self.in_features = in_features
        self.out_features = out_features
        self.out_channels = out_channels
        self.flatten_input = flatten_input

        if deploy:
            self.rbr_reparam = nn.Linear(in_features=in_features, out_features=out_features, bias=bias)
        else:
            if in_features == out_features and identity:
                if domains is not None:
                    self.rbr_identity = MultiBatchNorm(num_features=out_channels, domains=domains, **kwargs)
                else:
                    self.rbr_identity = nn.BatchNorm1d(num_features=out_channels, **kwargs)
            else:
                self.rbr_identity = None
            self.rbr_dense = linear_bn(in_features=in_features, out_features=out_features, out_channels=out_channels, bias=bias, domains=domains, **kwargs)

            self.weight = self.rbr_dense.linear.weight
            self.bias = self.rbr_dense.linear.bias

    def forward(self, x, L2=None):
        # if self.flatten_input:
        #     shp = x.shape
        #     x = x.reshape(shp[:1] + (-1,))

        if self.deploy:
            return self.rbr_reparam(x)

        out = self.rbr_dense(x)
        if self.rbr_identity is not None:
             out += self.rbr_identity(x)

        return out

    def get_equivalent_weight_bias(self):
        op_weight, op_bias = self._fuse_bn_tensor(self.rbr_dense)
        id_weight, id_bias = self._fuse_bn_tensor(self.rbr_identity)
        return op_weight+id_weight, op_bias+id_bias

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0

        if isinstance(branch, linear_bn):
            weight = branch.linear.weight
            bias = branch.linear.bias
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        else:
            if not isinstance(branch, nn.BatchNorm1d):
                raise TypeError(f"Unsupported identity branch type: {type(branch)!r}")
            if self.in_features != self.out_features:
                raise ValueError(
                    "The identity branch requires in_features == out_features, "
                    f"got {self.in_features} and {self.out_features}."
                )
            if not hasattr(self, 'id_tensor'):
                self.id_tensor = torch.eye(
                    self.out_features,
                    self.in_features,
                    device=branch.weight.device,
                    dtype=branch.weight.dtype,
                )
            weight = self.id_tensor.to(
                device=branch.weight.device,
                dtype=branch.weight.dtype,
            )
            bias = torch.zeros(
                self.out_features,
                device=branch.weight.device,
                dtype=branch.weight.dtype,
            )
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps

        target_features = weight.shape[0]

        def expand_channel_vector(vector, name):
            if vector.shape[0] == target_features:
                return vector
            if target_features % vector.shape[0] != 0:
                raise ValueError(
                    f"Cannot expand {name} from {vector.shape[0]} channels "
                    f"to {target_features} flattened features."
                )
            return vector.repeat_interleave(target_features // vector.shape[0])

        if bias is None:
            bias = torch.zeros(
                target_features,
                device=weight.device,
                dtype=weight.dtype,
            )
        else:
            bias = expand_channel_vector(bias, 'linear bias')
        running_mean = expand_channel_vector(running_mean, 'running_mean')
        running_var = expand_channel_vector(running_var, 'running_var')
        gamma = expand_channel_vector(gamma, 'gamma')
        beta = expand_channel_vector(beta, 'beta')

        std = (running_var + eps).sqrt()
        scale = (gamma / std).reshape(-1, 1)
        return weight * scale, beta + (bias - running_mean) * gamma / std

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        self.multiBN2BN()
        weight, bias = self.get_equivalent_weight_bias()
        self.rbr_reparam = linear_reshape(
            in_features=self.in_features, out_features=self.out_features,
            out_channels=self.out_channels,
            bias=True)

        self.rbr_reparam.weight.data = weight
        self.rbr_reparam.bias.data = bias
        self.__delattr__('rbr_dense')
        if hasattr(self, 'rbr_identity'):
            self.__delattr__('rbr_identity')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True
        self.weight = self.rbr_reparam.weight
        self.bias = self.rbr_reparam.bias

    def multiBN2BN(self):
        if hasattr(self, 'rbr_identity') and isinstance(self.rbr_identity, MultiBatchNorm):
            self.rbr_identity = self.rbr_identity.bns[self.rbr_identity.current_domain]

        if hasattr(self, 'rbr_dense') and hasattr(self.rbr_dense, 'bn') and isinstance(self.rbr_dense.bn, MultiBatchNorm):
            self.rbr_dense.bn = self.rbr_dense.bn.bns[self.rbr_dense.bn.current_domain]



# 支持多个卷积核，注意，outputgroup仅针对输出分组
class RepVGGplusBlock1dV2(RepClassModule):

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=False, padding_mode='zeros',
                 deploy=False,
                 use_post_se=False,
                 out_groups=1,
                 domains=None,
                 **kwargs
                 ):
        super(RepVGGplusBlock1dV2, self).__init__()
        self.deploy = deploy
        self.groups = groups
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.out_groups = out_groups  # 用于输出分组，比如qkv合并为1个卷积层时

        # assert stride == 1, "stride must be 1"
        # padding=1
        assert kernel_size % 2 != 0, "kernel_size must be odd"
        assert dilation == 1, "dilation must be 1"
        self.padding = padding = (kernel_size - 1) // 2

        if deploy:
            self.rbr_reparam = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                                      padding=padding, dilation=dilation, groups=groups, bias=True, padding_mode=padding_mode)
        else:
            self.model = nn.ModuleList()

            if out_channels == in_channels * out_groups and stride == 1:
                if domains is not None:
                    rbr_identity = MultiBatchNorm(num_features=in_channels, domains=domains)
                else:
                    rbr_identity = nn.BatchNorm1d(num_features=in_channels)
                self.model.append(rbr_identity)
                self.identity = True
            else:
                rbr_identity = None
                self.identity = False

            for k_size in range(1, kernel_size+1, 2):
            # for k_size in range(1, kernel_size, 2):
                padding_k = (k_size - 1) // 2
                self.model.append(
                    conv_bn(in_channels=in_channels, out_channels=out_channels,
                        kernel_size=k_size, stride=stride,
                        padding=padding_k, groups=groups, bias=bias,
                        domains=domains,
                            ))

            self.weight = self.model[-1][0].weight
            self.bias = self.model[-1][0].bias

    def forward(self, x, L2=None):

        if self.deploy:
            return self.rbr_reparam(x)

        out=0
        if self.out_groups==1:
            for i, m in enumerate(self.model):
                if i == 0:
                    out = m(x)
                else:
                    out += m(x)
        else:
            if self.identity:
                id_out = self.model[0](x)
                if len(self.model) > 1:
                    out = self.model[1](x)
                    for m in self.model[2:]:
                        out += m(x)
                    out += id_out.repeat(1, self.out_groups, 1)
                # else: # Only identity exists? unexpected but safe
                #      out = id_out.repeat(1, self.out_groups, 1)
            else:
                for i, m in enumerate(self.model):
                    if i == 0:
                        out = m(x)
                    else:
                        out += m(x)

        return out

    #   This func derives the equivalent kernel and bias in a DIFFERENTIABLE way.
    #   You can get the equivalent kernel and bias at any time and do whatever you want,
    #   for example, apply some penalties or constraints during training, just like you do to the other models.
    #   May be useful for quantization or pruning.
    def get_equivalent_kernel_bias(self):
        k=[]
        b=[]
        for m in self.model:
            kernel, bias = self._fuse_bn_tensor(m)
            kernel=self._pad_to_kernel_size_tensor(kernel)
            k.append(kernel)
            b.append(bias)
        return torch.sum(torch.stack(k), dim=0), torch.sum(torch.stack(b), dim=0)

        # kernel3x1, bias3x1 = self._fuse_bn_tensor(self.rbr_dense)
        # kernel1x1, bias1x1 = self._fuse_bn_tensor(self.rbr_1x1)
        # kernelid, biasid = self._fuse_bn_tensor(self.rbr_identity)
        # return kernel3x1 + self._pad_1x1_to_3x1_tensor(kernel1x1) + kernelid, bias3x1 + bias1x1 + biasid

    def _pad_to_kernel_size_tensor(self, kernel):
        if kernel is None:
            return 0
        else:
            current_size = kernel.shape[-1]
            if current_size >= self.kernel_size:
                return kernel

            total_padding = self.kernel_size - current_size
            pad_left = total_padding // 2
            pad_right = total_padding - pad_left

            return torch.nn.functional.pad(kernel, [pad_left, pad_right])

    def _pad_1x1_to_3x1_tensor(self, kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return torch.nn.functional.pad(kernel1x1, [1, 1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            #   For the 1x1 or 3x3 branch
            kernel, running_mean, running_var, gamma, beta, eps = branch.conv.weight, branch.bn.running_mean, branch.bn.running_var, branch.bn.weight, branch.bn.bias, branch.bn.eps
            # 检查卷积层是否有偏置
            if hasattr(branch.conv, 'bias') and branch.conv.bias is not None:
                conv_bias = branch.conv.bias
            else:
                conv_bias = torch.zeros_like(beta)
        else:
            #   For the identity branch
            assert isinstance(branch, nn.BatchNorm1d)
            if not hasattr(self, 'id_tensor'):
                #   Construct and store the identity kernel in case it is used multiple times
                input_dim = self.in_channels // self.groups
                kernel_value = np.zeros((self.in_channels, input_dim, 3), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel, running_mean, running_var, gamma, beta, eps = self.id_tensor, branch.running_mean, branch.running_var, branch.weight, branch.bias, branch.eps
            conv_bias = torch.zeros_like(beta)
                        # if self.out_groups != 1:
            #     #   如果是分组输出，需要将kernel和bias进行分组处理，这个部分维度可能有点问题
            #     kernel = kernel.repeat(1, self.out_groups, 1)
            #     conv_bias = conv_bias.repeat(self.out_groups)
            #     running_mean = running_mean.repeat(self.out_groups)
            #     running_var = running_var.repeat(self.out_groups)
            #     gamma = gamma.repeat(self.out_groups)
            #     beta = beta.repeat(self.out_groups)
            #     eps = eps.repeat(self.out_groups)

        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1)
        return kernel * t, ((conv_bias - running_mean) * gamma / std) + beta

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        self.multiBN2BN()
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv1d(in_channels=self.in_channels,
                                     out_channels=self.out_channels,
                                     kernel_size=self.kernel_size,
                                     stride=self.model[-1].conv.stride,
                                     padding=self.padding, dilation=1,
                                     groups=1, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        self.__delattr__('model')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True
        self.weight = self.rbr_reparam.weight
        self.bias = self.rbr_reparam.bias

    def multiBN2BN(self):
        for i, m in enumerate(self.model):
            if isinstance(m, MultiBatchNorm):
                self.model[i] = m.bns[m.current_domain]
            elif isinstance(m, nn.Sequential):
                if hasattr(m, 'bn') and isinstance(m.bn, MultiBatchNorm):
                    m.bn = m.bn.bns[m.bn.current_domain]

class RepVGGplusBlock2dV2(RepClassModule):
    """
    RepVGGplusBlock 的 2D 版本。
    """

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=False, padding_mode='zeros',
                 deploy=False,
                 use_post_se=False,
                 out_groups=1,
                 domains=None,
                 **kwargs
                 ):
        super(RepVGGplusBlock2dV2, self).__init__()
        self.deploy = deploy
        self.groups = groups
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.out_groups = out_groups
        self.stride = stride

        # 2D 场景下通常 kernel_size 为奇数 (e.g. 3, 5, 7)
        assert kernel_size % 2 != 0, "kernel_size must be odd"
        assert dilation == 1, "dilation must be 1"
        self.padding = padding = (kernel_size - 1) // 2

        if deploy:
            self.rbr_reparam = nn.Conv2d(in_channels=in_channels, out_channels=out_channels,
                                         kernel_size=kernel_size, stride=stride,
                                         padding=padding, dilation=dilation, groups=groups, bias=True,
                                         padding_mode=padding_mode)
        else:
            self.model = nn.ModuleList()

            # Identity branch
            if out_channels == in_channels * out_groups and stride == 1:
                if domains is not None:
                    # 使用 2D BN
                    rbr_identity = MultiBatchNorm(num_features=in_channels, domains=domains, bn_class=nn.BatchNorm2d)
                else:
                    rbr_identity = nn.BatchNorm2d(num_features=in_channels)
                self.model.append(rbr_identity)
                self.identity = True
            else:
                rbr_identity = None
                self.identity = False

            # Multi-branch convolutions (e.g. 1x1, 3x3...)
            for k_size in range(1, kernel_size + 1, 2):
                padding_k = (k_size - 1) // 2
                self.model.append(
                    conv_bn_2d(in_channels=in_channels, out_channels=out_channels,
                               kernel_size=k_size, stride=stride,
                               padding=padding_k, groups=groups, bias=bias,
                               domains=domains))

            # 用于后续引用的便利属性
            if hasattr(self.model[-1][0], 'weight'):
                self.weight = self.model[-1][0].weight
                self.bias = self.model[-1][0].bias

    def forward(self, x, L2=None):
        if self.deploy:
            return self.rbr_reparam(x)

        out = 0
        if self.out_groups == 1:
            for i, m in enumerate(self.model):
                if i == 0:
                    out = m(x)
                else:
                    out += m(x)
        else:
            if self.identity:
                id_out = self.model[0](x)
                if len(self.model) > 1:
                    out = self.model[1](x)
                    for m in self.model[2:]:
                        out += m(x)
                    # 2D repeat: (N, C, H, W) -> repeat on dim 1
                    out += id_out.repeat(1, self.out_groups, 1, 1)
            else:
                for i, m in enumerate(self.model):
                    if i == 0:
                        out = m(x)
                    else:
                        out += m(x)

        return out

    def get_equivalent_kernel_bias(self):
        k = []
        b = []
        for m in self.model:
            kernel, bias = self._fuse_bn_tensor(m)
            kernel = self._pad_to_kernel_size_tensor(kernel)
            k.append(kernel)
            b.append(bias)
        return torch.sum(torch.stack(k), dim=0), torch.sum(torch.stack(b), dim=0)

    def _pad_to_kernel_size_tensor(self, kernel):
        if kernel is None:
            return 0
        else:
            # 2D Kernel shape: (Out, In, H, W)
            k_h = kernel.shape[2]
            k_w = kernel.shape[3]

            if k_h == self.kernel_size and k_w == self.kernel_size:
                return kernel

            # 假设只处理方形卷积核的各种尺寸混合
            pad_h = self.kernel_size - k_h
            pad_w = self.kernel_size - k_w

            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top

            # pad 顺序: (left, right, top, bottom)
            return torch.nn.functional.pad(kernel, [pad_left, pad_right, pad_top, pad_bottom])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, nn.Sequential):
            # For conv branches
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps

            if hasattr(branch.conv, 'bias') and branch.conv.bias is not None:
                conv_bias = branch.conv.bias
            else:
                conv_bias = torch.zeros_like(beta)
        else:
            # For identity branch (BatchNorm2d or MultiBatchNorm with 2D)
            # 这里检查是否是 MultiBatchNorm 并获取当前 domain 的 BN，或者直接是 BN
            if isinstance(branch, MultiBatchNorm):
                bn_module = branch.bns[branch.current_domain]
            else:
                bn_module = branch

            assert isinstance(bn_module, nn.BatchNorm2d)

            if not hasattr(self, 'id_tensor'):
                # 构建 2D identity kernel (1x1 conv)
                input_dim = self.in_channels // self.groups
                # Shape: (In_channels, Input_dim_per_group, 1, 1)
                kernel_value = np.zeros((self.in_channels, input_dim, 1, 1), dtype=np.float32)
                for i in range(self.in_channels):
                    kernel_value[i, i % input_dim, 0, 0] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(bn_module.weight.device)

            kernel = self.id_tensor
            running_mean = bn_module.running_mean
            running_var = bn_module.running_var
            gamma = bn_module.weight
            beta = bn_module.bias
            eps = bn_module.eps
            conv_bias = torch.zeros_like(beta)

        std = (running_var + eps).sqrt()
        # 2D 广播: (C, 1, 1, 1)
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, ((conv_bias - running_mean) * gamma / std) + beta

    def switch_to_deploy(self):
        if hasattr(self, 'rbr_reparam'):
            return
        self.multiBN2BN()
        kernel, bias = self.get_equivalent_kernel_bias()
        self.rbr_reparam = nn.Conv2d(in_channels=self.in_channels,
                                     out_channels=self.out_channels,
                                     kernel_size=self.kernel_size,
                                     stride=self.model[-1].conv.stride,
                                     padding=self.padding, dilation=1,
                                     groups=1, bias=True)
        self.rbr_reparam.weight.data = kernel
        self.rbr_reparam.bias.data = bias
        self.__delattr__('model')
        if hasattr(self, 'id_tensor'):
            self.__delattr__('id_tensor')
        self.deploy = True
        self.weight = self.rbr_reparam.weight
        self.bias = self.rbr_reparam.bias

    def multiBN2BN(self):
        for i, m in enumerate(self.model):
            if isinstance(m, MultiBatchNorm):
                self.model[i] = m.bns[m.current_domain]
            elif isinstance(m, nn.Sequential):
                if hasattr(m, 'bn') and isinstance(m.bn, MultiBatchNorm):
                    m.bn = m.bn.bns[m.bn.current_domain]

class MultiBatchNorm(nn.Module):
    """
    支持多被试/多领域的 Batch Normalization 层。
    使用 ModuleDict 以支持通过名称切换，并支持动态添加。
    """
    def __init__(self, num_features, domains=None, bn_class=nn.BatchNorm1d, **kwargs):
        """
        Args:
            num_features: 输入特征维度
            domains: 初始的 domain 列表 (list of strings)，也可以是 None。如果是 int，则创建对应数量的数字索引 domain。
            bn_class: BN 类
            **kwargs: 传递给 BN 的参数
        """
        super().__init__()
        self.num_features = num_features
        self.bn_class = bn_class
        self.bn_kwargs = kwargs
        self.bns = nn.ModuleDict()
        self.current_domain = None
        
        if domains is not None:
            # 兼容性处理：如果传入的是整数，转换为字符串索引列表
            if isinstance(domains, int):
                domains = [str(i) for i in range(domains)]
            
            for domain in domains:
                self.add_domain(domain)

                
    def add_domain(self, domain):
        """动态添加一个新的 domain (被试)，并使用现有被试参数的平均值进行初始化"""
        domain = str(domain)
        if domain not in self.bns:
            # 创建新的 BN 层
            new_bn = self.bn_class(self.num_features, **self.bn_kwargs)
            
            # 如果已经存在其他 domain，计算现有参数的平均值
            if len(self.bns) > 0:
                with torch.no_grad():
                    # 初始化累加器
                    sum_weight = 0
                    sum_bias = 0
                    sum_running_mean = 0
                    sum_running_var = 0
                    n = 0
                    
                    for bn in self.bns.values():
                        n += 1
                        if new_bn.weight is not None and bn.weight is not None:
                            sum_weight += bn.weight
                        if new_bn.bias is not None and bn.bias is not None:
                            sum_bias += bn.bias
                        sum_running_mean += bn.running_mean
                        sum_running_var += bn.running_var
                    
                    # 应用平均值
                    if n > 0:
                        if new_bn.weight is not None:
                            new_bn.weight.copy_(sum_weight / n)
                        if new_bn.bias is not None:
                            new_bn.bias.copy_(sum_bias / n)
                        new_bn.running_mean.copy_(sum_running_mean / n)
                        new_bn.running_var.copy_(sum_running_var / n)

            # 将 BN 层注册到 ModuleDict
            self.bns[domain] = new_bn
            
            # 如果是第一个添加的 domain，默认选中它
            if self.current_domain is None:
                self.current_domain = domain
                
    def set_domain(self, domain):
        """切换当前使用的 domain (被试)"""
        domain = str(domain)
        if domain not in self.bns:
            raise ValueError(f"Domain '{domain}' not found. Available domains: {list(self.bns.keys())}")
        self.current_domain = domain

    def forward(self, x):
        if self.current_domain is None:
             raise RuntimeError("No domain selected or added in MultiBatchNorm.")
        # 使用当前选定的 BN 层
        return self.bns[self.current_domain](x)


class RepConv2dToLinear(nn.Module):
    def __init__(self, in_channels, out_features, intermediate_channels, kernel_size, img_size,
                 stride=1, padding=0, dilation=1, groups=1, bias=False, deploy=False, use_checkpoint=False):
        """
        参数:
            in_channels: 输入图片通道数 (如 1)
            out_features: 最终输出的特征维度 (即Linear层的输出)
            intermediate_channels: 中间Conv层的卷积核数量
            kernel_size: 卷积核大小
            img_size: 输入图片大小 (H, W)，必须固定，例如 (400, 400)
            use_checkpoint: 是否使用梯度检查点优化显存 (默认 False)
        """
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.deploy = deploy
        self.img_size = img_size
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)

        self.in_channels = in_channels
        self.out_features = out_features
        self.intermediate_channels = intermediate_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

        # 计算卷积输出后的特征图尺寸 (H_out, W_out)
        h, w = self.img_size
        self.h_out = (h + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        self.w_out = (w + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1

        # 计算 Flatten 后的维度
        self.flat_size = intermediate_channels * self.h_out * self.w_out
        self.input_flat_size = in_channels * h * w

        if deploy:
            # 部署模式：只有一个巨大的 Linear 层
            self.rbr_reparam = nn.Linear(self.input_flat_size, out_features)
        else:
            # 训练模式：Conv2d -> BN -> Flatten -> Linear -> BN
            # 注意：中间不能有 ReLU
            self.conv = nn.Conv2d(in_channels, intermediate_channels, kernel_size,
                                  stride=stride, padding=padding, dilation=dilation,
                                  groups=groups, bias=self.bias)  # 通常 Conv 后接 BN 所以 bias 可以关，这里为了演示方便设为 True
            self.bn_conv = nn.BatchNorm2d(intermediate_channels)

            self.linear = nn.Linear(self.flat_size, out_features, bias=False)
            self.bn_lin = nn.BatchNorm1d(out_features)

            self.weight = self.conv.weight
            self.bias = self.conv.bias

    def forward(self, x):
        if self.deploy:
            # 部署时，输入需要先展平
            if x.dim() == 4:
                b = x.shape[0]
                x = x.reshape(b, -1)
            return self.rbr_reparam(x)

        # 训练时前向传播
        if self.use_checkpoint and self.training and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(self._forward_impl, x)
        
        return self._forward_impl(x)

    def _forward_impl(self, x):
        out = self.conv(x)
        out = self.bn_conv(out)

        # Flatten
        out = out.reshape(out.size(0), -1)

        out = self.linear(out)
        out = self.bn_lin(out)
        return out

    def switch_to_deploy(self):
        if self.deploy:
            return

        print("正在合并 Conv+BN 和 Linear+BN...")

        # 1. 融合 Conv 和 BN_conv
        w_conv, b_conv = self._fuse_bn_tensor(self.conv, self.bn_conv)

        # 2. 融合 Linear 和 BN_lin
        w_lin, b_lin = self._fuse_bn_tensor(self.linear, self.bn_lin)

        # 3. 将 Conv 权重融合进 Linear 权重
        # w_lin 的形状是 (out_features, dim_flat) = (out_features, inter_channels * h_out * w_out)
        # 我们将其 Reshape 回 (out_features, inter_channels, h_out, w_out)
        w_lin_reshaped = w_lin.reshape(self.out_features, self.intermediate_channels, self.h_out, self.w_out)

        # 使用转置卷积计算等效权重的核心技巧
        # 相当于把 Linear 的权重当做输入，反向通过卷积层求梯度
        # F.conv_transpose2d 的权重形状是 (in_channels, out_channels/groups, k, k)
        # 这里的 w_conv 形状是 (inter_channels, in_channels/groups, k, k)，正是我们需要的
        w_fuse = F.conv_transpose2d(
            w_lin_reshaped,
            w_conv,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups
        )
        # w_fuse 的形状现在是 (out_features, in_channels, H_in, W_in)
        # 展平为 Linear 权重 (out_features, in_channels * H_in * W_in)
        w_fuse_flat = w_fuse.reshape(self.out_features, -1)

        # 4. 计算等效 Bias
        # 这一步比较微妙，因为 Conv 的 Bias 会被广播到整个特征图，然后再经过 Linear

        # 构造 Conv 偏置的广播图
        bias_map = b_conv.reshape(1, self.intermediate_channels, 1, 1).repeat(1, 1, self.h_out, self.w_out)
        bias_vec = bias_map.reshape(1, -1)  # Flatten

        # 通过 Linear 层计算 Conv Bias 产生的偏移
        # bias_offset = (w_lin @ bias_vec.T).squeeze() # 或者如下
        bias_offset = F.linear(bias_vec, w_lin).squeeze()

        # 最终 Bias = Linear 自身的 Bias + Conv Bias 经过线性变换后的值
        b_fuse = b_lin + bias_offset

        # 5. 创建部署用的 Linear 层并赋值
        self.rbr_reparam = nn.Linear(self.input_flat_size, self.out_features)
        self.rbr_reparam.weight.data = w_fuse_flat
        self.rbr_reparam.bias.data = b_fuse

        # 删除旧层以释放内存
        del self.conv, self.bn_conv, self.linear, self.bn_lin
        self.deploy = True
        print(f"融合完成。新 Linear 层参数形状: {w_fuse_flat.shape}")

    def _fuse_bn_tensor(self, layer, bn):
        """通用的层+BN融合工具"""
        kernel = layer.weight
        if isinstance(layer, nn.Conv2d):
            running_mean = bn.running_mean
            running_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps
        elif isinstance(layer, nn.Linear):
            # Linear层处理逻辑类似
            running_mean = bn.running_mean
            running_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps

        std = (running_var + eps).sqrt()
        t = (gamma / std)

        if isinstance(layer, nn.Conv2d):
            t = t.reshape(-1, 1, 1, 1)  # 适配 Conv 权重形状
            if layer.bias is not None:
                bias = layer.bias
            else:
                bias = torch.zeros(kernel.shape[0], device=kernel.device)
            # 融合 Bias: bn.beta + (conv.bias - bn.mean) * bn.gamma / bn.std
            fused_bias = beta + (bias - running_mean) * gamma / std
            fused_kernel = kernel * t

        else:  # Linear
            t = t.reshape(-1, 1)  # 适配 Linear 权重形状 (out, in) 的 out 维度
            if layer.bias is not None:
                bias = layer.bias
            else:
                bias = torch.zeros(kernel.shape[0], device=kernel.device)
            fused_bias = beta + (bias - running_mean) * gamma / std
            fused_kernel = kernel * t

        return fused_kernel, fused_bias

class RepConv1dToLinear(nn.Module):
    def __init__(self, in_channels, out_features, intermediate_channels, kernel_size, seq_len,
                 stride=1, padding=0, dilation=1, groups=1, bias=False, deploy=False):
        """
        参数:
            in_channels: 输入通道数 (如神经元数量)
            out_features: 最终输出维度
            intermediate_channels: 卷积中间通道数
            kernel_size: 卷积核大小
            seq_len: 输入序列长度 (固定)
        """
        super().__init__()
        self.deploy = deploy
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.out_features = out_features
        self.intermediate_channels = intermediate_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        # 计算卷积后的序列长度
        self.l_out = (seq_len + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
        self.flat_size = intermediate_channels * self.l_out
        self.input_flat_size = in_channels * seq_len

        if deploy:
            self.rbr_reparam = nn.Linear(self.input_flat_size, out_features)
        else:
            self.conv = nn.Conv1d(in_channels, intermediate_channels, kernel_size,
                                  stride=stride, padding=padding, dilation=dilation,
                                  groups=groups, bias=bias)
            self.bn_conv = nn.BatchNorm1d(intermediate_channels)
            self.linear = nn.Linear(self.flat_size, out_features, bias=False)
            self.bn_lin = nn.BatchNorm1d(out_features)

            self.weight = self.conv.weight
            self.bias = self.conv.bias

    def forward(self, x):
        if self.deploy:
            if x.dim() == 3:  # (Batch, C, L) -> (Batch, C*L)
                x = x.reshape(x.shape[0], -1)
            return self.rbr_reparam(x)

        out = self.conv(x)
        out = self.bn_conv(out)
        out = out.reshape(out.size(0), -1)
        out = self.linear(out)
        out = self.bn_lin(out)
        return out

    def switch_to_deploy(self):
        if self.deploy: return

        # 1. 融合 BN
        w_conv, b_conv = self._fuse_bn_tensor(self.conv, self.bn_conv)
        w_lin, b_lin = self._fuse_bn_tensor(self.linear, self.bn_lin)

        # 2. 权重合并:
        # w_lin 原形状: (out_features, inter_channels * l_out)
        # 重塑为: (out_features, inter_channels, l_out)
        w_lin_reshaped = w_lin.reshape(self.out_features, self.intermediate_channels, self.l_out)

        # 使用 conv_transpose1d 将卷积核权重逆向映射回输入长度
        w_fuse = F.conv_transpose1d(
            w_lin_reshaped,
            w_conv,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups
        )
        # w_fuse 形状: (out_features, in_channels, seq_len)
        w_fuse_flat = w_fuse.reshape(self.out_features, -1)

        # 3. 偏置合并
        # b_conv 是 (inter_channels,)，先广播到卷积输出特征图
        bias_map = b_conv.reshape(1, self.intermediate_channels, 1).repeat(1, 1, self.l_out)
        bias_vec = bias_map.reshape(1, -1)
        # 计算卷积偏置经过线性层后的偏移
        bias_offset = F.linear(bias_vec, w_lin).squeeze()
        b_fuse = b_lin + bias_offset

        # 4. 替换层
        self.rbr_reparam = nn.Linear(self.input_flat_size, self.out_features)
        self.rbr_reparam.weight.data = w_fuse_flat
        self.rbr_reparam.bias.data = b_fuse

        del self.conv, self.bn_conv, self.linear, self.bn_lin
        self.deploy = True

    def _fuse_bn_tensor(self, layer, bn):
        kernel = layer.weight
        running_mean, running_var, gamma, beta, eps = bn.running_mean, bn.running_var, bn.weight, bn.bias, bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std)

        if isinstance(layer, nn.Conv1d):
            t = t.reshape(-1, 1, 1)
            bias = layer.bias if layer.bias is not None else torch.zeros(kernel.shape[0], device=kernel.device)
        else:  # Linear
            t = t.reshape(-1, 1)
            bias = layer.bias if layer.bias is not None else torch.zeros(kernel.shape[0], device=kernel.device)

        fused_kernel = kernel * t
        fused_bias = beta + (bias - running_mean) * gamma / std
        return fused_kernel, fused_bias




