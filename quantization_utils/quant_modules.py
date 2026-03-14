import torch.nn as nn
import torch.nn.functional as fac
from .quant_utils import *


class QuantAct(nn.Module):
    def __init__(self, activation_bit=8, act_range_momentum=0.95, running_stat=True, per_channel=False, quant_mode="symmetric"):
        super(QuantAct, self).__init__()
        self.activation_bit = activation_bit
        self.act_range_momentum = act_range_momentum  # 这里S要是是W的因子就要参与训练，这里利用动量法去训练S
        self.running_stat = running_stat              # 作用是控制激活值量化范围的动态更新，训练True，推理False
        self.quant_mode = quant_mode
        self.per_channel = per_channel

        self.min_val = torch.zeros(1)
        self.max_val = torch.zeros(1)
        self.register_buffer('act_scaling_factor', torch.zeros(1))   # 在GPU创建缓存区放因子，当s很多时是否导致显存不够

        if self.quant_mode == "symmetric":
            self.act_function = SymmetricQuantFunction.apply
        elif self.quant_mode == "asymmetric":
            raise NotImplementedError("unsupported quant mode: {}".format(self.quant_mode))
        else:
            raise ValueError("unknown quant mode: {}".format(self.quant_mode))

    def __repr__(self):
        return ("{0}(activation_bit={1}, " "quant_mode: {2}, Act_min: {3:.2f}, " "Act_max: {4:.2f})"
                .format(self.__class__.__name__, self.activation_bit, self.quant_mode, self.x_min.item(), self.x_max.item()))

    def fix(self):
        """
        fix the activation range by setting running stat
        """
        self.running_stat = False

    def unfix(self):
        """
        unfix the activation range by setting running stat
        """
        self.running_stat = True

    def forward(self, x, pre_act_scaling_factor=None, identity=None, identity_scaling_factor=None):
        # collect runnng stats
        with torch.no_grad():
            x_act = x if identity is None else identity + x
            if self.running_stat:
                if len(x_act.shape) == 4:
                    x_act = x_act.permute(0, 2, 3, 1)
                v = x_act.reshape(-1, x_act.shape[-1])
                v = v.transpose(0, 1)
                cur_min = v.min(axis=1).values
                cur_max = v.max(axis=1).values
                if torch.eq(self.min_val, self.max_val).all():
                    self.min_val = cur_min
                    self.max_val = cur_max
                else:
                    self.min_val = self.min_val * self.act_range_momentum + cur_min * (1 - self.act_range_momentum)
                    self.max_val = self.max_val * self.act_range_momentum + cur_max * (1 - self.act_range_momentum)
                self.max_val = self.max_val.max()
                self.min_val = self.min_val.min()
            self.act_scaling_factor = symmetric_linear_quantization_params(self.activation_bit, self.min_val, self.max_val)

        if pre_act_scaling_factor is None:
            # this is for the input quantization
            quant_act_int = self.act_function(x, self.activation_bit, self.act_scaling_factor, False)
        else:
            quant_act_int = fixedpoint_mul.apply(
                x, pre_act_scaling_factor, self.activation_bit, self.quant_mode,
                self.act_scaling_factor, identity, identity_scaling_factor)
        correct_output_scale = self.act_scaling_factor.view(-1)

        return quant_act_int * correct_output_scale, self.act_scaling_factor


class QuantLinear(nn.Linear):
    """
    Class to quantize weights of given Linear layer

    Parameters:
    ----------
    weight_bit : int
        Bitwidth for quantized weights.
    bias_bit : int, default None
        Bitwidth for quantized bias.
    per_channel : bool, default False
        Whether to use channel-wise quantization.
    quant_mode : 'none' or 'symmetric', default 'none'
        The mode for quantization. 'none' for no quantization.
    """

    def __init__(self, in_features, out_features, bias=True, weight_bit=8, bias_bit=32, per_channel=True, quant_mode='symmetric'):
        super(QuantLinear, self).__init__(in_features, out_features, bias)
        self.weight_bit = weight_bit
        self.per_channel = per_channel
        self.bias_bit = bias_bit
        self.quantize_bias = (False if bias_bit is None else True)
        self.quant_mode = quant_mode

        if self.quant_mode == "symmetric":
            self.weight_function = SymmetricQuantFunction.apply
        elif self.quant_mode == "asymmetric":
            raise NotImplementedError("unsupported quant mode: {}".format(quant_mode))
        else:
            raise ValueError("unknown quant mode: {}".format(self.quant_mode))

        self.register_buffer('fc_scaling_factor', torch.zeros(self.out_features))
        self.register_buffer('weight_integer', torch.zeros_like(self.weight))
        if self.bias is not None:
            self.register_buffer('bias_integer', torch.zeros_like(self.bias))

    def __repr__(self):
        s = super(QuantLinear, self).__repr__()
        s = "(" + s + " weight_bit={}, quant_mode={})".format(
            self.weight_bit, self.quant_mode)
        return s

    def fix(self):
        pass

    def unfix(self):
        pass

    def forward(self, x, prev_act_scaling_factor=None):
        with torch.no_grad():
            w = self.weight
            if self.per_channel:                 # 是per channel量化
                v = w.reshape(w.shape[0], -1)    # 保持输入维度，后面自动计算展平
                cur_min = v.min(axis=1).values   # 1维度求maxmin，也就是每行一个因子,形状是(out_dim,)
                cur_max = v.max(axis=1).values
                # print("max", cur_max.shape)
                # print("min", cur_min.shape)
                self.min_val = cur_min
                self.max_val = cur_max
            else:
                raise Exception('For weight, we only support per_channel quantization.')
            self.fc_scaling_factor = symmetric_linear_quantization_params(self.weight_bit, self.min_val, self.max_val)
        self.weight_integer = self.weight_function(self.weight, self.weight_bit, self.fc_scaling_factor, True)
        bias_scaling_factor = self.fc_scaling_factor * prev_act_scaling_factor

        if self.bias is not None:
            self.bias_integer = self.weight_function(
                self.bias, self.bias_bit, bias_scaling_factor, True)
        else:
            self.bias_integer = None

        prev_act_scaling_factor = prev_act_scaling_factor.view(1, -1)
        x_int = x / prev_act_scaling_factor
        a = fac.linear(x_int, weight=self.weight_integer, bias=self.bias_integer) * bias_scaling_factor

        return a, bias_scaling_factor


class QuantMatMul(nn.Module):
    """
    Class to quantize weights of given matmul layer
    """
    def __init__(self):
        super(QuantMatMul, self).__init__()
        self.register_buffer('act_scaling_factor', torch.zeros(1))

    def fix(self):
        pass

    def unfix(self):
        pass

    def forward(self, A, pre_act_scaling_factor_A, B, pre_act_scaling_factor_B):
        A_int = A / pre_act_scaling_factor_A
        B_int = B / pre_act_scaling_factor_B
        act_scaling_factor = pre_act_scaling_factor_A * pre_act_scaling_factor_B
        self.act_scaling_factor = act_scaling_factor
        result_quantized = (A_int @ B_int) * act_scaling_factor

        return result_quantized, act_scaling_factor


class QuantConv2d(nn.Conv2d):
    """
    A custom convolutional layer with weight and bias quantization.
    Parameters:
    ----------
    weight_bit : int, default 8
        Bitwidth for quantized weights.
    bias_bit : int, default 32
        Bitwidth for quantized bias.
    quant_mode : 'symmetric' or 'asymmetric', default 'symmetric'
        The mode for quantization.
    per_channel : bool, default True
        Whether to use channel-wise quantization.
    weight_percentile : float, default 0
        Percentile to set the quantization range (e.g., 99.9 cuts off 0.1%).
    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=True,
                 weight_bit=8,
                 bias_bit=32,
                 quant_mode="symmetric",
                 per_channel=True,
                 weight_percentile=0):
        super(QuantConv2d, self).__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias
        )
        # Quantization parameters
        self.weight_bit = weight_bit
        self.bias_bit = bias_bit
        self.quant_mode = quant_mode
        self.per_channel = per_channel
        self.weight_percentile = weight_percentile
        self.quantize_bias = bias_bit is not None

        # Buffers for quantized values
        self.register_buffer('conv_scaling_factor', torch.zeros(out_channels))
        self.register_buffer('weight_integer', torch.zeros_like(self.weight))
        if bias:
            self.register_buffer('bias_integer', torch.zeros_like(self.bias))
        else:
            self.bias_integer = None

    def __repr__(self):
        base_repr = super(QuantConv2d, self).__repr__()
        return f"({base_repr}, weight_bit={self.weight_bit}, quant_mode={self.quant_mode})"

    def fix(self):
        """Fix the quantization parameters."""
        pass

    def unfix(self):
        """Unfix the quantization parameters."""
        pass

    def _compute_weight_scaling_factor(self):
        with torch.no_grad():
            weight = self.weight
            if self.per_channel:
                reshaped_weight = weight.view(weight.shape[0], -1)
                min_vals = reshaped_weight.min(dim=1).values
                max_vals = reshaped_weight.max(dim=1).values
                self.conv_scaling_factor = symmetric_linear_quantization_params(
                    self.weight_bit, min_vals, max_vals
                )
            else:
                raise NotImplementedError("Only per-channel quantization is supported for weights.")

    def forward(self, x, pre_act_scaling_factor=None):
        """
        Forward pass with quantized weights and biases.
        Args:
        -----
        x : torch.Tensor
            Input tensor.
        pre_act_scaling_factor : torch.Tensor
            Scaling factor for input activation.
        Returns:
        --------
        output : torch.Tensor
            Output of the quantized convolution.
        correct_output_scale : torch.Tensor
            Corrected scaling factor for the output.
        """
        if self.quant_mode == "symmetric":
            quant_fn = SymmetricQuantFunction.apply
        elif self.quant_mode == "asymmetric":
            raise NotImplementedError("Asymmetric quantization is not supported.")
        else:
            raise ValueError(f"Unknown quantization mode: {self.quant_mode}")

        self._compute_weight_scaling_factor()
        self.weight_integer = quant_fn(self.weight, self.weight_bit, self.conv_scaling_factor, True)

        if self.bias is not None and self.quantize_bias:
            bias_scaling_factor = self.conv_scaling_factor * pre_act_scaling_factor
            self.bias_integer = quant_fn(self.bias, self.bias_bit, bias_scaling_factor, True)
        else:
            self.bias_integer = None

        scaled_input = x / pre_act_scaling_factor.view(1, -1, 1, 1)
        output = nn.functional.conv2d(
            scaled_input,
            self.weight_integer,
            self.bias_integer,
            self.stride,
            self.padding,
            self.dilation,
            self.groups
        )
        correct_output_scale = (self.conv_scaling_factor * pre_act_scaling_factor).view(1, -1, 1, 1)
        return output * correct_output_scale, correct_output_scale


class IntLayerNorm(nn.LayerNorm):
    """
    Implementation of I-LayerNorm
    Class to quantize given LayerNorm layer
    """
    def __init__(self,
                normalized_shape,
                eps=1e-6,
                elementwise_affine=True):
        super(IntLayerNorm, self).__init__(normalized_shape, eps, elementwise_affine)
        self.dim_sqrt = None
        self.register_buffer('norm_scaling_factor', torch.zeros(1))
        self.register_buffer('bias_integer', torch.zeros_like(self.bias))

    def fix(self):
        pass

    def unfix(self):
        pass

    def forward(self, x, scaling_factor=None):
        if self.dim_sqrt is None:
            n = torch.tensor(x.shape[2], dtype=torch.float)
            self.dim_sqrt = torch.sqrt(n).cuda()

        # Normalization: computes mean and variance(std)
        x_int = x / scaling_factor
        mean_int = round_ste.apply(x_int.mean(axis=2, keepdim=True))
        y_int = x_int - mean_int
        y_sq_int = y_int ** 2
        var_int = torch.sum(y_sq_int, axis=2, keepdim=True)

        # Integer Iteration
        k = 2 ** 16
        for _ in range(10):
            k_1 = floor_ste.apply((k + floor_ste.apply(var_int/k))/2)
            k = k_1
        std_int = k

        factor = floor_ste.apply((2 ** 31-1) / std_int)
        y_int = floor_ste.apply(y_int * factor / 2)
        scaling_factor = self.dim_sqrt / 2 ** 30

        # scaling and shifting
        bias = self.bias.data.detach() / (self.weight.data.detach())
        bias_int = floor_ste.apply(bias / scaling_factor)

        self.bias_integer = bias_int

        y_int = y_int + bias_int
        scaling_factor = scaling_factor * self.weight
        x = y_int * scaling_factor
        self.norm_scaling_factor = scaling_factor
        return x, scaling_factor


class IntGELU(nn.Module):
    """
    Implementation of ShiftGELU
    Class to quantize given GELU layer
    """

    def __init__(self, output_bit=8):
        super(IntGELU, self).__init__()
        self.output_bit = output_bit

        self.n = 23  # sufficiently large integer
        #The minimum value for ensuring accuracy (varies depending on models)
        self.register_buffer('act_scaling_factor', torch.zeros(1))

    def fix(self):
        pass

    def unfix(self):
        pass

    def int_exp_shift(self, x_int, scaling_factor):
        x_int = x_int + floor_ste.apply(x_int / 2) - floor_ste.apply(x_int / 2 ** 4)

        with torch.no_grad():
            x0_int = torch.floor(-1.0 / scaling_factor)
        x_int = torch.max(x_int, self.n * x0_int)

        q = floor_ste.apply(x_int / x0_int)
        r = x_int - x0_int * q
        exp_int = r/2 - x0_int
        exp_int = torch.clamp(floor_ste.apply(exp_int * 2 ** (self.n - q)), min=0)
        scaling_factor = scaling_factor / 2 ** self.n

        return exp_int, scaling_factor

    def forward(self, x, scaling_factor=None):
        pre_x_int = x / scaling_factor
        scaling_factor_sig = scaling_factor * 1.702

        x_int_max, _ = pre_x_int.max(dim=-1, keepdim=True)
        x_int = pre_x_int - x_int_max

        exp_int, _ = self.int_exp_shift(x_int, scaling_factor_sig) # e^(x-x_max)

        exp_int_max, _ = self.int_exp_shift(-x_int_max, scaling_factor_sig)  # e^(-x_max)
        exp_int_sum = exp_int + exp_int_max

        exp_int_sum.clamp_max_(2**31-1)
        factor = floor_ste.apply((2 ** 31-1) / exp_int_sum)
        sigmoid_int = floor_ste.apply(exp_int * factor / 2 ** (31-self.output_bit+1))
        sigmoid_scaling_factor = torch.Tensor([1 / 2 ** (self.output_bit-1)]).cuda()

        x_int = pre_x_int * sigmoid_int
        scaling_factor = scaling_factor * sigmoid_scaling_factor
        self.act_scaling_factor = scaling_factor
        return x_int * scaling_factor, scaling_factor


class IntSoftmax(nn.Module):
    """
    Implementation of Shiftmax
    Class to quantize given Softmax layer
    """

    def __init__(self, output_bit=8):
        super(IntSoftmax, self).__init__()
        self.output_bit = output_bit

        self.n = 15  # sufficiently large integer
        #The minimum value for ensuring accuracy (varies depending on models)

        self.register_buffer('act_scaling_factor', torch.zeros(1))

    def fix(self):
        pass

    def unfix(self):
        pass

    def int_exp_shift(self, x_int, scaling_factor):
        x_int = x_int + floor_ste.apply(x_int / 2) - floor_ste.apply(x_int / 2 ** 4)

        with torch.no_grad():
            x0_int = torch.floor(-1.0 / scaling_factor)
        x_int = torch.max(x_int, self.n * x0_int)

        q = floor_ste.apply(x_int / x0_int)
        r = x_int - x0_int * q
        exp_int = r/2 - x0_int
        exp_int = torch.clamp(floor_ste.apply(exp_int * 2 ** (self.n - q)), min=0)
        scaling_factor = scaling_factor / 2 ** self.n
        return exp_int, scaling_factor

    def forward(self, x, scaling_factor):
        x_int = x / scaling_factor
        x_int_max, _ = x_int.max(dim=-1, keepdim=True)
        x_int = x_int - x_int_max

        exp_int, _ = self.int_exp_shift(x_int, scaling_factor)
        exp_int_sum = exp_int.sum(dim=-1, keepdim=True)

        exp_int_sum.clamp_max_(2**31-1)
        factor = floor_ste.apply((2**31-1) / exp_int_sum)
        exp_int = floor_ste.apply(exp_int * factor / 2 ** (31-self.output_bit+1))
        scaling_factor = torch.Tensor([1 / 2 ** (self.output_bit-1)]).cuda()

        self.act_scaling_factor = scaling_factor
        return exp_int * scaling_factor, scaling_factor


class IntTanh(nn.Module):
    """
    Implementation of Quantized Tanh
    Class to quantize given Tanh layer
    """

    def __init__(self, output_bit=8):
        super(IntTanh, self).__init__()
        self.output_bit = output_bit

        self.n = 15  # Sufficiently large integer for approximation (varies depending on models)
        self.register_buffer('act_scaling_factor', torch.zeros(1))

    def fix(self):
        pass

    def unfix(self):
        pass

    def floor_ste(self, input):
        """
        Straight-through Estimator for floor function
        """
        return torch.floor(input)

    def int_exp_shift(self, x_int, scaling_factor):
        """
        Approximation of exponential function in integer domain.
        """
        x_int = x_int + self.floor_ste(x_int / 2) - self.floor_ste(x_int / 2 ** 4)

        with torch.no_grad():
            x0_int = torch.floor(-1.0 / scaling_factor)
        x_int = torch.max(x_int, self.n * x0_int)

        q = self.floor_ste(x_int / x0_int)
        r = x_int - x0_int * q
        exp_int = r / 2 - x0_int
        exp_int = torch.clamp(self.floor_ste(exp_int * 2 ** (self.n - q)), min=0)
        scaling_factor = scaling_factor / 2 ** self.n

        return exp_int, scaling_factor

    def forward(self, x, scaling_factor):
        """
        Forward pass for quantized Tanh.
        """
        if scaling_factor is None:
            raise ValueError("Scaling factor must be provided for quantization.")

        # Step 1: Scale input to integer domain
        x_int = x / scaling_factor

        # Step 2: Compute e^(2x) and e^(-2x) using integer approximations
        exp_pos_int, _ = self.int_exp_shift(2 * x_int, scaling_factor)
        exp_neg_int, _ = self.int_exp_shift(-2 * x_int, scaling_factor)

        # Step 3: Compute tanh approximation
        exp_sum_int = exp_pos_int + exp_neg_int
        exp_diff_int = exp_pos_int - exp_neg_int

        # Clamp to avoid overflow
        exp_sum_int.clamp_max_(2**31 - 1)
        exp_diff_int.clamp_min_(-(2**31 - 1))

        # Step 4: Compute scaled tanh value
        factor = self.floor_ste((2**31 - 1) / exp_sum_int)
        tanh_int = self.floor_ste(exp_diff_int * factor / 2 ** (31 - self.output_bit + 1))
        scaling_factor = torch.Tensor([1 / 2 ** (self.output_bit - 1)]).to(x.device)

        return tanh_int * scaling_factor, scaling_factor


def Int_mean(x, scaling_factor, dim):
    """
    Compute the mean of a tensor in integer domain.

    Args:
        x (torch.Tensor): Input tensor in integer domain.
        scaling_factor (torch.Tensor): Scaling factor for quantization.
        dim (int): Dimension along which to compute the mean.

    Returns:
        torch.Tensor: Mean tensor in integer domain.
        torch.Tensor: Updated scaling factor.
    """
    # Compute the sum in integer domain
    sum_int = torch.sum(x, dim=dim)

    # Compute the number of elements along the specified dimension
    num_elements = x.size(dim)

    # Compute the mean in integer domain
    # mean_int = torch.floor_divide(sum_int, num_elements)
    mean_int = sum_int / num_elements

    # The scaling factor remains the same
    return mean_int, scaling_factor
