from __future__ import annotations

import contextlib
import copy
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import torch
import torch.fx
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "StaticPrefixQuantReport",
    "list_execution_ordered_param_layer_paths",
    "wrap_backbone_with_static_int8_prefix",
]


@dataclass
class ActivationQParams:
    scale: float
    zero_point: int
    qmin: int = 0
    qmax: int = 255

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0:
            self.scale = 1.0
        self.zero_point = int(max(self.qmin, min(self.qmax, int(self.zero_point))))

    def quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        if not math.isfinite(self.scale) or self.scale <= 0:
            return x.to(torch.float32)
        x_fp32 = x.to(torch.float32)
        q = torch.round(x_fp32 / self.scale + float(self.zero_point)).clamp(self.qmin, self.qmax)
        return (q - float(self.zero_point)) * self.scale


class MinMaxActivationStats:
    def __init__(self) -> None:
        self.min_val: float | None = None
        self.max_val: float | None = None

    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x_fp32 = x.detach().to(torch.float32)
        current_min = float(x_fp32.amin().item())
        current_max = float(x_fp32.amax().item())
        if self.min_val is None:
            self.min_val = current_min
            self.max_val = current_max
            return
        self.min_val = min(self.min_val, current_min)
        self.max_val = max(self.max_val, current_max)

    def to_qparams(self) -> ActivationQParams:
        min_val = 0.0 if self.min_val is None else min(self.min_val, 0.0)
        max_val = 0.0 if self.max_val is None else max(self.max_val, 0.0)
        if not math.isfinite(min_val) or not math.isfinite(max_val) or max_val <= min_val:
            return ActivationQParams(scale=1.0, zero_point=0)
        qmin, qmax = 0, 255
        scale = max((max_val - min_val) / float(qmax - qmin), 1e-8)
        zero_point = int(round(qmin - min_val / scale))
        zero_point = max(qmin, min(qmax, zero_point))
        return ActivationQParams(scale=scale, zero_point=zero_point, qmin=qmin, qmax=qmax)


@dataclass
class StaticPrefixQuantReport:
    enabled: bool = False
    prefix_units: int = 0
    quantized_modules: int = 0
    calibration_samples: int = 0
    calibration_fraction: float = 0.0
    per_class_counts: Dict[int, int] = field(default_factory=dict)
    mode: str = "none"
    module_type_counts: Dict[str, int] = field(default_factory=dict)
    float_weight_fallback_types: Dict[str, int] = field(default_factory=dict)


def _quantize_weight_per_output_channel(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    weight_fp32 = weight.detach().to(torch.float32).contiguous()
    flat = weight_fp32.reshape(weight_fp32.shape[0], -1)
    max_abs = flat.abs().amax(dim=1)
    scale = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    qweight = torch.round(flat / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return qweight.reshape_as(weight_fp32).contiguous(), scale.contiguous()


def _quantize_vector_per_channel(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    weight_fp32 = weight.detach().to(torch.float32).reshape(-1).contiguous()
    max_abs = weight_fp32.abs()
    scale = torch.where(max_abs > 0, max_abs / 127.0, torch.ones_like(max_abs))
    qweight = torch.round(weight_fp32 / scale).clamp(-127, 127).to(torch.int8)
    return qweight.contiguous(), scale.contiguous()


def _dequantize_vector(qweight: torch.Tensor, scale: torch.Tensor, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    q = qweight.to(device=device)
    s = scale.to(device=device)
    return (q.to(torch.float32) * s).to(dtype=dtype)


def _save_state_tensor(destination, key: str, value, keep_vars: bool) -> None:
    if value is None:
        return
    if isinstance(value, torch.Tensor):
        destination[key] = value if keep_vars else value.detach()


def _first_tensor(value) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, dict):
        for item in value.values():
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None


class _StaticQDQModuleBase(nn.Module):
    input_qparams: ActivationQParams
    output_qparams: ActivationQParams

    def _qdq_input(self, x: torch.Tensor) -> torch.Tensor:
        return self.input_qparams.quantize_dequantize(x)

    def _qdq_output(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_qparams.quantize_dequantize(x)


class StaticQDQLinear(_StaticQDQModuleBase):
    def __init__(self, linear: nn.Linear, input_qparams: ActivationQParams, output_qparams: ActivationQParams) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.input_qparams = input_qparams
        self.output_qparams = output_qparams
        qweight, scale = _quantize_weight_per_output_channel(linear.weight.detach())
        self.register_buffer("weight_q", qweight)
        self.register_buffer("weight_scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias_fp32", linear.bias.detach().to(torch.float32))
        else:
            self.bias_fp32 = None

    def _dequantize_weight(self, *, device: torch.device) -> torch.Tensor:
        qweight = self.weight_q.to(device=device)
        scale = self.weight_scale.to(device=device)
        return qweight.to(torch.float32) * scale.view(-1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_qdq = self._qdq_input(x)
        weight = self._dequantize_weight(device=x_qdq.device)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x_qdq.device, dtype=torch.float32)
        out = F.linear(x_qdq.to(torch.float32), weight, bias)
        return self._qdq_output(out)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        weight = self._dequantize_weight(device=self.weight_q.device)
        _save_state_tensor(destination, prefix + "weight", weight, keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)


class StaticQDQConv2d(_StaticQDQModuleBase):
    def __init__(self, conv: nn.Conv2d, input_qparams: ActivationQParams, output_qparams: ActivationQParams) -> None:
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.padding_mode = conv.padding_mode
        self._reversed_padding_repeated_twice = getattr(conv, "_reversed_padding_repeated_twice", None)
        self.input_qparams = input_qparams
        self.output_qparams = output_qparams
        qweight, scale = _quantize_weight_per_output_channel(conv.weight.detach())
        self.register_buffer("weight_q", qweight)
        self.register_buffer("weight_scale", scale)
        if conv.bias is not None:
            self.register_buffer("bias_fp32", conv.bias.detach().to(torch.float32))
        else:
            self.bias_fp32 = None

    def _dequantize_weight(self, *, device: torch.device) -> torch.Tensor:
        qweight = self.weight_q.to(device=device)
        scale = self.weight_scale.to(device=device)
        view_shape = (-1,) + (1,) * (qweight.ndim - 1)
        return qweight.to(torch.float32) * scale.view(*view_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_qdq = self._qdq_input(x)
        weight = self._dequantize_weight(device=x_qdq.device)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x_qdq.device, dtype=torch.float32)
        x_fp32 = x_qdq.to(torch.float32)
        if self.padding_mode != "zeros":
            padded = F.pad(x_fp32, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            out = F.conv2d(padded, weight, bias, self.stride, (0, 0), self.dilation, self.groups)
        else:
            out = F.conv2d(x_fp32, weight, bias, self.stride, self.padding, self.dilation, self.groups)
        return self._qdq_output(out)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        weight = self._dequantize_weight(device=self.weight_q.device)
        _save_state_tensor(destination, prefix + "weight", weight, keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)


class StaticQDQBatchNormLike(_StaticQDQModuleBase):
    def __init__(self, module: nn.modules.batchnorm._BatchNorm, input_qparams: ActivationQParams, output_qparams: ActivationQParams) -> None:
        super().__init__()
        self.num_features = module.num_features
        self.eps = module.eps
        self.momentum = module.momentum
        self.affine = bool(module.affine)
        self.track_running_stats = bool(module.track_running_stats)
        self.input_qparams = input_qparams
        self.output_qparams = output_qparams
        if module.affine:
            qweight, scale = _quantize_vector_per_channel(module.weight.detach())
            self.register_buffer("weight_q", qweight)
            self.register_buffer("weight_scale", scale)
            if module.bias is not None:
                self.register_buffer("bias_fp32", module.bias.detach().to(torch.float32))
            else:
                self.bias_fp32 = None
        else:
            self.weight_q = None
            self.weight_scale = None
            self.bias_fp32 = None
        running_mean = getattr(module, "running_mean", None)
        running_var = getattr(module, "running_var", None)
        self.register_buffer("running_mean", None if running_mean is None else running_mean.detach().to(torch.float32))
        self.register_buffer("running_var", None if running_var is None else running_var.detach().to(torch.float32))
        num_batches_tracked = getattr(module, "num_batches_tracked", None)
        self.register_buffer(
            "num_batches_tracked",
            None if num_batches_tracked is None else num_batches_tracked.detach().clone(),
        )
        self.drop = copy.deepcopy(getattr(module, "drop", None))
        self.act = copy.deepcopy(getattr(module, "act", None))
        if isinstance(self.drop, nn.Module):
            self.drop.eval()
            for param in self.drop.parameters():
                param.requires_grad = False
        if isinstance(self.act, nn.Module):
            self.act.eval()
            for param in self.act.parameters():
                param.requires_grad = False

    def _dequantize_weight(self, *, device: torch.device) -> torch.Tensor | None:
        if not self.affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        return _dequantize_vector(self.weight_q, self.weight_scale, device=device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_qdq = self._qdq_input(x).to(torch.float32)
        weight = self._dequantize_weight(device=x_qdq.device)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x_qdq.device, dtype=torch.float32)
        running_mean = self.running_mean.to(device=x_qdq.device, dtype=torch.float32) if isinstance(getattr(self, "running_mean", None), torch.Tensor) else None
        running_var = self.running_var.to(device=x_qdq.device, dtype=torch.float32) if isinstance(getattr(self, "running_var", None), torch.Tensor) else None
        use_batch_stats = running_mean is None or running_var is None
        out = F.batch_norm(
            x_qdq,
            running_mean,
            running_var,
            weight,
            bias,
            training=use_batch_stats,
            momentum=self.momentum,
            eps=self.eps,
        )
        if isinstance(self.drop, nn.Module):
            out = self.drop(out)
        if isinstance(self.act, nn.Module):
            out = self.act(out)
        return self._qdq_output(out)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            weight = _dequantize_vector(self.weight_q, self.weight_scale, device=self.weight_q.device, dtype=torch.float32)
            _save_state_tensor(destination, prefix + "weight", weight, keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_mean", getattr(self, "running_mean", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_var", getattr(self, "running_var", None), keep_vars)
        _save_state_tensor(destination, prefix + "num_batches_tracked", getattr(self, "num_batches_tracked", None), keep_vars)


class StaticQDQInstanceNormLike(_StaticQDQModuleBase):
    def __init__(self, module: nn.modules.instancenorm._InstanceNorm, input_qparams: ActivationQParams, output_qparams: ActivationQParams) -> None:
        super().__init__()
        self.num_features = module.num_features
        self.eps = module.eps
        self.momentum = module.momentum
        self.affine = bool(module.affine)
        self.track_running_stats = bool(module.track_running_stats)
        self.input_qparams = input_qparams
        self.output_qparams = output_qparams
        if module.affine and module.weight is not None:
            qweight, scale = _quantize_vector_per_channel(module.weight.detach())
            self.register_buffer("weight_q", qweight)
            self.register_buffer("weight_scale", scale)
            if module.bias is not None:
                self.register_buffer("bias_fp32", module.bias.detach().to(torch.float32))
            else:
                self.bias_fp32 = None
        else:
            self.weight_q = None
            self.weight_scale = None
            self.bias_fp32 = None
        running_mean = getattr(module, "running_mean", None)
        running_var = getattr(module, "running_var", None)
        self.register_buffer("running_mean", None if running_mean is None else running_mean.detach().to(torch.float32))
        self.register_buffer("running_var", None if running_var is None else running_var.detach().to(torch.float32))
        self.drop = copy.deepcopy(getattr(module, "drop", None))
        self.act = copy.deepcopy(getattr(module, "act", None))
        if isinstance(self.drop, nn.Module):
            self.drop.eval()
        if isinstance(self.act, nn.Module):
            self.act.eval()

    def _dequantize_weight(self, *, device: torch.device) -> torch.Tensor | None:
        if not self.affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        return _dequantize_vector(self.weight_q, self.weight_scale, device=device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_qdq = self._qdq_input(x).to(torch.float32)
        weight = self._dequantize_weight(device=x_qdq.device)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x_qdq.device, dtype=torch.float32)
        running_mean = self.running_mean.to(device=x_qdq.device, dtype=torch.float32) if isinstance(getattr(self, "running_mean", None), torch.Tensor) else None
        running_var = self.running_var.to(device=x_qdq.device, dtype=torch.float32) if isinstance(getattr(self, "running_var", None), torch.Tensor) else None
        use_input_stats = running_mean is None or running_var is None
        out = F.instance_norm(
            x_qdq,
            running_mean,
            running_var,
            weight,
            bias,
            use_input_stats=use_input_stats,
            momentum=self.momentum,
            eps=self.eps,
        )
        if isinstance(self.drop, nn.Module):
            out = self.drop(out)
        if isinstance(self.act, nn.Module):
            out = self.act(out)
        return self._qdq_output(out)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            weight = _dequantize_vector(self.weight_q, self.weight_scale, device=self.weight_q.device, dtype=torch.float32)
            _save_state_tensor(destination, prefix + "weight", weight, keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_mean", getattr(self, "running_mean", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_var", getattr(self, "running_var", None), keep_vars)


class StaticQDQGroupNormLike(_StaticQDQModuleBase):
    def __init__(self, module: nn.GroupNorm, input_qparams: ActivationQParams, output_qparams: ActivationQParams) -> None:
        super().__init__()
        self.num_groups = module.num_groups
        self.num_channels = module.num_channels
        self.eps = module.eps
        self.affine = bool(module.affine)
        self.input_qparams = input_qparams
        self.output_qparams = output_qparams
        if module.affine and module.weight is not None:
            qweight, scale = _quantize_vector_per_channel(module.weight.detach())
            self.register_buffer("weight_q", qweight)
            self.register_buffer("weight_scale", scale)
            if module.bias is not None:
                self.register_buffer("bias_fp32", module.bias.detach().to(torch.float32))
            else:
                self.bias_fp32 = None
        else:
            self.weight_q = None
            self.weight_scale = None
            self.bias_fp32 = None
        self.drop = copy.deepcopy(getattr(module, "drop", None))
        self.act = copy.deepcopy(getattr(module, "act", None))
        if isinstance(self.drop, nn.Module):
            self.drop.eval()
        if isinstance(self.act, nn.Module):
            self.act.eval()

    def _dequantize_weight(self, *, device: torch.device) -> torch.Tensor | None:
        if not self.affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        return _dequantize_vector(self.weight_q, self.weight_scale, device=device, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_qdq = self._qdq_input(x).to(torch.float32)
        weight = self._dequantize_weight(device=x_qdq.device)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x_qdq.device, dtype=torch.float32)
        out = F.group_norm(x_qdq, self.num_groups, weight, bias, self.eps)
        if isinstance(self.drop, nn.Module):
            out = self.drop(out)
        if isinstance(self.act, nn.Module):
            out = self.act(out)
        return self._qdq_output(out)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            weight = _dequantize_vector(self.weight_q, self.weight_scale, device=self.weight_q.device, dtype=torch.float32)
            _save_state_tensor(destination, prefix + "weight", weight, keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)


class StaticQDQLayerNormLike(_StaticQDQModuleBase):
    def __init__(self, module: nn.LayerNorm, input_qparams: ActivationQParams, output_qparams: ActivationQParams) -> None:
        super().__init__()
        self.normalized_shape = tuple(module.normalized_shape)
        self.eps = module.eps
        self.elementwise_affine = bool(module.elementwise_affine)
        self.input_qparams = input_qparams
        self.output_qparams = output_qparams
        if module.elementwise_affine and module.weight is not None:
            qweight, scale = _quantize_vector_per_channel(module.weight.detach().reshape(-1))
            self.register_buffer("weight_q", qweight)
            self.register_buffer("weight_scale", scale)
            if module.bias is not None:
                self.register_buffer("bias_fp32", module.bias.detach().to(torch.float32))
            else:
                self.bias_fp32 = None
            self.weight_shape = tuple(module.weight.shape)
        else:
            self.weight_q = None
            self.weight_scale = None
            self.bias_fp32 = None
            self.weight_shape = self.normalized_shape
        self.drop = copy.deepcopy(getattr(module, "drop", None))
        self.act = copy.deepcopy(getattr(module, "act", None))
        if isinstance(self.drop, nn.Module):
            self.drop.eval()
        if isinstance(self.act, nn.Module):
            self.act.eval()

    def _dequantize_weight(self, *, device: torch.device) -> torch.Tensor | None:
        if not self.elementwise_affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        weight = _dequantize_vector(self.weight_q, self.weight_scale, device=device, dtype=torch.float32)
        return weight.view(self.weight_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_qdq = self._qdq_input(x).to(torch.float32)
        weight = self._dequantize_weight(device=x_qdq.device)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x_qdq.device, dtype=torch.float32)
        out = F.layer_norm(x_qdq, self.normalized_shape, weight, bias, self.eps)
        if isinstance(self.drop, nn.Module):
            out = self.drop(out)
        if isinstance(self.act, nn.Module):
            out = self.act(out)
        return self._qdq_output(out)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.elementwise_affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            weight = _dequantize_vector(self.weight_q, self.weight_scale, device=self.weight_q.device, dtype=torch.float32).view(self.weight_shape)
            _save_state_tensor(destination, prefix + "weight", weight, keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)


class StaticQDQModuleAdapter(_StaticQDQModuleBase):
    def __init__(self, module: nn.Module, input_qparams: ActivationQParams, output_qparams: ActivationQParams) -> None:
        super().__init__()
        self.input_qparams = input_qparams
        self.output_qparams = output_qparams
        self.module = copy.deepcopy(module)
        self.module.eval()
        for param in self.module.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_qdq = self._qdq_input(x)
        out = self.module(x_qdq.to(torch.float32))
        tensor = _first_tensor(out)
        if tensor is None:
            return out
        if tensor is out:
            return self._qdq_output(tensor)
        raise RuntimeError(f"StaticQDQModuleAdapter received unsupported non-tensor output type: {type(out)!r}")

    def state_dict(self, *args, destination=None, prefix='', keep_vars=False):
        return self.module.state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)




class _LayerwiseLeafTracer(torch.fx.Tracer):
    """Tracer that descends through structural containers but keeps leaf layers callable."""

    def is_leaf_module(self, m: nn.Module, qualname: str) -> bool:
        if qualname == "":
            return False
        try:
            has_children = any(True for _ in m.children())
        except Exception:
            has_children = False
        try:
            has_own_params = any(True for _ in m.parameters(recurse=False))
        except Exception:
            has_own_params = False
        try:
            has_buffers = any(True for _ in m.buffers(recurse=False))
        except Exception:
            has_buffers = False

        if has_own_params:
            return True
        if not has_children:
            return True
        if has_buffers and isinstance(m, (nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm, nn.GroupNorm, nn.LayerNorm)):
            return True
        return False


def _trace_model(model: nn.Module) -> torch.fx.GraphModule:
    tracer = _LayerwiseLeafTracer()
    graph = tracer.trace(model)
    return torch.fx.GraphModule(model, graph)


def _module_param_count(module: nn.Module) -> int:
    return sum(int(p.numel()) for p in module.parameters(recurse=False))


def _iter_execution_ordered_param_layer_nodes(model: nn.Module) -> List[Tuple[str, nn.Module, torch.fx.Node]]:
    traced = _trace_model(model)
    ordered: List[Tuple[str, nn.Module, torch.fx.Node]] = []
    seen_targets = set()
    for node in traced.graph.nodes:
        if node.op != 'call_module':
            continue
        target = str(node.target)
        if target in seen_targets:
            continue
        module = traced.get_submodule(target)
        if _module_param_count(module) <= 0:
            continue
        seen_targets.add(target)
        ordered.append((target, module, node))
    return ordered


def list_execution_ordered_param_layer_paths(model: nn.Module) -> List[str]:
    return [target for target, _module, _node in _iter_execution_ordered_param_layer_nodes(model)]


def _copy_getattrs(graph: torch.fx.Graph, env: Dict[torch.fx.Node, torch.fx.Node], original_nodes: Iterable[torch.fx.Node]) -> None:
    for node in original_nodes:
        if node.op == 'get_attr' and node not in env:
            env[node] = graph.get_attr(node.target)


def _flatten_frontier_output(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _move_detached_to_device(value, *, device: torch.device):
    if isinstance(value, torch.Tensor):
        out = value.detach()
        if out.device != device:
            out = out.to(device=device, non_blocking=True)
        return out
    if isinstance(value, (tuple, list)):
        moved = [_move_detached_to_device(v, device=device) for v in value]
        return tuple(moved) if isinstance(value, tuple) else moved
    return value


def _build_prefix_and_suffix_graphmodules(
    base_model: nn.Module,
    frozen_prefix_param_paths: List[str],
) -> Tuple[torch.fx.GraphModule, torch.fx.GraphModule | None, int]:
    traced = _trace_model(base_model)
    nodes = list(traced.graph.nodes)
    if not nodes or nodes[-1].op != 'output':
        raise RuntimeError('Unexpected FX graph without a terminal output node.')
    output_node = nodes[-1]

    ordered_param_nodes: List[Tuple[str, int]] = []
    seen_targets = set()
    for idx, node in enumerate(nodes):
        if node.op != 'call_module':
            continue
        target = str(node.target)
        if target in seen_targets:
            continue
        module = traced.get_submodule(target)
        if _module_param_count(module) <= 0:
            continue
        seen_targets.add(target)
        ordered_param_nodes.append((target, idx))

    ordered_param_paths = [target for target, _idx in ordered_param_nodes]
    if len(frozen_prefix_param_paths) > len(ordered_param_paths):
        raise ValueError('Requested more frozen prefix layers than the traced backbone contains.')
    if ordered_param_paths[: len(frozen_prefix_param_paths)] != list(frozen_prefix_param_paths):
        raise ValueError('Frozen prefix layers must form a contiguous prefix in execution order.')

    if len(frozen_prefix_param_paths) == 0:
        raise ValueError('Cannot build a static prefix split with an empty frozen layer prefix.')

    if len(frozen_prefix_param_paths) == len(ordered_param_paths):
        cut_pos = len(nodes) - 1
        has_suffix = False
    else:
        first_unfrozen_target = ordered_param_paths[len(frozen_prefix_param_paths)]
        cut_pos = next(idx for target, idx in ordered_param_nodes if target == first_unfrozen_target)
        has_suffix = True

    prefix_set = set(nodes[:cut_pos])
    frontier_nodes: List[torch.fx.Node] = []
    if has_suffix:
        for node in nodes[:cut_pos]:
            if node.op == 'get_attr':
                continue
            if any(user not in prefix_set for user in node.users):
                frontier_nodes.append(node)
        if not frontier_nodes:
            raise RuntimeError('Failed to identify the runtime frontier between static prefix and trainable suffix.')

    prefix_graph = torch.fx.Graph()
    prefix_env: Dict[torch.fx.Node, torch.fx.Node] = {}
    _copy_getattrs(prefix_graph, prefix_env, nodes[:cut_pos])
    for node in nodes[:cut_pos]:
        if node.op == 'placeholder':
            prefix_env[node] = prefix_graph.placeholder(node.target)
        elif node.op == 'get_attr':
            continue
        else:
            prefix_env[node] = prefix_graph.node_copy(node, lambda n: prefix_env[n])
    if has_suffix:
        if len(frontier_nodes) == 1:
            prefix_graph.output(prefix_env[frontier_nodes[0]])
        else:
            prefix_graph.output(tuple(prefix_env[node] for node in frontier_nodes))
    else:
        prefix_graph.output(torch.fx.map_arg(output_node.args[0], lambda n: prefix_env[n]))
    prefix_root = copy.deepcopy(base_model)
    prefix_gm = torch.fx.GraphModule(prefix_root, prefix_graph)

    suffix_gm: torch.fx.GraphModule | None = None
    if has_suffix:
        suffix_graph = torch.fx.Graph()
        suffix_env: Dict[torch.fx.Node, torch.fx.Node] = {}
        for idx, node in enumerate(frontier_nodes):
            suffix_env[node] = suffix_graph.placeholder(node.name)
        _copy_getattrs(suffix_graph, suffix_env, nodes)
        for node in nodes[cut_pos:]:
            if node.op == 'output':
                suffix_graph.output(torch.fx.map_arg(node.args[0], lambda n: suffix_env[n]))
                continue
            if node.op in {'placeholder', 'get_attr'}:
                continue
            suffix_env[node] = suffix_graph.node_copy(node, lambda n: suffix_env[n])
        suffix_gm = torch.fx.GraphModule(base_model, suffix_graph)

    return prefix_gm, suffix_gm, len(frontier_nodes)


class FXStaticInt8PrefixBackbone(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        prefix: torch.fx.GraphModule,
        suffix: torch.fx.GraphModule | None,
        frontier_count: int,
    ) -> None:
        super().__init__()
        self.base = base
        self.prefix = prefix
        self.suffix = suffix
        self.frontier_count = int(frontier_count)
        self.in_features = getattr(base, 'in_features', None)
        self._forced_eval_paths = list(getattr(base, '_forced_eval_paths', []))
        for param in self.prefix.parameters():
            param.requires_grad = False
        self.prefix.eval()

    def enforce_frozen_eval(self) -> None:
        self.prefix.eval()
        for path in self._forced_eval_paths:
            self.base.get_submodule(path).eval()

    def state_dict(self, *args, **kwargs):
        return self.base.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True):
        return self.base.load_state_dict(state_dict, strict=strict)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.train(mode)
        self.enforce_frozen_eval()
        return self

    def eval(self):
        return self.train(False)

    def _prefix_context(self, device: torch.device):
        if device.type == 'cuda':
            return torch.amp.autocast('cuda', enabled=False)
        return contextlib.nullcontext()

    def _module_device(self, module: nn.Module, fallback: torch.device) -> torch.device:
        for tensor in list(module.parameters()) + list(module.buffers()):
            return tensor.device
        return fallback

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        prefix_device = self._module_device(self.prefix, x.device)
        prefix_input = x.to(device=prefix_device, dtype=torch.float32, non_blocking=True)
        if prefix_input.ndim == 4:
            prefix_input = prefix_input.to(memory_format=torch.channels_last)
        with torch.no_grad(), self._prefix_context(prefix_device):
            prefix_output = self.prefix(prefix_input)
        prefix_output = _move_detached_to_device(prefix_output, device=self._module_device(self.base, prefix_device))
        if self.suffix is None:
            if isinstance(prefix_output, (tuple, list)):
                if len(prefix_output) != 1:
                    raise RuntimeError('A fully frozen prefix is expected to return a single output tensor.')
                return prefix_output[0]
            return prefix_output
        if self.frontier_count <= 1:
            return self.suffix(prefix_output)
        if not isinstance(prefix_output, (tuple, list)):
            raise RuntimeError('The split suffix expects multiple frontier tensors from the static prefix.')
        return self.suffix(*tuple(prefix_output))


_SUPPORTED_GENERIC_LEAF_ONLY_TYPES = (
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.Sigmoid,
    nn.Hardswish,
    nn.ELU,
    nn.SiLU,
    nn.GELU,
    nn.MaxPool2d,
    nn.AvgPool2d,
    nn.AdaptiveAvgPool2d,
    nn.AdaptiveMaxPool2d,
    nn.Dropout,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.Identity,
    nn.Flatten,
)


def _has_children(module: nn.Module) -> bool:
    return any(True for _ in module.children())


def _should_wrap_static_target(module: nn.Module) -> bool:
    if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm, nn.GroupNorm, nn.LayerNorm)):
        return True
    return not _has_children(module)


def _iter_static_quant_targets(root: nn.Module, prefix: str = '') -> Iterable[Tuple[str, nn.Module]]:
    for child_name, child in root.named_children():
        child_path = f'{prefix}.{child_name}' if prefix else child_name
        if _should_wrap_static_target(child):
            yield child_path, child
        else:
            yield from _iter_static_quant_targets(child, child_path)


def _get_parent_and_name(root: nn.Module, path: str) -> Tuple[nn.Module, str]:
    if '.' not in path:
        return root, path
    parent_path, child_name = path.rsplit('.', 1)
    return root.get_submodule(parent_path), child_name


def _set_child_module(parent: nn.Module, child_name: str, new_module: nn.Module) -> None:
    if child_name.isdigit():
        parent[int(child_name)] = new_module  # type: ignore[index]
    else:
        setattr(parent, child_name, new_module)


def _make_input_hook(stats_store: Dict[str, Dict[str, MinMaxActivationStats]], module_name: str):
    def hook(_module, inputs):
        tensor = _first_tensor(inputs)
        if tensor is not None:
            stats_store[module_name]['input'].update(tensor)
    return hook


def _make_output_hook(stats_store: Dict[str, Dict[str, MinMaxActivationStats]], module_name: str):
    def hook(_module, _inputs, output):
        tensor = _first_tensor(output)
        if tensor is not None:
            stats_store[module_name]['output'].update(tensor)
    return hook


def _calibrate_prefix_model(prefix: nn.Module, calibration_loader, device: torch.device) -> Dict[str, Dict[str, ActivationQParams]]:
    stats: Dict[str, Dict[str, MinMaxActivationStats]] = {}
    hooks = []
    for module_name, submodule in _iter_static_quant_targets(prefix):
        stats[module_name] = {'input': MinMaxActivationStats(), 'output': MinMaxActivationStats()}
        hooks.append(submodule.register_forward_pre_hook(_make_input_hook(stats, module_name)))
        hooks.append(submodule.register_forward_hook(_make_output_hook(stats, module_name)))
    prefix.eval()
    try:
        with torch.no_grad():
            for batch in calibration_loader:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                inputs = inputs.to(device=device, non_blocking=True, dtype=torch.float32)
                if inputs.ndim == 4:
                    inputs = inputs.to(memory_format=torch.channels_last)
                prefix(inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return {
        module_name: {
            'input': module_stats['input'].to_qparams(),
            'output': module_stats['output'].to_qparams(),
        }
        for module_name, module_stats in stats.items()
    }


def _make_static_wrapper(module: nn.Module, qparams: Dict[str, ActivationQParams]) -> Tuple[nn.Module, bool]:
    input_qparams = qparams['input']
    output_qparams = qparams['output']
    if isinstance(module, nn.Conv2d):
        return StaticQDQConv2d(module, input_qparams, output_qparams), True
    if isinstance(module, nn.Linear):
        return StaticQDQLinear(module, input_qparams, output_qparams), True
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        return StaticQDQBatchNormLike(module, input_qparams, output_qparams), True
    if isinstance(module, nn.modules.instancenorm._InstanceNorm):
        return StaticQDQInstanceNormLike(module, input_qparams, output_qparams), True
    if isinstance(module, nn.GroupNorm):
        return StaticQDQGroupNormLike(module, input_qparams, output_qparams), True
    if isinstance(module, nn.LayerNorm):
        return StaticQDQLayerNormLike(module, input_qparams, output_qparams), True
    return StaticQDQModuleAdapter(module, input_qparams, output_qparams), not any(True for _ in module.parameters(recurse=False))


def _replace_static_quant_targets(prefix: nn.Module, qparams: Dict[str, Dict[str, ActivationQParams]]) -> Tuple[int, Dict[str, int], Dict[str, int]]:
    replaced = 0
    module_type_counts: Counter[str] = Counter()
    float_weight_fallback_types: Counter[str] = Counter()
    for module_name, submodule in list(_iter_static_quant_targets(prefix)):
        parent, child_name = _get_parent_and_name(prefix, module_name)
        replacement, fully_weight_quantized = _make_static_wrapper(submodule, qparams[module_name])
        _set_child_module(parent, child_name, replacement)
        replaced += 1
        module_type_counts[type(submodule).__name__] += 1
        if not fully_weight_quantized and any(True for _ in submodule.parameters(recurse=False)):
            float_weight_fallback_types[type(submodule).__name__] += 1
    return replaced, dict(module_type_counts), dict(float_weight_fallback_types)


def wrap_backbone_with_static_int8_prefix(*, base_model: nn.Module, frozen_prefix_param_paths: List[str], calibration_loader, device: torch.device) -> Tuple[nn.Module, StaticPrefixQuantReport]:
    if not frozen_prefix_param_paths:
        return base_model, StaticPrefixQuantReport(enabled=False)

    prefix_gm, suffix_gm, frontier_count = _build_prefix_and_suffix_graphmodules(base_model, list(frozen_prefix_param_paths))
    prefix_gm = prefix_gm.to(device)
    try:
        prefix_gm = prefix_gm.to(memory_format=torch.channels_last)
    except Exception:
        pass
    prefix_gm.eval()
    for param in prefix_gm.parameters():
        param.requires_grad = False
    qparams = _calibrate_prefix_model(prefix_gm, calibration_loader, device)
    quantized_modules, module_type_counts, float_weight_fallback_types = _replace_static_quant_targets(prefix_gm, qparams)
    prefix_gm.eval()

    wrapper = FXStaticInt8PrefixBackbone(base_model, prefix_gm, suffix_gm, frontier_count)
    wrapper.enforce_frozen_eval()
    report = StaticPrefixQuantReport(
        enabled=True,
        prefix_units=len(frozen_prefix_param_paths),
        quantized_modules=quantized_modules,
        mode='full-static-int8-qdq-prefix',
        module_type_counts=module_type_counts,
        float_weight_fallback_types=float_weight_fallback_types,
    )
    return wrapper, report


# ---- Robust fallback path for backbones that torch.fx cannot symbolically trace (e.g. timm MobileViT) ----
import warnings

def _iter_named_ordered_param_layer_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    ordered: List[Tuple[str, nn.Module]] = []
    seen_targets = set()
    for target, module in model.named_modules():
        if not target or target in seen_targets:
            continue
        if _module_param_count(module) <= 0:
            continue
        seen_targets.add(target)
        ordered.append((target, module))
    return ordered


def _detach_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach_tree(v) for v in value)
    if isinstance(value, list):
        return [_detach_tree(v) for v in value]
    if isinstance(value, dict):
        return {k: _detach_tree(v) for k, v in value.items()}
    return value


class FallbackStaticQDQPrefixBackbone(nn.Module):
    def __init__(self, base: nn.Module, prefix_paths: List[str]) -> None:
        super().__init__()
        if not prefix_paths:
            raise ValueError('FallbackStaticQDQPrefixBackbone requires at least one frozen prefix path.')
        self.base = base
        self.in_features = getattr(base, 'in_features', None)
        self._forced_eval_paths = list(getattr(base, '_forced_eval_paths', []))
        self._prefix_paths = list(dict.fromkeys(prefix_paths))
        self._detach_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._install_detach_hooks()

    def _install_detach_hooks(self) -> None:
        for handle in self._detach_handles:
            handle.remove()
        self._detach_handles = []
        for path in self._prefix_paths:
            module = self.base.get_submodule(path)
            handle = module.register_forward_hook(lambda _m, _inp, out: _detach_tree(out))
            self._detach_handles.append(handle)

    def enforce_frozen_eval(self) -> None:
        for path in self._forced_eval_paths:
            self.base.get_submodule(path).eval()

    def state_dict(self, *args, **kwargs):
        return self.base.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True):
        out = self.base.load_state_dict(state_dict, strict=strict)
        self._install_detach_hooks()
        return out

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.train(mode)
        self.enforce_frozen_eval()
        return self

    def eval(self):
        return self.train(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)


def _calibrate_selected_modules(model: nn.Module, target_paths: List[str], calibration_loader, device: torch.device) -> Dict[str, Dict[str, ActivationQParams]]:
    stats: Dict[str, Dict[str, MinMaxActivationStats]] = {}
    hooks = []
    for module_name in target_paths:
        submodule = model.get_submodule(module_name)
        stats[module_name] = {'input': MinMaxActivationStats(), 'output': MinMaxActivationStats()}
        hooks.append(submodule.register_forward_pre_hook(_make_input_hook(stats, module_name)))
        hooks.append(submodule.register_forward_hook(_make_output_hook(stats, module_name)))
    model.eval()
    try:
        with torch.no_grad():
            for batch in calibration_loader:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                inputs = inputs.to(device=device, non_blocking=True, dtype=torch.float32)
                if inputs.ndim == 4:
                    inputs = inputs.to(memory_format=torch.channels_last)
                model(inputs)
    finally:
        for hook in hooks:
            hook.remove()
    return {
        module_name: {
            'input': module_stats['input'].to_qparams(),
            'output': module_stats['output'].to_qparams(),
        }
        for module_name, module_stats in stats.items()
    }


def _replace_selected_static_quant_targets(model: nn.Module, qparams: Dict[str, Dict[str, ActivationQParams]]) -> Tuple[int, Dict[str, int], Dict[str, int]]:
    replaced = 0
    module_type_counts: Counter[str] = Counter()
    float_weight_fallback_types: Counter[str] = Counter()
    for module_name in list(qparams.keys()):
        submodule = model.get_submodule(module_name)
        parent, child_name = _get_parent_and_name(model, module_name)
        replacement, fully_weight_quantized = _make_static_wrapper(submodule, qparams[module_name])
        _set_child_module(parent, child_name, replacement)
        replaced += 1
        module_type_counts[type(submodule).__name__] += 1
        if not fully_weight_quantized and any(True for _ in submodule.parameters(recurse=False)):
            float_weight_fallback_types[type(submodule).__name__] += 1
    return replaced, dict(module_type_counts), dict(float_weight_fallback_types)


def _iter_runtime_execution_ordered_param_layer_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    ordered: List[Tuple[str, nn.Module]] = []
    seen_targets = set()
    handles = []
    named_modules = list(model.named_modules())

    def _make_hook(target: str, module: nn.Module):
        def hook(_module, _inputs, _output):
            if target in seen_targets:
                return
            seen_targets.add(target)
            ordered.append((target, module))
        return hook

    for target, module in named_modules:
        if not target:
            continue
        if _module_param_count(module) <= 0:
            continue
        handles.append(module.register_forward_hook(_make_hook(target, module)))

    was_training = model.training
    model.eval()
    device = torch.device('cpu')
    for tensor in list(model.parameters()) + list(model.buffers()):
        device = tensor.device
        break
    dummy = torch.randn(1, 3, 224, 224, device=device, dtype=torch.float32)
    if dummy.ndim == 4:
        try:
            dummy = dummy.to(memory_format=torch.channels_last)
        except Exception:
            pass

    try:
        with torch.no_grad():
            model(dummy)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    if not ordered:
        raise RuntimeError(f'Runtime hook pass did not observe any parameterised layers in {type(model).__name__}.')
    return ordered


# Override with robust fallback.
def list_execution_ordered_param_layer_paths(model: nn.Module) -> List[str]:
    try:
        return [target for target, _module in _iter_runtime_execution_ordered_param_layer_modules(model)]
    except Exception as runtime_exc:
        try:
            return [target for target, _module, _node in _iter_execution_ordered_param_layer_nodes(model)]
        except Exception as fx_exc:
            warnings.warn(
                f"Runtime hook pass and FX tracing both failed while extracting execution-ordered param layers for {type(model).__name__}; "
                f"falling back to deterministic module declaration order. Runtime cause: {runtime_exc}. FX cause: {fx_exc}",
                RuntimeWarning,
            )
            return [target for target, _module in _iter_named_ordered_param_layer_modules(model)]


# Override with robust fallback.
def wrap_backbone_with_static_int8_prefix(*, base_model: nn.Module, frozen_prefix_param_paths: List[str], calibration_loader, device: torch.device) -> Tuple[nn.Module, StaticPrefixQuantReport]:
    if not frozen_prefix_param_paths:
        return base_model, StaticPrefixQuantReport(enabled=False)

    try:
        prefix_gm, suffix_gm, frontier_count = _build_prefix_and_suffix_graphmodules(base_model, list(frozen_prefix_param_paths))
        prefix_gm = prefix_gm.to(device)
        try:
            prefix_gm = prefix_gm.to(memory_format=torch.channels_last)
        except Exception:
            pass
        prefix_gm.eval()
        for param in prefix_gm.parameters():
            param.requires_grad = False
        qparams = _calibrate_prefix_model(prefix_gm, calibration_loader, device)
        quantized_modules, module_type_counts, float_weight_fallback_types = _replace_static_quant_targets(prefix_gm, qparams)
        prefix_gm.eval()

        wrapper = FXStaticInt8PrefixBackbone(base_model, prefix_gm, suffix_gm, frontier_count)
        wrapper.enforce_frozen_eval()
        report = StaticPrefixQuantReport(
            enabled=True,
            prefix_units=len(frozen_prefix_param_paths),
            quantized_modules=quantized_modules,
            mode='full-static-int8-qdq-prefix',
            module_type_counts=module_type_counts,
            float_weight_fallback_types=float_weight_fallback_types,
        )
        return wrapper, report
    except Exception as exc:
        warnings.warn(
            f"FX prefix split failed for {type(base_model).__name__}; using in-place static-QDQ prefix fallback with detach hooks on all frozen prefix layers. Root cause: {exc}",
            RuntimeWarning,
        )
        qparams = _calibrate_selected_modules(base_model, list(frozen_prefix_param_paths), calibration_loader, device)
        quantized_modules, module_type_counts, float_weight_fallback_types = _replace_selected_static_quant_targets(base_model, qparams)
        wrapper = FallbackStaticQDQPrefixBackbone(base_model, list(frozen_prefix_param_paths))
        wrapper.enforce_frozen_eval()
        report = StaticPrefixQuantReport(
            enabled=True,
            prefix_units=len(frozen_prefix_param_paths),
            quantized_modules=quantized_modules,
            mode='fallback-static-qdq-prefix-detach-hooks',
            module_type_counts=module_type_counts,
            float_weight_fallback_types=float_weight_fallback_types,
        )
        return wrapper, report
