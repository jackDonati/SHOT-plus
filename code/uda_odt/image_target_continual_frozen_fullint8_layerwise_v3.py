from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm

from data import DomainImageDataset, build_transforms, collect_domain_files
from loss import entropy
from network import ResBase, VGGBase, MobileViTv2Base, feat_bottleneck, feat_classifier
from quant_utils_fullint8_layerwise_v3 import (
    StaticPrefixQuantReport,
    list_execution_ordered_param_layer_paths,
    wrap_backbone_with_static_int8_prefix,
)


LR_GAMMA = 10.0
LR_POWER = 0.75


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot interpret '{value}' as a boolean value.")


def compose_seed(base_seed: int, *values: int) -> int:
    seed = int(base_seed) & 0xFFFFFFFF
    for value in values:
        seed = (seed * 1664525 + 1013904223 + int(value)) & 0xFFFFFFFF
    return seed


def seed_random_generators(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_seed(seed: int, deterministic: bool) -> None:
    seed_random_generators(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic)


def op_copy(optimizer: optim.Optimizer) -> optim.Optimizer:
    for param_group in optimizer.param_groups:
        param_group["lr0"] = param_group["lr"]
    return optimizer


def reset_optimizer_lrs(optimizer: optim.Optimizer) -> None:
    for param_group in optimizer.param_groups:
        if "lr0" in param_group:
            param_group["lr"] = param_group["lr0"]


def lr_scheduler(
    optimizer: optim.Optimizer,
    iter_num: int,
    max_iter: int,
    gamma: float = LR_GAMMA,
    power: float = LR_POWER,
) -> optim.Optimizer:
    max_iter = max(max_iter, 1)
    decay = (1 + gamma * iter_num / max_iter) ** (-power)
    for param_group in optimizer.param_groups:
        param_group["lr"] = param_group["lr0"] * decay
        param_group["weight_decay"] = 1e-3
        param_group["momentum"] = 0.9
        param_group["nesterov"] = True
    return optimizer

### ADDED

def resolve_amp_dtype(halfp: str | None) -> torch.dtype | None:
    if halfp is None:
        return None
    if halfp == "fp16":
        return torch.float16
    if halfp == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported AMP half precision mode: {halfp}")


def amp_autocast(device: torch.device, *, enabled: bool, halfp: str | None):
    amp_enabled = device.type == "cuda" and enabled
    autocast_kwargs = {"enabled": amp_enabled}

    amp_dtype = resolve_amp_dtype(halfp)
    if amp_dtype is not None:
        autocast_kwargs["dtype"] = amp_dtype

    return torch.amp.autocast("cuda", **autocast_kwargs)


def amp_grad_scaler(device: torch.device, *, enabled: bool, halfp: str | None):
    use_scaler = device.type == "cuda" and enabled and halfp != "bf16"
    return torch.amp.GradScaler("cuda", enabled=use_scaler)


def _to_device(batch, device: torch.device):
    if len(batch) == 3:
        inputs, labels, indices = batch
        return inputs.to(device, non_blocking=True), labels, indices
    inputs, labels = batch
    return inputs.to(device, non_blocking=True), labels, None


def _sorted_class_names(class_to_idx: Dict[str, int]) -> List[str]:
    return [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]


def _format_visda_per_class(
    all_label: torch.Tensor,
    predict: torch.Tensor,
    class_names: Sequence[str] | None,
) -> Tuple[float, str]:
    labels_np = all_label.numpy().astype(int)
    preds_np = predict.numpy().astype(int)

    if class_names is None:
        num_classes = int(max(labels_np.max(initial=0), preds_np.max(initial=0)) + 1)
        class_names = [str(i) for i in range(num_classes)]
    else:
        num_classes = len(class_names)

    matrix = confusion_matrix(labels_np, preds_np, labels=np.arange(num_classes))
    per_class = np.full(num_classes, np.nan, dtype=np.float64)
    present = matrix.sum(axis=1) > 0
    per_class[present] = matrix.diagonal()[present] / matrix.sum(axis=1)[present] * 100.0
    mean_per_class = float(np.nanmean(per_class)) if np.any(present) else 0.0

    details = []
    for idx, class_name in enumerate(class_names):
        value = per_class[idx]
        if np.isnan(value):
            details.append(f"{class_name}: n/a")
        else:
            details.append(f"{class_name}: {value:.2f}%")
    return mean_per_class, "\n".join(details)


def cal_acc(
    loader,
    netF,
    netB,
    netC,
    device: torch.device,
    flag: bool = False,
    class_names: Sequence[str] | None = None,
) -> Tuple[float, float | str]:
    wasF, wasB, wasC = netF.training, netB.training, netC.training
    netF.eval()
    netB.eval()
    netC.eval()
    start_test = True
    try:
        with torch.no_grad():
            for batch in loader:
                inputs, labels, _ = _to_device(batch, device)
                outputs = netC(netB(netF(inputs)))
                if start_test:
                    all_output = outputs.float().cpu()
                    all_label = labels.float()
                    start_test = False
                else:
                    all_output = torch.cat((all_output, outputs.float().cpu()), dim=0)
                    all_label = torch.cat((all_label, labels.float()), dim=0)
    finally:
        restore_module_training_state(netF, wasF)
        restore_module_training_state(netB, wasB)
        netC.train(wasC)

    probabilities = torch.softmax(all_output, dim=1)
    _, predict = torch.max(probabilities, 1)
    accuracy = torch.sum(predict.float() == all_label).item() / float(all_label.size(0))
    mean_ent = entropy(probabilities).mean().item()

    if flag:
        return _format_visda_per_class(all_label, predict, class_names)
    return accuracy * 100, mean_ent


def int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    value = value.strip()
    if value.lower() == "none":
        return None
    return int(value)

### ADDED

def half_precision_or_none(value: str | None) -> str | None:
    if value is None:
        return None
    lowered = value.strip().lower()

    if lowered == "none":
        return None

    if lowered in {"fp16", "bf16"}:
        return lowered

    raise argparse.ArgumentTypeError("--halfp must be one of: None, fp16, bf16")


def zero_one_float(value: str | float) -> float:
    ratio = float(value)
    if ratio < 0.0 or ratio > 1.0:
        raise argparse.ArgumentTypeError("--freeze_ratio must be in the [0, 1] range.")
    return ratio


@dataclass
class AdaptationUnit:
    name: str
    root_name: str
    module_paths: List[str]
    quantize_paths: List[str]
    trainable_param_count: int = 0


@dataclass
class FreezePlan:
    total_units: int
    frozen_units: List[AdaptationUnit]
    trainable_units: List[AdaptationUnit]
    quantized_modules: int
    effective_quantize_frozen: bool
    total_trainable_params: int = 0
    target_frozen_params: int = 0
    frozen_trainable_params: int = 0
    input_static_prefix_paths: List[str] = field(default_factory=list)

    @property
    def frozen_count(self) -> int:
        return len(self.frozen_units)


class QuantizedFrozenLinear(nn.Module):
    """Frozen Linear layer with post-training symmetric int8 weight-only quantization."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        qweight, scale = _quantize_weight_per_output_channel(linear.weight.detach())
        self.register_buffer("weight_q", qweight)
        self.register_buffer("weight_scale", scale)
        if linear.bias is not None:
            self.register_buffer("bias_fp32", linear.bias.detach().to(torch.float32))
        else:
            self.bias_fp32 = None

    def _dequantize_weight(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        weight_q = self.weight_q
        scale = self.weight_scale
        if device is not None:
            weight_q = weight_q.to(device=device)
            scale = scale.to(device=device)
        weight = weight_q.to(torch.float32) * scale.view(-1, 1)
        if dtype is not None:
            weight = weight.to(dtype=dtype)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize_weight(device=x.device, dtype=x.dtype)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x.device, dtype=x.dtype)
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, quantized=int8-weight-only, frozen=True"

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        weight = self._dequantize_weight()
        destination[prefix + "weight"] = weight if keep_vars else weight.detach()
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32
            destination[prefix + "bias"] = bias if keep_vars else bias.detach()


class QuantizedFrozenConv2d(nn.Module):
    """Frozen Conv2d layer with post-training symmetric int8 weight-only quantization."""

    def __init__(self, conv: nn.Conv2d) -> None:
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
        qweight, scale = _quantize_weight_per_output_channel(conv.weight.detach())
        self.register_buffer("weight_q", qweight)
        self.register_buffer("weight_scale", scale)
        if conv.bias is not None:
            self.register_buffer("bias_fp32", conv.bias.detach().to(torch.float32))
        else:
            self.bias_fp32 = None

    def _dequantize_weight(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        weight_q = self.weight_q
        scale = self.weight_scale
        if device is not None:
            weight_q = weight_q.to(device=device)
            scale = scale.to(device=device)
        view_shape = (-1,) + (1,) * (weight_q.ndim - 1)
        weight = weight_q.to(torch.float32) * scale.view(*view_shape)
        if dtype is not None:
            weight = weight.to(dtype=dtype)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize_weight(device=x.device, dtype=x.dtype)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x.device, dtype=x.dtype)

        if self.padding_mode != "zeros":
            padded = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            return F.conv2d(padded, weight, bias, self.stride, (0, 0), self.dilation, self.groups)
        return F.conv2d(x, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, dilation={self.dilation}, groups={self.groups}, quantized=int8-weight-only, frozen=True"
        )

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        weight = self._dequantize_weight()
        destination[prefix + "weight"] = weight if keep_vars else weight.detach()
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32
            destination[prefix + "bias"] = bias if keep_vars else bias.detach()


class QuantizedFrozenBatchNormLike(nn.Module):
    """Frozen BatchNorm-like module with int8 affine parameters and floating-point forward."""

    def __init__(self, module: nn.modules.batchnorm._BatchNorm) -> None:
        super().__init__()
        self.num_features = module.num_features
        self.eps = module.eps
        self.momentum = module.momentum
        self.affine = bool(module.affine)
        self.track_running_stats = bool(module.track_running_stats)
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

    def _dequantize_weight(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
        if not self.affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        qweight = self.weight_q
        scale = self.weight_scale
        if device is not None:
            qweight = qweight.to(device=device)
            scale = scale.to(device=device)
        weight = qweight.to(torch.float32) * scale
        if dtype is not None:
            weight = weight.to(dtype=dtype)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize_weight(device=x.device, dtype=x.dtype)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x.device, dtype=x.dtype)
        running_mean = self.running_mean.to(device=x.device, dtype=x.dtype) if isinstance(getattr(self, "running_mean", None), torch.Tensor) else None
        running_var = self.running_var.to(device=x.device, dtype=x.dtype) if isinstance(getattr(self, "running_var", None), torch.Tensor) else None
        use_batch_stats = running_mean is None or running_var is None
        out = F.batch_norm(
            x,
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
        return out

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            _save_state_tensor(destination, prefix + "weight", self._dequantize_weight(), keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_mean", getattr(self, "running_mean", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_var", getattr(self, "running_var", None), keep_vars)
        _save_state_tensor(destination, prefix + "num_batches_tracked", getattr(self, "num_batches_tracked", None), keep_vars)


class QuantizedFrozenInstanceNormLike(nn.Module):
    """Frozen InstanceNorm-like module with int8 affine parameters and floating-point forward."""

    def __init__(self, module: nn.modules.instancenorm._InstanceNorm) -> None:
        super().__init__()
        self.num_features = module.num_features
        self.eps = module.eps
        self.momentum = module.momentum
        self.affine = bool(module.affine)
        self.track_running_stats = bool(module.track_running_stats)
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

    def _dequantize_weight(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
        if not self.affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        qweight = self.weight_q
        scale = self.weight_scale
        if device is not None:
            qweight = qweight.to(device=device)
            scale = scale.to(device=device)
        weight = qweight.to(torch.float32) * scale
        if dtype is not None:
            weight = weight.to(dtype=dtype)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize_weight(device=x.device, dtype=x.dtype)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x.device, dtype=x.dtype)
        running_mean = self.running_mean.to(device=x.device, dtype=x.dtype) if isinstance(getattr(self, "running_mean", None), torch.Tensor) else None
        running_var = self.running_var.to(device=x.device, dtype=x.dtype) if isinstance(getattr(self, "running_var", None), torch.Tensor) else None
        use_input_stats = running_mean is None or running_var is None
        out = F.instance_norm(
            x,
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
        return out

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            _save_state_tensor(destination, prefix + "weight", self._dequantize_weight(), keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_mean", getattr(self, "running_mean", None), keep_vars)
        _save_state_tensor(destination, prefix + "running_var", getattr(self, "running_var", None), keep_vars)


class QuantizedFrozenGroupNormLike(nn.Module):
    """Frozen GroupNorm-like module with int8 affine parameters and floating-point forward."""

    def __init__(self, module: nn.GroupNorm) -> None:
        super().__init__()
        self.num_groups = module.num_groups
        self.num_channels = module.num_channels
        self.eps = module.eps
        self.affine = bool(module.affine)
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

    def _dequantize_weight(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
        if not self.affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        qweight = self.weight_q
        scale = self.weight_scale
        if device is not None:
            qweight = qweight.to(device=device)
            scale = scale.to(device=device)
        weight = qweight.to(torch.float32) * scale
        if dtype is not None:
            weight = weight.to(dtype=dtype)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize_weight(device=x.device, dtype=x.dtype)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x.device, dtype=x.dtype)
        out = F.group_norm(x, self.num_groups, weight, bias, self.eps)
        if isinstance(self.drop, nn.Module):
            out = self.drop(out)
        if isinstance(self.act, nn.Module):
            out = self.act(out)
        return out

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            _save_state_tensor(destination, prefix + "weight", self._dequantize_weight(), keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)


class QuantizedFrozenLayerNormLike(nn.Module):
    """Frozen LayerNorm-like module with int8 affine parameters and floating-point forward."""

    def __init__(self, module: nn.LayerNorm) -> None:
        super().__init__()
        self.normalized_shape = tuple(module.normalized_shape)
        self.eps = module.eps
        self.elementwise_affine = bool(module.elementwise_affine)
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

    def _dequantize_weight(self, *, device: torch.device | None = None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
        if not self.elementwise_affine or not isinstance(getattr(self, "weight_q", None), torch.Tensor):
            return None
        qweight = self.weight_q
        scale = self.weight_scale
        if device is not None:
            qweight = qweight.to(device=device)
            scale = scale.to(device=device)
        weight = (qweight.to(torch.float32) * scale).view(self.weight_shape)
        if dtype is not None:
            weight = weight.to(dtype=dtype)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self._dequantize_weight(device=x.device, dtype=x.dtype)
        bias = None
        if isinstance(getattr(self, "bias_fp32", None), torch.Tensor):
            bias = self.bias_fp32.to(device=x.device, dtype=x.dtype)
        out = F.layer_norm(x, self.normalized_shape, weight, bias, self.eps)
        if isinstance(self.drop, nn.Module):
            out = self.drop(out)
        if isinstance(self.act, nn.Module):
            out = self.act(out)
        return out

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        if self.elementwise_affine and isinstance(getattr(self, "weight_q", None), torch.Tensor):
            _save_state_tensor(destination, prefix + "weight", self._dequantize_weight(), keep_vars)
        _save_state_tensor(destination, prefix + "bias", getattr(self, "bias_fp32", None), keep_vars)


def _format_ratio_token(value: float) -> str:
    token = f"{value:.4f}".rstrip("0").rstrip(".")
    return (token or "0").replace(".", "p")



def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    if path == "":
        return root
    return root.get_submodule(path)



def _get_parent_and_name(root: nn.Module, path: str) -> Tuple[nn.Module, str]:
    if "." not in path:
        return root, path
    parent_path, child_name = path.rsplit(".", 1)
    return root.get_submodule(parent_path), child_name



def _set_child_module(parent: nn.Module, child_name: str, new_module: nn.Module) -> None:
    if child_name.isdigit():
        parent[int(child_name)] = new_module
    else:
        setattr(parent, child_name, new_module)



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


def _save_state_tensor(destination, key: str, value, keep_vars) -> None:
    if value is None:
        return
    if isinstance(value, torch.Tensor):
        destination[key] = value if keep_vars else value.detach()


def _quantize_module_path_inplace(root: nn.Module, path: str) -> int:
    module = _get_submodule(root, path)
    if isinstance(
        module,
        (
            QuantizedFrozenConv2d,
            QuantizedFrozenLinear,
            QuantizedFrozenBatchNormLike,
            QuantizedFrozenInstanceNormLike,
            QuantizedFrozenGroupNormLike,
            QuantizedFrozenLayerNormLike,
        ),
    ):
        return 0
    if isinstance(module, nn.Conv2d):
        parent, child_name = _get_parent_and_name(root, path)
        _set_child_module(parent, child_name, QuantizedFrozenConv2d(module))
        return 1
    if isinstance(module, nn.Linear):
        parent, child_name = _get_parent_and_name(root, path)
        _set_child_module(parent, child_name, QuantizedFrozenLinear(module))
        return 1
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        parent, child_name = _get_parent_and_name(root, path)
        _set_child_module(parent, child_name, QuantizedFrozenBatchNormLike(module))
        return 1
    if isinstance(module, nn.modules.instancenorm._InstanceNorm):
        parent, child_name = _get_parent_and_name(root, path)
        _set_child_module(parent, child_name, QuantizedFrozenInstanceNormLike(module))
        return 1
    if isinstance(module, nn.GroupNorm):
        parent, child_name = _get_parent_and_name(root, path)
        _set_child_module(parent, child_name, QuantizedFrozenGroupNormLike(module))
        return 1
    if isinstance(module, nn.LayerNorm):
        parent, child_name = _get_parent_and_name(root, path)
        _set_child_module(parent, child_name, QuantizedFrozenLayerNormLike(module))
        return 1

    count = 0
    for child_name, _ in list(module.named_children()):
        child_path = f"{path}.{child_name}" if path else child_name
        count += _quantize_module_path_inplace(root, child_path)
    return count


def enforce_module_eval_constraints(module: nn.Module) -> None:
    if hasattr(module, "enforce_frozen_eval") and callable(getattr(module, "enforce_frozen_eval")):
        module.enforce_frozen_eval()
        return
    for path in getattr(module, "_forced_eval_paths", []):
        _get_submodule(module, path).eval()



def restore_module_training_state(module: nn.Module, was_training: bool) -> None:
    module.train(was_training)
    enforce_module_eval_constraints(module)



def _module_param_count_recurse_false(module: nn.Module) -> int:
    return sum(int(param.numel()) for param in module.parameters(recurse=False))


def _build_execution_ordered_backbone_units(netF) -> List[AdaptationUnit]:
    units: List[AdaptationUnit] = []
    for path in list_execution_ordered_param_layer_paths(netF):
        units.append(
            AdaptationUnit(
                name=f"F.{path}",
                root_name="netF",
                module_paths=[path],
                quantize_paths=[path],
            )
        )
    return units


def _build_bottleneck_units(netB) -> List[AdaptationUnit]:
    units: List[AdaptationUnit] = []
    ordered_paths: List[str] = ["bottleneck"]
    if getattr(netB, "type", None) in {"bn", "bn_relu", "bn_relu_drop"}:
        ordered_paths.append("bn")
    for path in ordered_paths:
        if not hasattr(netB, path):
            continue
        module = getattr(netB, path)
        if _module_param_count_recurse_false(module) <= 0:
            continue
        units.append(
            AdaptationUnit(
                name=f"B.{path}",
                root_name="netB",
                module_paths=[path],
                quantize_paths=[path],
            )
        )
    return units


def build_adaptation_units(args, netF, netB) -> List[AdaptationUnit]:
    units: List[AdaptationUnit] = []
    if args.lr_decay1 > 0:
        units.extend(_build_execution_ordered_backbone_units(netF))
    if args.lr_decay2 > 0:
        units.extend(_build_bottleneck_units(netB))
    return units


def _count_trainable_params_in_unit(unit: AdaptationUnit, roots: Dict[str, nn.Module]) -> int:
    root = roots[unit.root_name]
    seen_param_ids = set()
    count = 0
    for path in unit.module_paths:
        module = _get_submodule(root, path)
        for param in module.parameters(recurse=True):
            param_id = id(param)
            if param_id in seen_param_ids:
                continue
            seen_param_ids.add(param_id)
            if param.requires_grad:
                count += param.numel()
    return count



def annotate_adaptation_unit_param_counts(units: List[AdaptationUnit], netF, netB) -> int:
    roots = {"netF": netF, "netB": netB}
    total = 0
    for unit in units:
        unit.trainable_param_count = _count_trainable_params_in_unit(unit, roots)
        total += unit.trainable_param_count
    return total



def select_freeze_unit_count_by_param_budget(
    units: List[AdaptationUnit],
    freeze_ratio: float,
    freeze_from: str,
) -> Tuple[int, int, int, int]:
    total_trainable_params = sum(unit.trainable_param_count for unit in units)
    if freeze_ratio <= 0.0 or total_trainable_params <= 0:
        return 0, total_trainable_params, 0, 0

    target_frozen_params = min(total_trainable_params, int(round(freeze_ratio * total_trainable_params)))
    ordered_units = units if freeze_from == "input" else list(reversed(units))

    prefix_sums = [0]
    for unit in ordered_units:
        prefix_sums.append(prefix_sums[-1] + unit.trainable_param_count)

    def _selection_key(freeze_count: int):
        frozen_params = prefix_sums[freeze_count]
        return (abs(frozen_params - target_frozen_params), frozen_params > target_frozen_params, freeze_count)

    freeze_units = min(range(len(prefix_sums)), key=_selection_key)
    frozen_trainable_params = prefix_sums[freeze_units]
    return freeze_units, total_trainable_params, target_frozen_params, frozen_trainable_params


def apply_freeze_quantization_policy(args, netF, netB) -> FreezePlan:
    for param in netF.parameters():
        param.requires_grad = args.lr_decay1 > 0
    for param in netB.parameters():
        param.requires_grad = args.lr_decay2 > 0

    setattr(netF, "_forced_eval_paths", [])
    setattr(netB, "_forced_eval_paths", [])

    units = build_adaptation_units(args, netF, netB)
    total_units = len(units)
    total_trainable_params = annotate_adaptation_unit_param_counts(units, netF, netB)
    if total_units == 0:
        return FreezePlan(
            total_units=0,
            frozen_units=[],
            trainable_units=[],
            quantized_modules=0,
            effective_quantize_frozen=False,
            total_trainable_params=0,
            target_frozen_params=0,
            frozen_trainable_params=0,
            input_static_prefix_paths=[],
        )

    freeze_units, total_trainable_params, target_frozen_params, frozen_trainable_params = select_freeze_unit_count_by_param_budget(
        units,
        args.freeze_ratio,
        args.freeze_from,
    )

    if freeze_units == 0:
        return FreezePlan(
            total_units=total_units,
            frozen_units=[],
            trainable_units=units,
            quantized_modules=0,
            effective_quantize_frozen=False,
            total_trainable_params=total_trainable_params,
            target_frozen_params=target_frozen_params,
            frozen_trainable_params=0,
            input_static_prefix_paths=[],
        )

    if args.freeze_from == "input":
        frozen_units = units[:freeze_units]
        trainable_units = units[freeze_units:]
    else:
        frozen_units = units[-freeze_units:]
        trainable_units = units[:-freeze_units]

    roots = {"netF": netF, "netB": netB}
    forced_eval_paths: Dict[str, List[str]] = {"netF": [], "netB": []}

    for unit in frozen_units:
        root = roots[unit.root_name]
        for path in unit.module_paths:
            module = _get_submodule(root, path)
            module.eval()
            forced_eval_paths[unit.root_name].append(path)
            for param in module.parameters(recurse=True):
                param.requires_grad = False

    setattr(netF, "_forced_eval_paths", sorted(set(forced_eval_paths["netF"])))
    setattr(netB, "_forced_eval_paths", sorted(set(forced_eval_paths["netB"])))
    enforce_module_eval_constraints(netF)
    enforce_module_eval_constraints(netB)

    input_static_prefix_paths: List[str] = []
    if args.freeze_from == "input" and args.quantize_frozen:
        input_static_prefix_paths = [unit.module_paths[0] for unit in frozen_units if unit.root_name == "netF"]

    effective_quantize_frozen = bool(args.quantize_frozen and frozen_units)
    quantized_modules = 0
    if effective_quantize_frozen:
        static_prefix_path_set = set(input_static_prefix_paths)
        for unit in frozen_units:
            root = roots[unit.root_name]
            for path in unit.quantize_paths:
                if unit.root_name == "netF" and path in static_prefix_path_set:
                    continue
                quantized_modules += _quantize_module_path_inplace(root, path)
        enforce_module_eval_constraints(netF)
        enforce_module_eval_constraints(netB)

    return FreezePlan(
        total_units=total_units,
        frozen_units=frozen_units,
        trainable_units=trainable_units,
        quantized_modules=quantized_modules,
        effective_quantize_frozen=effective_quantize_frozen,
        total_trainable_params=total_trainable_params,
        target_frozen_params=target_frozen_params,
        frozen_trainable_params=frozen_trainable_params,
        input_static_prefix_paths=input_static_prefix_paths,
    )


def log_freeze_plan(args, freeze_plan: FreezePlan, static_prefix_report: StaticPrefixQuantReport | None = None) -> None:
    if static_prefix_report is None:
        static_prefix_report = StaticPrefixQuantReport(enabled=False)

    if freeze_plan.total_units == 0:
        log_and_print(args, "[Freeze] No adaptable layers are active under the current lr_decay settings.")
        return

    if freeze_plan.frozen_count == 0:
        log_and_print(
            args,
            f"[Freeze] Disabled. Adaptable layers available: {freeze_plan.total_units}. Trainable params in scope: {freeze_plan.total_trainable_params}.",
        )
        if not static_prefix_report.enabled:
            log_and_print(args, "[Quant] Disabled for frozen layers.")
        return

    effective_ratio = 0.0
    if freeze_plan.total_trainable_params > 0:
        effective_ratio = freeze_plan.frozen_trainable_params / freeze_plan.total_trainable_params

    log_and_print(
        args,
        f"[Freeze] Frozen {freeze_plan.frozen_count}/{freeze_plan.total_units} adaptable layers from the {args.freeze_from} side to get as close as possible to {freeze_plan.target_frozen_params}/{freeze_plan.total_trainable_params} trainable parameters (requested freeze_ratio={args.freeze_ratio:.4f}).",
    )
    log_and_print(
        args,
        f"[Freeze] Effective frozen trainable params: {freeze_plan.frozen_trainable_params}/{freeze_plan.total_trainable_params} ({effective_ratio * 100.0:.2f}%).",
    )
    log_and_print(args, "[Freeze] Frozen layers: " + ", ".join(unit.name for unit in freeze_plan.frozen_units))
    if freeze_plan.trainable_units:
        log_and_print(args, "[Freeze] Remaining trainable layers: " + ", ".join(unit.name for unit in freeze_plan.trainable_units))
    else:
        log_and_print(args, "[Freeze] Remaining trainable layers: none")

    if static_prefix_report.enabled:
        per_class_desc = ", ".join(
            f"{class_idx}:{count}" for class_idx, count in sorted(static_prefix_report.per_class_counts.items())
        )
        if not per_class_desc:
            per_class_desc = "n/a"
        log_and_print(
            args,
            f"[Quant] Input-side frozen prefix of netF quantized with calibrated full static int8 Q/DQ ({static_prefix_report.mode}) on {static_prefix_report.prefix_units} frozen netF layers and {static_prefix_report.quantized_modules} wrapped prefix modules.",
        )
        log_and_print(
            args,
            f"[Quant] Calibration subset: {static_prefix_report.calibration_samples} source images, fraction={static_prefix_report.calibration_fraction:.4f}, class-mixed stratified sampling. Per-class samples -> {per_class_desc}",
        )
        if getattr(static_prefix_report, "module_type_counts", None):
            type_desc = ", ".join(
                f"{name}:{count}" for name, count in sorted(static_prefix_report.module_type_counts.items())
            )
            log_and_print(args, f"[Quant] Wrapped prefix module types -> {type_desc}")
        if getattr(static_prefix_report, "float_weight_fallback_types", None):
            fallback_desc = ", ".join(
                f"{name}:{count}" for name, count in sorted(static_prefix_report.float_weight_fallback_types.items())
            )
            if fallback_desc:
                log_and_print(
                    args,
                    f"[Quant] Float-weight fallback inside the static prefix was still needed for these wrapped parametric module types: {fallback_desc}",
                )
        log_and_print(
            args,
            "[Quant] The quantized prefix runs in detached forward-only mode and its last dequantized activation frontier is fed to the remaining floating-point suffix.",
        )

    if freeze_plan.effective_quantize_frozen and freeze_plan.quantized_modules > 0:
        log_and_print(
            args,
            f"[Quant] Applied post-source symmetric int8 weight-only quantization to {freeze_plan.quantized_modules} additional frozen modules outside the static input prefix (if any).",
        )
    elif not static_prefix_report.enabled:
        log_and_print(args, "[Quant] Disabled for frozen layers.")


def _split_files(
    files: Sequence[Path],
    train_split: int | None,
    seed: int,
) -> Tuple[List[Path], List[Path]]:
    files = list(files)
    if not files:
        return [], []
    if train_split is None:
        return files, files

    train_ratio = max(1, min(99, train_split)) / 100.0
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(len(files), generator=generator).tolist()
    train_size = max(1, int(len(files) * train_ratio))
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    if not test_indices:
        test_indices = indices[:1]

    train_files = [files[i] for i in train_indices]
    test_files = [files[i] for i in test_indices]
    return train_files, test_files


@dataclass(eq=False)
class SampleRecord:
    path: Path
    domain_pos: int
    index: int
    gt_label: int
    pseudo_label: int = -1
    softmax: torch.Tensor | None = None
    confidence: float = 0.0


@dataclass
class DomainStream:
    name: str
    original_index: int
    seq_pos: int
    train_dataset: DomainImageDataset
    test_loader: DataLoader
    train_length: int
    num_cont_batches: int


class ReplayBuffer:
    def __init__(self, num_domains: int, class_num: int, class_buffer_size: int, seed: int) -> None:
        self.class_buffer_size = max(0, class_buffer_size)
        self.class_num = class_num
        self.num_domains = num_domains
        self._rng = random.Random(seed)
        self._storage: Dict[Tuple[int, int], List[SampleRecord]] = {
            (domain_idx, class_idx): [] for domain_idx in range(num_domains) for class_idx in range(class_num)
        }

    @property
    def capacity(self) -> int:
        return self.class_buffer_size * self.class_num * self.num_domains

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._storage.values())

    def iter_domain(self, domain_pos: int) -> Iterable[SampleRecord]:
        for class_idx in range(self.class_num):
            for record in self._storage[(domain_pos, class_idx)]:
                yield record

    def all_records(self) -> List[SampleRecord]:
        records: List[SampleRecord] = []
        for bucket in self._storage.values():
            records.extend(bucket)
        return records

    def sample(self, amount: int | None) -> List[SampleRecord]:
        records = self.all_records()
        if not records or self.class_buffer_size == 0:
            return []
        if amount is None or amount >= len(records):
            return list(records)
        if amount <= 0:
            return []
        return self._rng.sample(records, amount)

    def drop_inconsistent(self) -> int:
        removed = 0
        for key, bucket in self._storage.items():
            consistent = [
                rec for rec in bucket if rec.softmax is not None and int(rec.softmax.argmax().item()) == rec.pseudo_label
            ]
            removed += len(bucket) - len(consistent)
            self._storage[key] = consistent
        return removed

    def _rng_sample(self, pool: List[SampleRecord], amount: int) -> List[SampleRecord]:
        if amount <= 0 or not pool:
            return []
        if amount >= len(pool):
            return list(pool)
        return self._rng.sample(pool, amount)

    def update_domain(self, domain_pos: int, new_records: List[SampleRecord]) -> None:
        if self.class_buffer_size == 0:
            return

        grouped_new: Dict[int, List[SampleRecord]] = {c: [] for c in range(self.class_num)}
        for record in new_records:
            if record.pseudo_label < 0 or record.pseudo_label >= self.class_num:
                continue
            grouped_new[record.pseudo_label].append(record)

        for class_idx in range(self.class_num):
            bucket_key = (domain_pos, class_idx)
            current_bucket = self._storage[bucket_key]
            candidates = grouped_new.get(class_idx, [])
            candidates = [
                rec
                for rec in candidates
                if rec.softmax is not None and int(rec.softmax.argmax().item()) == rec.pseudo_label
            ]
            candidates.sort(key=lambda rec: rec.confidence, reverse=True)
            take: List[SampleRecord] = candidates[: self.class_buffer_size]
            remaining_slots = self.class_buffer_size - len(take)
            if remaining_slots > 0 and current_bucket:
                taken_ids = {id(record) for record in take}
                fill_candidates = [
                    rec for rec in current_bucket if id(rec) not in taken_ids and rec.softmax is not None
                ]
                fill = self._rng_sample(fill_candidates, remaining_slots)
                take.extend(fill)
            self._storage[bucket_key] = take


class RecordImageDataset(Dataset):
    def __init__(self, records: Sequence[SampleRecord], transform) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        try:
            with Image.open(record.path) as img:
                image = img.convert("RGB")
        except Exception as exc:
            print(f"[ReplayDataset] Error reading: {record.path} -> {exc}")
            raise
        if self.transform is not None:
            image = self.transform(image)
        return image, record.pseudo_label



class CalibrationImageDataset(Dataset):
    def __init__(self, files: Sequence[Path], transform) -> None:
        self.files = list(files)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        try:
            with Image.open(path) as img:
                image = img.convert("RGB")
        except Exception as exc:
            print(f"[QuantCalibration] Error reading: {path} -> {exc}")
            raise
        if self.transform is not None:
            image = self.transform(image)
        return image


def _calibration_fraction_for_dataset(args) -> float:
    if args.dset == "VISDA-C":
        return 0.01
    return 0.10



def build_source_quant_calibration_loader(args, device: torch.device):
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=args.data_root,
        dataset_name=args.dset,
        domains=[args.source_domain],
    )
    source_files = files_by_domain[args.source_domain]
    source_dataset = DomainImageDataset(
        source_files,
        class_to_idx,
        transform=None,
        return_index=False,
    )
    if len(source_dataset) == 0:
        raise RuntimeError("Source calibration dataset is empty.")

    fraction = _calibration_fraction_for_dataset(args)
    per_class_indices: Dict[int, List[int]] = {class_idx: [] for class_idx in range(args.class_num)}
    for sample_idx, target in enumerate(source_dataset.targets):
        per_class_indices[int(target)].append(sample_idx)

    selected_indices: List[int] = []
    per_class_counts: Dict[int, int] = {}
    for class_idx in range(args.class_num):
        bucket = per_class_indices.get(class_idx, [])
        if not bucket:
            continue
        quota = max(1, math.ceil(len(bucket) * fraction))
        class_rng = random.Random(compose_seed(args.seed, 911, class_idx))
        class_rng.shuffle(bucket)
        chosen = bucket[:quota]
        per_class_counts[class_idx] = len(chosen)
        selected_indices.extend(chosen)

    mix_rng = random.Random(compose_seed(args.seed, 919, len(selected_indices)))
    mix_rng.shuffle(selected_indices)
    calibration_files = [source_dataset.files[idx] for idx in selected_indices]
    calibration_dataset = CalibrationImageDataset(calibration_files, transform=args.eval_transform)
    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=max(1, min(args.inference_batch_size, 128)),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    metadata = {
        "num_samples": len(calibration_dataset),
        "fraction": fraction,
        "per_class_counts": per_class_counts,
    }
    return calibration_loader, metadata



def maybe_enable_input_static_quantization(args, netF, freeze_plan: FreezePlan, device: torch.device):
    if not freeze_plan.input_static_prefix_paths:
        return netF, StaticPrefixQuantReport(enabled=False)

    calibration_loader, calibration_metadata = build_source_quant_calibration_loader(args, device)
    netF_quantized, static_report = wrap_backbone_with_static_int8_prefix(
        base_model=netF,
        frozen_prefix_param_paths=freeze_plan.input_static_prefix_paths,
        calibration_loader=calibration_loader,
        device=device,
    )
    static_report.calibration_samples = calibration_metadata["num_samples"]
    static_report.calibration_fraction = calibration_metadata["fraction"]
    static_report.per_class_counts = calibration_metadata["per_class_counts"]
    return netF_quantized, static_report


def _records_from_indices(
    labels: torch.Tensor,
    indices: torch.Tensor,
    domain_pos: int,
    train_dataset: DomainImageDataset,
) -> List[SampleRecord]:
    records: List[SampleRecord] = []
    labels_list = labels.tolist()
    indices_list = indices.tolist()
    for label, index in zip(labels_list, indices_list):
        records.append(
            SampleRecord(
                path=train_dataset.files[int(index)],
                domain_pos=domain_pos,
                index=int(index),
                gt_label=int(label),
            )
        )
    return records


def _build_record_loader(
    records: Sequence[SampleRecord],
    *,
    transform,
    batch_size: int,
    shuffle: bool,
    seed: int,
    device: torch.device,
    drop_last: bool,
) -> DataLoader:
    dataset = RecordImageDataset(records, transform=transform)
    loader_generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=loader_generator,
    )


def _run_inference(
    records: List[SampleRecord],
    netF,
    netB,
    netC,
    device: torch.device,
    batch_size: int,
    transform,
    seed: int,
    use_amp: bool,
    halfp: str | None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    loader = _build_record_loader(
        records,
        transform=transform,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        device=device,
        drop_last=False,
    )
    feats: List[torch.Tensor] = []
    outputs: List[torch.Tensor] = []

    wasF, wasB = netF.training, netB.training
    netF.eval()
    netB.eval()
    old_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        with torch.no_grad(), amp_autocast(device, enabled=use_amp, halfp=halfp):
            for inputs, _ in loader:
                inputs = inputs.to(device=device, non_blocking=True).to(memory_format=torch.channels_last)
                features = netB(netF(inputs))
                logits = netC(features)
                feats.append(features.float().cpu())
                outputs.append(logits.float().cpu())
    finally:
        torch.backends.cudnn.benchmark = old_bench
        restore_module_training_state(netF, wasF)
        restore_module_training_state(netB, wasB)

    return torch.cat(feats, dim=0), torch.cat(outputs, dim=0)


def assign_pseudo_labels(
    records: List[SampleRecord],
    netF,
    netB,
    netC,
    device: torch.device,
    args,
) -> np.ndarray:
    if not records:
        return np.array([], dtype=np.int64)

    all_fea, all_output = _run_inference(
        records,
        netF,
        netB,
        netC,
        device,
        args.inference_batch_size,
        args.eval_transform,
        compose_seed(args.seed, 41, len(records)),
        args.amp,
        args.halfp
    )
    probabilities = torch.softmax(all_output, dim=1)
    _, predict = torch.max(probabilities, 1)

    if args.distance == "cosine":
        all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1)), dim=1)
        all_fea = F.normalize(all_fea, dim=1)

    all_fea_np = all_fea.float().cpu().numpy()
    aff = probabilities.float().cpu().numpy()
    predict_np = predict.numpy()
    K = aff.shape[1]

    for _ in range(2):
        initc = aff.transpose().dot(all_fea_np)
        initc = initc / (1e-8 + aff.sum(axis=0)[:, None])
        cls_count = np.eye(K)[predict_np].sum(axis=0)
        labelset = np.where(cls_count > args.threshold)[0]
        if len(labelset) == 0:
            labelset = np.arange(K)
        dd = cdist(all_fea_np, initc[labelset], args.distance)
        pred_label = dd.argmin(axis=1)
        predict_np = labelset[pred_label]
        aff = np.eye(K)[predict_np]

    return predict_np.astype(np.int64)


def refresh_soft_labels(
    records: List[SampleRecord],
    netF,
    netB,
    netC,
    device: torch.device,
    args,
) -> None:
    if not records:
        return
    _, logits = _run_inference(
        records,
        netF,
        netB,
        netC,
        device,
        args.inference_batch_size,
        args.eval_transform,
        compose_seed(args.seed, 53, len(records)),
        args.amp,
        args.halfp
    )
    probs = torch.softmax(logits, dim=1)
    for record, prob in zip(records, probs):
        record.softmax = prob.cpu()
        record.confidence = float(record.softmax.max().item())


def estimate_domain_updates(
    domain: DomainStream,
    args,
    available_records: int,
) -> int:
    if args.max_epoch <= 0:
        return 1
    current_domain_capacity = args.class_num * args.class_buffer_size
    replay_upper = available_records + current_domain_capacity
    if args.replay is not None:
        replay_upper = min(max(0, args.replay), replay_upper)
    replay_upper = max(0, replay_upper)
    ut_upper = max(1, args.continual_batch_size) + replay_upper
    mini_batches = max(1, math.ceil(ut_upper / max(1, args.batch_size)))
    return max(1, args.max_epoch * domain.num_cont_batches * mini_batches)


def estimate_total_updates(domains: Sequence[DomainStream], args) -> int:
    total = 0
    per_domain_capacity = args.class_num * args.class_buffer_size
    for domain in domains:
        available_before_domain = domain.seq_pos * per_domain_capacity
        total += estimate_domain_updates(domain, args, available_before_domain)
    return max(1, total)


def log_and_print(args, message: str) -> None:
    tqdm.write(message, file=sys.stdout)
    sys.stdout.flush()
    args.out_file.write(message + "\n")
    args.out_file.flush()


def prepare_domain_streams(
    args,
    device: torch.device,
    domain_names: Sequence[str],
) -> List[DomainStream]:
    selected_domains = [args.source_domain] + [domain_names[idx] for idx in args.target_sequence]
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=args.data_root,
        dataset_name=args.dset,
        domains=selected_domains,
    )
    args.class_names = _sorted_class_names(class_to_idx)

    loader_workers = 0 if args.deterministic else args.worker
    streams: List[DomainStream] = []
    for seq_pos, domain_index in enumerate(args.target_sequence):
        domain_name = domain_names[domain_index]
        files = files_by_domain[domain_name]
        train_files, test_files = _split_files(files, args.train_split, seed=args.seed + seq_pos)
        train_dataset = DomainImageDataset(
            train_files,
            class_to_idx,
            transform=None,
            return_index=True,
        )
        test_dataset = DomainImageDataset(
            test_files,
            class_to_idx,
            transform=args.eval_transform,
            return_index=True,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=loader_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=False,
        )
        if len(train_dataset) == 0:
            raise RuntimeError(f"Target domain '{domain_name}' has no samples for training.")
        num_cont_batches = max(1, math.ceil(len(train_dataset) / args.continual_batch_size))
        streams.append(
            DomainStream(
                name=domain_name,
                original_index=domain_index,
                seq_pos=seq_pos,
                train_dataset=train_dataset,
                test_loader=test_loader,
                train_length=len(train_dataset),
                num_cont_batches=num_cont_batches,
            )
        )
    return streams


def build_optimizer(args, netF, netB) -> optim.Optimizer | None:
    param_group = []
    for param in netF.parameters():
        if param.requires_grad:
            param_group.append({"params": param, "lr": args.lr * args.lr_decay1})
    for param in netB.parameters():
        if param.requires_grad:
            param_group.append({"params": param, "lr": args.lr * args.lr_decay2})
    if not param_group:
        return None
    optimizer = optim.SGD(param_group)
    return op_copy(optimizer)


def continual_adaptation(args, device: torch.device) -> None:
    streams = prepare_domain_streams(args, device, args.domain_names)
    buffer = ReplayBuffer(len(streams), args.class_num, args.class_buffer_size, seed=args.seed)
    est_total_updates = estimate_total_updates(streams, args)

    if args.net.startswith("res"):
        netF = ResBase(args.net).to(device)
    elif args.net.startswith("vgg"):
        netF = VGGBase(args.net).to(device)
    elif args.net.startswith("mobilevit"):
        netF = MobileViTv2Base(args.net).to(device)
    else:
        raise ValueError(f"Unsupported backbone {args.net}")

    netB = feat_bottleneck(
        feature_dim=netF.in_features,
        bottleneck_dim=args.bottleneck,
        type=args.classifier,
    ).to(device)
    netC = feat_classifier(
        class_num=args.class_num,
        bottleneck_dim=args.bottleneck,
        type=args.layer,
    ).to(device)

    netF = netF.to(memory_format=torch.channels_last)
    netB = netB.to(memory_format=torch.channels_last)

    netF.load_state_dict(torch.load(args.output_dir_src / f"{args.net}_source_F.pt", map_location=device))
    netB.load_state_dict(torch.load(args.output_dir_src / f"{args.net}_source_B.pt", map_location=device))
    netC.load_state_dict(torch.load(args.output_dir_src / f"{args.net}_source_C.pt", map_location=device))
    netC.eval()
    for param in netC.parameters():
        param.requires_grad = False

    freeze_plan = apply_freeze_quantization_policy(args, netF, netB)
    netF, static_prefix_report = maybe_enable_input_static_quantization(args, netF, freeze_plan, device)

    progress_bar = tqdm(total=est_total_updates, dynamic_ncols=True, desc="Continual SHOT", file=sys.stdout)
    log_freeze_plan(args, freeze_plan, static_prefix_report)
    acc_matrix = np.full((len(streams), len(streams)), np.nan, dtype=np.float32)

    for domain_pos, domain in enumerate(streams):
        optimizer = build_optimizer(args, netF, netB)
        if optimizer is not None:
            reset_optimizer_lrs(optimizer)
        scaler = amp_grad_scaler(device, enabled=args.amp, halfp=args.halfp)
        domain_iter = 0
        domain_max_iter = estimate_domain_updates(domain, args, len(buffer))
        train_steps_this_domain = 0

        netF.train()
        netB.train()
        enforce_module_eval_constraints(netF)
        enforce_module_eval_constraints(netB)

        log_and_print(
            args,
            f"\n=== Adapting to {domain.name} ({domain_pos + 1}/{len(streams)}) - {domain.train_length} samples ===",
        )

        stream_targets = torch.tensor(domain.train_dataset.targets, dtype=torch.long)
        stream_indices = torch.arange(len(domain.train_dataset), dtype=torch.long)
        stream_dataset = TensorDataset(stream_targets, stream_indices)
        stream_loader = DataLoader(
            stream_dataset,
            batch_size=args.continual_batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=0,
            generator=torch.Generator().manual_seed(compose_seed(args.seed, 71, domain.seq_pos)),
        )

        continual_batch_idx = 0
        for labels, indices in stream_loader:
            if indices.numel() == 0:
                continue
            continual_batch_idx += 1
            records_new = _records_from_indices(labels, indices, domain_pos, domain.train_dataset)
            replay_records = buffer.sample(args.replay)
            union_records = records_new + replay_records
            pseudo_labels = assign_pseudo_labels(union_records, netF, netB, netC, device, args)
            for record, label in zip(union_records, pseudo_labels):
                record.pseudo_label = int(label)

            if optimizer is not None and args.max_epoch > 0 and union_records:
                if args.lr_scope == "session":
                    session_max_iter = max(1, args.max_epoch * math.ceil(len(union_records) / max(1, args.batch_size)))
                    session_iter = 0
                for epoch in range(args.max_epoch):
                    epoch_seed = compose_seed(args.seed, 83, domain_pos, continual_batch_idx, epoch)
                    if args.deterministic:
                        seed_random_generators(epoch_seed)
                    session_loader = _build_record_loader(
                        union_records,
                        transform=args.train_transform,
                        batch_size=args.batch_size,
                        shuffle=True,
                        seed=epoch_seed,
                        device=device,
                        drop_last=True,
                    )
                    for mini_idx, (mini_inputs, pseudo_targets) in enumerate(session_loader):
                        if mini_inputs.size(0) < 2:
                            continue
                        mini_inputs = mini_inputs.to(device=device, non_blocking=True).to(memory_format=torch.channels_last)
                        pseudo_targets = pseudo_targets.to(device=device, non_blocking=True)
                        optimizer.zero_grad(set_to_none=True)

                        if args.use_lr_decay:
                            if args.lr_scope == "domain":
                                domain_iter += 1
                                lr_scheduler(optimizer, iter_num=domain_iter, max_iter=domain_max_iter)
                            else:
                                session_iter += 1
                                lr_scheduler(optimizer, iter_num=session_iter, max_iter=session_max_iter)

                        with amp_autocast(device, enabled=args.amp, halfp=args.halfp):
                            features = netB(netF(mini_inputs))
                            outputs = netC(features)
                            total_loss = torch.zeros(1, device=device, dtype=outputs.dtype)
                            if args.cls_par > 0:
                                ce = nn.CrossEntropyLoss()(outputs, pseudo_targets) * args.cls_par
                                total_loss = total_loss + ce
                            if args.ent:
                                softmax_out = torch.softmax(outputs, dim=1)
                                entropy_loss = entropy(softmax_out).mean()
                                if args.gent:
                                    msoftmax = softmax_out.mean(dim=0)
                                    gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + args.epsilon))
                                    entropy_loss -= gentropy_loss
                                total_loss = total_loss + args.ent_par * entropy_loss

                        scaler.scale(total_loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                        progress_bar.set_postfix(
                            {
                                "domain": f"{domain_pos + 1}/{len(streams)}",
                                "cbatch": f"{continual_batch_idx}/{domain.num_cont_batches}",
                                "epoch": f"{epoch + 1}/{args.max_epoch}",
                                "mini": f"{mini_idx + 1}/{len(session_loader)}",
                                "loss": f"{total_loss.item():.4f}",
                            }
                        )
                        progress_bar.update(1)
                        train_steps_this_domain += 1

            refresh_soft_labels(records_new, netF, netB, netC, device, args)
            existing_records = buffer.all_records()
            refresh_soft_labels(existing_records, netF, netB, netC, device, args)
            dropped = buffer.drop_inconsistent()
            if dropped > 0:
                log_and_print(args, f"[Buffer] Removed {dropped} inconsistent samples.")
            buffer.update_domain(domain_pos, records_new)

            if args.interval_batch and args.interval_batch > 0 and continual_batch_idx % args.interval_batch == 0:
                if args.dset == "VISDA-C":
                    acc, acc_details = cal_acc(
                        domain.test_loader,
                        netF,
                        netB,
                        netC,
                        device,
                        True,
                        args.class_names,
                    )
                    log_and_print(
                        args,
                        f"[{domain.name}] Continual batch {continual_batch_idx}/{domain.num_cont_batches} - mean per-class accuracy {acc:.2f}%",
                    )
                    log_and_print(args, acc_details)
                else:
                    acc, _ = cal_acc(domain.test_loader, netF, netB, netC, device, False)
                    log_and_print(
                        args,
                        f"[{domain.name}] Continual batch {continual_batch_idx}/{domain.num_cont_batches} - accuracy {acc:.2f}%",
                    )

        for eval_idx, eval_stream in enumerate(streams):
            if args.dset == "VISDA-C":
                acc, acc_details = cal_acc(
                    eval_stream.test_loader,
                    netF,
                    netB,
                    netC,
                    device,
                    True,
                    args.class_names,
                )
                acc_matrix[eval_idx, domain_pos] = acc
                log_and_print(
                    args,
                    f"[Eval] After domain {domain.name}: {eval_stream.name} mean per-class accuracy {acc:.2f}%",
                )
                log_and_print(args, acc_details)
            else:
                acc, _ = cal_acc(eval_stream.test_loader, netF, netB, netC, device, False)
                acc_matrix[eval_idx, domain_pos] = acc
                log_and_print(args, f"[Eval] After domain {domain.name}: {eval_stream.name} accuracy {acc:.2f}%")

        if args.issave:
            suffix = f"{domain.name[0].upper()}_{domain_pos + 1}"
            torch.save(netF.state_dict(), args.output_dir_seq / f"{args.net}_target_F_{suffix}.pt")
            torch.save(netB.state_dict(), args.output_dir_seq / f"{args.net}_target_B_{suffix}.pt")
            torch.save(netC.state_dict(), args.output_dir_seq / f"{args.net}_target_C_{suffix}.pt")

        if train_steps_this_domain < domain_max_iter:
            progress_bar.update(domain_max_iter - train_steps_this_domain)

    progress_bar.close()
    if args.dset == "VISDA-C":
        log_and_print(args, "\nMean per-class accuracy matrix (rows=evaluation domain, cols=stage):")
    else:
        log_and_print(args, "\nAccuracy matrix (rows=evaluation domain, cols=stage):")

    for row_idx, eval_stream in enumerate(streams):
        values = " ".join(f"{value:.2f}" if not math.isnan(value) else "nan" for value in acc_matrix[row_idx])
        log_and_print(args, f"{eval_stream.name}: {values}")

    np.save(args.output_dir_seq / f"acc_matrix_{args.sequence_token}.npy", acc_matrix)


def print_args(args) -> str:
    s = "==========================================\n"
    skip_keys = {"out_file", "train_transform", "eval_transform"}
    for arg, content in vars(args).items():
        if arg in skip_keys:
            continue
        s += f"{arg}:{content}\n"
    return s


def parse_args():
    parser = argparse.ArgumentParser(description="Continual SHOT Target Adaptation")
    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument("--s", type=int, default=0, help="source domain index") # multi domain: 0 for office caltech, 3 for office-home
    parser.add_argument(
        "--t",
        type=int,
        nargs="+",
        default=[2, 3, 1], # multi domain: 2,3,1 for office caltech, 2,1,0 for office-home
        help="sequence of target domain indices (space separated)",
    )
    parser.add_argument("--max_epoch", type=int, default=1, help="epochs per continual batch")
    parser.add_argument("--batch_size", type=int, default=16, help="inner mini-batch size")
    parser.add_argument(
        "--inference_batch_size",
        type=int,
        default=16,
        help="mini-batch size used only for pseudo-label and softmax inference",
    )
    parser.add_argument("--worker", type=int, default=2, help="number of dataloader workers")
    parser.add_argument("--dset", type=str, default="office-caltech", choices=["VISDA-C", "office", "office-home", "office-caltech"])
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument("--net", type=str, default="resnet18", help="vgg16, resnet18, resnet50, mobilevitv2_175, mobilevitv2_200")
    parser.add_argument("--seed", type=int, default=2020, help="random seed")
    parser.add_argument("--deterministic", type=str2bool, default=True, help="enable deterministic execution")
    parser.add_argument("--amp", type=str2bool, default=False, help="enable mixed precision")
    parser.add_argument(
    "--halfp",
    type=half_precision_or_none,
    default="bf16",
    help='autocast dtype override: None, "fp16", or "bf16"',
    )
    parser.add_argument("--gent", type=str2bool, default=True)
    parser.add_argument("--ent", type=str2bool, default=True)
    parser.add_argument("--threshold", type=int, default=0)
    parser.add_argument("--cls_par", type=float, default=0.3)
    parser.add_argument("--ent_par", type=float, default=1.0)
    parser.add_argument("--lr_decay1", type=float, default=0.1)
    parser.add_argument("--lr_decay2", type=float, default=1.0)
    parser.add_argument("--use_lr_decay", type=str2bool, default=False)
    parser.add_argument(
        "--lr_scope",
        type=str,
        default="domain",
        choices=["domain", "session"],
        help="domain = one global decay per target domain, session = reset the decay for every U_t",
    )
    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--layer", type=str, default="wn", choices=["linear", "wn"])
    parser.add_argument("--classifier", type=str, default="bn", choices=["ori", "bn"])
    parser.add_argument("--distance", type=str, default="cosine", choices=["euclidean", "cosine"])
    parser.add_argument("--output", type=str, default="san")
    parser.add_argument("--output_src", type=str, default="san")
    parser.add_argument("--da", type=str, default="uda", choices=["uda", "pda"])
    parser.add_argument("--issave", type=str2bool, default=True)
    parser.add_argument(
        "--train_split",
        type=int_or_none,
        default=None,
        help="percentage of samples for continual training (e.g., 70 -> 70%% train / 30%% test)",
    )
    parser.add_argument("--continual_batch_size", type=int, default=32, help="size of each continual batch")
    parser.add_argument(
        "--class_buffer_size",
        type=int,
        default=4,
        help="slots per class per target domain inside the replay buffer",
    )
    parser.add_argument(
        "--replay",
        type=int_or_none,
        default=128,
        help="number of replay samples to mix at each continual batch (None -> use entire buffer)",
    )
    parser.add_argument(
        "--interval_batch",
        type=int,
        default=5,
        help="evaluate the current domain every N continual batches",
    )
    parser.add_argument(
        "--freeze_ratio",
        type=zero_one_float,
        default=0.0,
        help="fraction of currently-adaptable trainable parameters to freeze before continual adaptation; the granularity is the single layer and the selected frozen set is the one closest to the requested budget",
    )
    parser.add_argument(
        "--quantize_frozen",
        type=str2bool,
        default=False,
        help="apply int8 quantization to the frozen units: an input-side frozen netF prefix uses calibrated full static Q/DQ on the wrapped prefix modules, otherwise the frozen units use weight-only quantization",
    )
    parser.add_argument(
        "--freeze_from",
        type=str,
        default="input",
        choices=["input", "output"],
        help="freeze layers starting from the input side or from the last layer before the classifier",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

    if args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpu_id.split(","))

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    set_seed(args.seed, args.deterministic)

    if args.deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            torch.set_float32_matmul_precision("highest")
        except Exception:
            pass
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    if args.dset == "office-home":
        domain_names = ["Art", "Clipart", "Product", "RealWorld"]
        args.class_num = 65
    elif args.dset == "office":
        domain_names = ["amazon", "dslr", "webcam"]
        args.class_num = 31
    elif args.dset == "office-caltech":
        domain_names = ["amazon", "caltech", "dslr", "webcam"]
        args.class_num = 10
    elif args.dset == "VISDA-C":
        domain_names = ["train", "validation"]
        args.class_num = 12
        args.lr = min(args.lr, 1e-3)
        args.s = 0
        args.t = [1]
    else:
        raise ValueError(f"Unsupported dataset {args.dset}")

    args.train_transform, args.eval_transform = build_transforms()
    args.domain_names = domain_names
    args.target_sequence = args.t

    if any(idx == args.s for idx in args.target_sequence):
        raise ValueError("Target sequence must not include the source domain index.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ### ADDED

    if args.amp and args.halfp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("--halfp bf16 requested, but the current CUDA device does not support bfloat16.")
    if not args.amp:
        args.halfp = None

    base_dir = Path(__file__).resolve().parent
    data_folder = base_dir / "../data"
    args.data_root = data_folder.resolve()

    args.source_domain = domain_names[args.s]
    args.name_src = args.source_domain[0].upper()
    source_output_base = (base_dir / args.output_src).resolve()
    args.output_dir_src = source_output_base / args.da / args.dset / args.name_src

    target_output_base = (base_dir / args.output).resolve()
    sequence_token = args.source_domain[0].upper() + "".join(domain_names[idx][0].upper() for idx in args.target_sequence)
    args.sequence_token = sequence_token
    args.output_dir_seq = target_output_base / args.da / args.dset / f"continual_{sequence_token}"
    args.output_dir_seq.mkdir(parents=True, exist_ok=True)

    args.savename = f"{args.net}_par_{args.cls_par}_cb{args.class_buffer_size}_bs{args.continual_batch_size}_mb{args.batch_size}_epoch{args.max_epoch}"
    if args.train_split is not None:
        args.savename += f"_tr{args.train_split}"
    if args.replay is not None:
        args.savename += f"_replay{args.replay}"
    if args.use_lr_decay:
        args.savename += f"_lrscope_{args.lr_scope}"
    else:
        args.savename += "_nodecay"
    if args.deterministic:
        args.savename += "_det"
    if args.amp:
        args.savename += "_amp"
    if args.halfp is not None:
        args.savename += f"_{args.halfp}"
    if args.freeze_ratio > 0:
        args.savename += f"_frz{_format_ratio_token(args.freeze_ratio)}_from{args.freeze_from}"
        if args.quantize_frozen:
            args.savename += "_qint8"

    log_path = args.output_dir_seq / f"log_{args.savename}.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        args.out_file = log_file
        log_file.write(print_args(args) + "\n")
        log_file.flush()
        continual_adaptation(args, device)


if __name__ == "__main__":
    main()