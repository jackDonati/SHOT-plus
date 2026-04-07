from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

__all__ = [
    "ResBase",
    "VGGBase",
    "CNN1Base",
    "CNN2Base",
    "CNN3Base",
    "CNN4Base",
    "MobileViTv2Base",
    "AVAILABLE_BACKBONES",
    "SCRATCH_BACKBONES",
    "is_scratch_backbone",
    "feat_bottleneck",
    "feat_classifier",
    "BackboneFactory",
]

AVAILABLE_BACKBONES = ("vgg6", "cnn1", "cnn2", "cnn3", "cnn4")

SCRATCH_BACKBONES = frozenset(AVAILABLE_BACKBONES)


def is_scratch_backbone(backbone_name: str) -> bool:
    return backbone_name in SCRATCH_BACKBONES


def _init_layer(layer: nn.Module) -> None:
    if isinstance(layer, nn.Conv2d):
        nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.BatchNorm1d):
        nn.init.ones_(layer.weight)
        nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.BatchNorm2d):
        nn.init.ones_(layer.weight)
        nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.Linear):
        nn.init.xavier_normal_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


def _as_nchw_signal(x: torch.Tensor) -> torch.Tensor:
    """Canonicalize signal windows to [B, C, 1, T] for Conv2d.

    Accepted layouts:
      - [B, 1, T, C] (channel-last windows from npy, C in {1, 2})
      - [B, C, 1, T] (already channel-first)
      - [B, 1, 1, T] (legacy processed windows)
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor [B, *, *, *], got shape {tuple(x.shape)}")

    if x.shape[1] in {1, 2} and x.shape[2] == 1:
        return x

    if x.shape[1] == 1 and x.shape[-1] in {1, 2}:
        return x.permute(0, 3, 1, 2).contiguous()

    if x.shape[1] in {1, 2}:
        return x

    raise ValueError(
        f"Unsupported signal layout {tuple(x.shape)}. Expected [B,1,T,C] or [B,C,1,T]."
    )


class _SignalStem(nn.Module):
    """First block that supports either 1-channel or 2-channel inputs."""

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.conv_1ch = nn.Conv2d(
            1, out_channels, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1), bias=False
        )
        self.conv_2ch = nn.Conv2d(
            2, out_channels, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1), bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_channels = int(x.shape[1])
        if in_channels == 1:
            x = self.conv_1ch(x)
        elif in_channels == 2:
            x = self.conv_2ch(x)
        else:
            raise ValueError(
                f"Unsupported input channels={in_channels}. Expected 1 (time) or 2 (fft mag/phase)."
            )
        x = self.bn(x)
        x = self.relu(x)
        return x


def _conv_block(in_channels: int, out_channels: int, stride: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, 3),
            stride=stride,
            padding=(0, 1),
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _temporal_padding(kernel_size: int, dilation: int = 1) -> tuple[int, int]:
    return (0, dilation * (kernel_size // 2))


class _SEBlock(nn.Module):
    """Light squeeze-and-excitation for temporal feature maps [B, C, 1, T]."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Linear(channels, hidden)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, channels)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        y = self.gate(y).view(b, c, 1, 1)
        return x * y


class _InvertedResidualTemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        expand_ratio: int = 3,
        kernel_size: int = 5,
        stride: int = 1,
        dilation: int = 1,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        hidden_channels = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels

        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=(1, kernel_size),
                stride=(1, stride),
                padding=_temporal_padding(kernel_size, dilation),
                dilation=(1, dilation),
                groups=hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )

        self.se = _SEBlock(hidden_channels) if use_se else nn.Identity()

        self.project = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        self.out_act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.expand(x)
        y = self.depthwise(y)
        y = self.se(y)
        y = self.project(y)
        if self.use_residual:
            y = y + x
        return self.out_act(y)


class _ResidualTemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        padding = _temporal_padding(kernel_size, dilation)

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            stride=(1, stride),
            padding=padding,
            dilation=(1, dilation),
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(1, kernel_size),
            stride=(1, 1),
            padding=padding,
            dilation=(1, dilation),
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.se = _SEBlock(out_channels) if use_se else nn.Identity()

        self.proj = None
        if stride != 1 or in_channels != out_channels:
            self.proj = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(1, stride),
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.proj is None else self.proj(x)

        y = self.conv1(x)
        y = self.bn1(y)
        y = self.act(y)

        y = self.conv2(y)
        y = self.bn2(y)
        y = self.se(y)

        y = y + identity
        return self.act(y)


class _DepthwiseResidualTemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 5,
        stride: int = 1,
        dilation: int = 1,
        use_se: bool = False,
    ) -> None:
        super().__init__()

        self.dw = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(1, kernel_size),
            stride=(1, stride),
            padding=_temporal_padding(kernel_size, dilation),
            dilation=(1, dilation),
            groups=in_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_channels)

        self.pw = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.se = _SEBlock(out_channels) if use_se else nn.Identity()

        self.proj = None
        if stride != 1 or in_channels != out_channels:
            self.proj = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(1, stride),
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.proj is None else self.proj(x)

        y = self.dw(x)
        y = self.bn1(y)
        y = self.act(y)

        y = self.pw(y)
        y = self.bn2(y)
        y = self.se(y)

        y = y + identity
        return self.act(y)


class VGG6Backbone(nn.Module):
    """Small custom CNN backbone for vibration windows.

    Works with:
      - processed windows: [B, 1, T, 1]
      - fft windows:       [B, 1, T_fft, 2]
      - legacy processed:  [B, 1, 1, T]
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _SignalStem(32),
            _conv_block(32, 32, stride=(1, 2)),
            _conv_block(32, 64, stride=(1, 1)),
            _conv_block(64, 64, stride=(1, 2)),
            _conv_block(64, 128, stride=(1, 1)),
            _conv_block(128, 128, stride=(1, 2)),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.in_features = 128
        self.apply(_init_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_nchw_signal(x)
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class CNN1Backbone(nn.Module):
    """Compact custom CNN backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _SignalStem(24),
            _conv_block(24, 24, stride=(1, 2)),
            _conv_block(24, 48, stride=(1, 1)),
            _conv_block(48, 48, stride=(1, 2)),
            _conv_block(48, 64, stride=(1, 1)),
            _conv_block(64, 64, stride=(1, 2)),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.in_features = 64
        self.apply(_init_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_nchw_signal(x)
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class CNN2Backbone(nn.Module):
    """Medium custom CNN backbone."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _SignalStem(32),
            _conv_block(32, 32, stride=(1, 2)),
            _conv_block(32, 64, stride=(1, 1)),
            _conv_block(64, 64, stride=(1, 2)),
            _conv_block(64, 112, stride=(1, 1)),
            _conv_block(112, 112, stride=(1, 2)),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.in_features = 112
        self.apply(_init_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_nchw_signal(x)
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class CNN3Backbone(nn.Module):
    """Compact backbone with inverted residual temporal blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _SignalStem(24),
            _InvertedResidualTemporalBlock(
                24, 24, expand_ratio=2, kernel_size=5, stride=1, dilation=1, use_se=False
            ),
            _InvertedResidualTemporalBlock(
                24, 32, expand_ratio=3, kernel_size=5, stride=2, dilation=1, use_se=False
            ),
            _InvertedResidualTemporalBlock(
                32, 48, expand_ratio=3, kernel_size=5, stride=1, dilation=2, use_se=True
            ),
            _InvertedResidualTemporalBlock(
                48, 64, expand_ratio=3, kernel_size=3, stride=2, dilation=1, use_se=False
            ),
            _InvertedResidualTemporalBlock(
                64, 80, expand_ratio=3, kernel_size=3, stride=2, dilation=2, use_se=True
            ),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.in_features = 80
        self.apply(_init_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_nchw_signal(x)
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class CNN4Backbone(nn.Module):
    """Medium backbone with residual temporal blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _SignalStem(32),
            _ResidualTemporalBlock(
                32, 48, kernel_size=5, stride=2, dilation=1, use_se=False
            ),
            _ResidualTemporalBlock(
                48, 72, kernel_size=5, stride=2, dilation=1, use_se=True
            ),
            _ResidualTemporalBlock(
                72, 96, kernel_size=3, stride=2, dilation=1, use_se=False
            ),
            _ResidualTemporalBlock(
                96, 128, kernel_size=3, stride=2, dilation=1, use_se=True
            ),
            _DepthwiseResidualTemporalBlock(
                128, 128, kernel_size=5, stride=1, dilation=2, use_se=True
            ),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.in_features = 128
        self.apply(_init_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _as_nchw_signal(x)
        x = self.features(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


class VGGBase(nn.Module):
    def __init__(self, vgg_name: str = "vgg6") -> None:
        super().__init__()
        if vgg_name != "vgg6":
            raise ValueError(f"Unsupported custom VGG variant '{vgg_name}'.")
        self.backbone = VGG6Backbone()
        self.in_features = self.backbone.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CNN1Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = CNN1Backbone()
        self.in_features = self.backbone.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CNN2Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = CNN2Backbone()
        self.in_features = self.backbone.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CNN3Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = CNN3Backbone()
        self.in_features = self.backbone.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CNN4Base(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = CNN4Backbone()
        self.in_features = self.backbone.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ResBase(nn.Module):
    """Compatibility wrapper keeping the old API surface."""

    def __init__(self, _res_name: str = "vgg6") -> None:
        super().__init__()
        self.backbone = VGG6Backbone()
        self.in_features = self.backbone.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class MobileViTv2Base(nn.Module):
    """Compatibility wrapper keeping the old API surface."""

    def __init__(self, _model_name: str = "vgg6") -> None:
        super().__init__()
        self.backbone = VGG6Backbone()
        self.in_features = self.backbone.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class feat_bottleneck(nn.Module):
    def __init__(self, feature_dim: int, bottleneck_dim: int = 256, type: str = "bn") -> None:
        super().__init__()
        self.type = type
        self.bottleneck = nn.Linear(feature_dim, bottleneck_dim)
        self.bn = nn.BatchNorm1d(bottleneck_dim, affine=True)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=0.5)
        self.apply(_init_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bottleneck(x)
        if self.type in {"bn", "bn_relu", "bn_relu_drop"}:
            x = self.bn(x)
        if self.type in {"bn_relu", "bn_relu_drop"}:
            x = self.relu(x)
        if self.type == "bn_relu_drop":
            x = self.dropout(x)
        return x


class feat_classifier(nn.Module):
    def __init__(self, class_num: int, bottleneck_dim: int = 256, type: str = "linear") -> None:
        super().__init__()
        self.type = type
        if type == "wn":
            self.fc = weight_norm(nn.Linear(bottleneck_dim, class_num), name="weight")
        elif type == "linear":
            self.fc = nn.Linear(bottleneck_dim, class_num)
            _init_layer(self.fc)
        else:
            self.fc = nn.Linear(bottleneck_dim, class_num, bias=False)
            nn.init.xavier_normal_(self.fc.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.type in {"wn", "linear"}:
            return self.fc(x)
        weight = nn.functional.normalize(self.fc.weight, dim=1)
        x = nn.functional.normalize(x, dim=1)
        return nn.functional.linear(x, weight)


@dataclass
class BackboneFactory:
    backbone_name: str

    def build(self) -> nn.Module:
        builders: Dict[str, nn.Module] = {
            "vgg6": VGGBase("vgg6"),
            "cnn1": CNN1Base(),
            "cnn2": CNN2Base(),
            "cnn3": CNN3Base(),
            "cnn4": CNN4Base(),
        }
        if self.backbone_name not in builders:
            raise ValueError(
                f"Unsupported backbone '{self.backbone_name}'. Available: {sorted(builders.keys())}"
            )
        return builders[self.backbone_name]
