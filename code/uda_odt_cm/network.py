from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

__all__ = [
    "ResBase",
    "VGGBase",
    "MobileViTv2Base",
    "feat_bottleneck",
    "feat_classifier",
    "BackboneFactory",
]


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


class VGG6Backbone(nn.Module):
    """Small custom CNN backbone for 1-channel signal inputs.

    Works with:
      - processed windows: [B, 1, 1, N]
      - fft windows:       [B, 1, M, 2]
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.in_features = 128
        self.apply(_init_layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        }
        if self.backbone_name not in builders:
            raise ValueError(
                f"Unsupported backbone '{self.backbone_name}'. Available: {sorted(builders.keys())}"
            )
        return builders[self.backbone_name]
