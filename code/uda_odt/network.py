from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm
from torchvision import models

try:
    import timm
except ImportError:
    timm = None

__all__ = [
    "ResBase",
    "VGGBase",
    "MobileViTv2Base",
    "feat_bottleneck",
    "feat_classifier",
    "BackboneFactory",
]


def _init_layer(layer: nn.Module) -> None:
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_uniform_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.BatchNorm1d):
        nn.init.normal_(layer.weight, 1.0, 0.02)
        nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.Linear):
        nn.init.xavier_normal_(layer.weight)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


_RESNET_BUILDERS: Dict[str, Tuple[Callable, object]] = {
    "resnet18": (models.resnet18, getattr(models, "ResNet18_Weights").DEFAULT),
    "resnet34": (models.resnet34, getattr(models, "ResNet34_Weights").DEFAULT),
    "resnet50": (models.resnet50, getattr(models, "ResNet50_Weights").DEFAULT),
    "resnet101": (models.resnet101, getattr(models, "ResNet101_Weights").DEFAULT),
    "resnet152": (models.resnet152, getattr(models, "ResNet152_Weights").DEFAULT),
}

_VGG_BUILDERS: Dict[str, Tuple[Callable, object]] = {
    "vgg11": (models.vgg11, getattr(models, "VGG11_Weights").IMAGENET1K_V1),
    "vgg13": (models.vgg13, getattr(models, "VGG13_Weights").IMAGENET1K_V1),
    "vgg16": (models.vgg16, getattr(models, "VGG16_Weights").IMAGENET1K_V1),
    "vgg19": (models.vgg19, getattr(models, "VGG19_Weights").IMAGENET1K_V1),
    "vgg11bn": (models.vgg11_bn, getattr(models, "VGG11_BN_Weights").IMAGENET1K_V1),
    "vgg13bn": (models.vgg13_bn, getattr(models, "VGG13_BN_Weights").IMAGENET1K_V1),
    "vgg16bn": (models.vgg16_bn, getattr(models, "VGG16_BN_Weights").IMAGENET1K_V1),
    "vgg19bn": (models.vgg19_bn, getattr(models, "VGG19_BN_Weights").IMAGENET1K_V1),
}

_MOBILEVITV2_BUILDERS: Dict[str, Tuple[str, int]] = {
    "mobilevitv2_175": ("mobilevitv2_175.cvnets_in1k", 896),
    "mobilevitv2_200": ("mobilevitv2_200.cvnets_in1k", 1024),
}


class ResBase(nn.Module):
    """ResNet backbone truncated before the classification head."""

    def __init__(self, res_name: str = "resnet50") -> None:
        super().__init__()
        if res_name not in _RESNET_BUILDERS:
            raise ValueError(f"Unsupported ResNet variant '{res_name}'.")
        builder, weights = _RESNET_BUILDERS[res_name]
        model = builder(weights=weights)
        self.conv1 = model.conv1
        self.bn1 = model.bn1
        self.relu = model.relu
        self.maxpool = model.maxpool
        self.layer1 = model.layer1
        self.layer2 = model.layer2
        self.layer3 = model.layer3
        self.layer4 = model.layer4
        self.avgpool = model.avgpool
        self.in_features = model.fc.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class VGGBase(nn.Module):
    """VGG backbone truncated before the classification head."""

    def __init__(self, vgg_name: str = "vgg16") -> None:
        super().__init__()
        if vgg_name not in _VGG_BUILDERS:
            raise ValueError(f"Unsupported VGG variant '{vgg_name}'.")
        builder, weights = _VGG_BUILDERS[vgg_name]
        model = builder(weights=weights)
        self.features = model.features
        self.classifier = nn.Sequential(*list(model.classifier.children())[:-1])
        self.in_features = model.classifier[-1].in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    


class MobileViTv2Base(nn.Module):
    """MobileViT-v2 backbone from timm returning feature embeddings."""

    def __init__(self, model_name: str = "mobilevitv2_175") -> None:
        super().__init__()
        if model_name not in _MOBILEVITV2_BUILDERS:
            raise ValueError(f"Unsupported MobileViT-v2 variant '{model_name}'.")
        if timm is None:
            raise ImportError(
                "MobileViT-v2 requires `timm`. Install it with `pip install timm`."
            )

        timm_name, feat_dim = _MOBILEVITV2_BUILDERS[model_name]
        self.backbone = timm.create_model(
            timm_name,
            pretrained=True,
            num_classes=0,
        )
        self.in_features = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        if x.ndim > 2:
            x = torch.flatten(x, 1)
        return x


class feat_bottleneck(nn.Module):
    """Linear bottleneck with optional batch norm / activation."""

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
    """Final classification head supporting plain, weight-normalised and cosine projections."""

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
    """Convenience wrapper to mirror the legacy API surface."""

    backbone_name: str

    def build(self) -> nn.Module:
        if self.backbone_name.startswith("res"):
            return ResBase(self.backbone_name)
        if self.backbone_name.startswith("vgg"):
            return VGGBase(self.backbone_name)
        if self.backbone_name.startswith("mobilevit"):
            return MobileViTv2Base(self.backbone_name)
        raise ValueError(f"Unsupported backbone '{self.backbone_name}'.")
