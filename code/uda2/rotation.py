from __future__ import annotations

import torch

__all__ = [
    "tensor_rot_90",
    "tensor_rot_180",
    "tensor_rot_270",
    "rotate_single_with_label",
    "rotate_batch_with_labels",
]


def tensor_rot_90(x: torch.Tensor) -> torch.Tensor:
    return x.flip(2).transpose(1, 2)


def tensor_rot_180(x: torch.Tensor) -> torch.Tensor:
    return x.flip(2).flip(1)


def tensor_rot_270(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).flip(2)


def rotate_single_with_label(img: torch.Tensor, label: int) -> torch.Tensor:
    if label == 1:
        return tensor_rot_90(img)
    if label == 2:
        return tensor_rot_180(img)
    if label == 3:
        return tensor_rot_270(img)
    return img


def rotate_batch_with_labels(batch: torch.Tensor, labels) -> torch.Tensor:
    rotated = []
    for img, label in zip(batch, labels):
        rotated.append(rotate_single_with_label(img, int(label)).unsqueeze(0))
    return torch.cat(rotated, dim=0)
