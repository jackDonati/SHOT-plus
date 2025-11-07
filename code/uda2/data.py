from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

__all__ = [
    "DomainImageDataset",
    "build_transforms",
    "collect_domain_files",
    "resolve_domain_path",
    "create_domain_loaders",
    "create_target_loaders",
]


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")


def build_transforms(resize_size: int = 256, crop_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_transform = transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((resize_size, resize_size)),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def resolve_domain_path(data_root: Path, dataset_name: str, domain: str) -> Path:
    """Return the directory containing images for the selected domain."""
    base = data_root / dataset_name
    if not base.exists():
        raise FileNotFoundError(f"Dataset root '{base}' not found.")
    candidates = [
        base / domain,
        base / f"{dataset_name}31" / domain,
    ]
    for candidate in candidates:
        if (candidate / "images").exists():
            return candidate / "images"
        if candidate.exists():
            return candidate
    for subdir in base.rglob("*"):
        if subdir.is_dir() and subdir.name.lower() == domain.lower():
            if (subdir / "images").exists():
                return subdir / "images"
            return subdir
    raise FileNotFoundError(f"Unable to locate dataset directory for domain '{domain}' under {base}")
    

def _iter_image_files(root: Path) -> List[Path]:
    files: List[Path] = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            files.append(path)
    files.sort()
    return files


def collect_domain_files(
    *,
    data_root: Path,
    dataset_name: str,
    domains: Sequence[str],
) -> Tuple[Dict[str, int], Dict[str, List[Path]]]:
    """Collect image files for the given domains and build a shared class mapping."""
    files_by_domain: Dict[str, List[Path]] = {}
    class_names = set()

    for domain in domains:
        root = resolve_domain_path(data_root, dataset_name, domain)
        files = _iter_image_files(root)
        files_by_domain[domain] = files
        class_names.update(path.parent.name for path in files)

    if not class_names:
        raise RuntimeError("No class folders found across the requested domains.")

    class_to_idx = {name: idx for idx, name in enumerate(sorted(class_names))}
    return class_to_idx, files_by_domain


def _split_indices(length: int, train_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    if length == 0:
        return [], []
    if length == 1:
        return [0], [0]
    train_ratio = min(max(train_ratio, 0.0), 1.0)
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(length, generator=generator).tolist()
    train_size = int(length * train_ratio)
    train_size = min(max(train_size, 1), length - 1)
    train_indices = indices[:train_size]
    valid_indices = indices[train_size:]
    if not valid_indices:
        valid_indices = indices[:1]
    return train_indices, valid_indices


class DomainImageDataset(Dataset):
    """Simple dataset that mirrors the structure used in the original notebooks."""

    def __init__(
        self,
        files: Sequence[Path],
        class_to_idx: Dict[str, int],
        transform: transforms.Compose | None = None,
        *,
        return_index: bool = False,
    ) -> None:
        if not files:
            raise RuntimeError("No image files found for the requested domain.")
        self.files = [Path(f) for f in files]
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.return_index = return_index
        self.targets = [self.class_to_idx[path.parent.name] for path in self.files]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        try:
            # chiude il file handle al termine
            with Image.open(path) as img:
                image = img.convert("RGB")
        except Exception as e:
            # aiuta a capire *quale* file ha causato la caduta del worker
            print(f"[Dataset] Error reading: {path} -> {e}")
            raise
        if self.transform:
            image = self.transform(image)
        target = self.targets[index]
        if self.return_index:
            return image, target, index
        return image, target


def create_domain_loaders(
    *,
    data_root: Path,
    dataset_name: str,
    source_domain: str,
    target_domain: str,
    batch_size: int,
    num_workers: int,
    train_ratio: float,
    seed: int,
    pin_memory: bool,
) -> Dict[str, DataLoader]:
    train_transform, eval_transform = build_transforms()
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=data_root,
        dataset_name=dataset_name,
        domains=[source_domain, target_domain],
    )

    source_files = files_by_domain[source_domain]
    target_files = files_by_domain[target_domain]

    train_indices, valid_indices = _split_indices(len(source_files), train_ratio, seed)
    source_train_files = [source_files[i] for i in train_indices]
    source_eval_files = [source_files[i] for i in valid_indices]

    source_train = DomainImageDataset(source_train_files, class_to_idx, transform=train_transform)
    source_eval = DomainImageDataset(source_eval_files, class_to_idx, transform=eval_transform)
    target_eval = DomainImageDataset(target_files, class_to_idx, transform=eval_transform)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }

    return {
        "source_tr": DataLoader(source_train, shuffle=True, drop_last=False, **loader_kwargs),
        "source_te": DataLoader(source_eval, shuffle=False, drop_last=False, **loader_kwargs),
        "test": DataLoader(target_eval, shuffle=False, drop_last=False, **loader_kwargs),
    }


def create_target_loaders(
    *,
    data_root: Path,
    dataset_name: str,
    source_domain: str,
    target_domain: str,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> Dict[str, DataLoader]:
    train_transform, eval_transform = build_transforms()
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=data_root,
        dataset_name=dataset_name,
        domains=[source_domain, target_domain],
    )

    target_files = files_by_domain[target_domain]

    target_train = DomainImageDataset(
        target_files,
        class_to_idx,
        transform=train_transform,
        return_index=True,
    )
    target_eval = DomainImageDataset(
        target_files,
        class_to_idx,
        transform=eval_transform,
        return_index=True,
    )
    target_test = DomainImageDataset(
        target_files,
        class_to_idx,
        transform=eval_transform,
        return_index=True,
    )

    # kwargs comuni per tutti i DataLoader del target
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": False,  # più stabile su Windows
        "timeout": 60,                # fail veloce se un worker si blocca
        "drop_last": False,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 1  # riduce pressione su disco/handle

    return {
        "target": DataLoader(
            target_train,
            shuffle=True,
            **loader_kwargs,
        ),
        "target_te": DataLoader(
            target_eval,
            shuffle=False,
            **loader_kwargs,
        ),
        "test": DataLoader(
            target_test,
            shuffle=False,
            **loader_kwargs,
        ),
    }
