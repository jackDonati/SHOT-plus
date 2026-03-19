from __future__ import annotations

import bisect
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

__all__ = [
    "DomainImageDataset",
    "build_transforms",
    "collect_domain_files",
    "create_domain_loaders",
    "create_target_loaders",
    "domain_names_for_protocol",
    "domain_token",
    "class_names_for_protocol",
]


CONDITION_DOMAINS: Tuple[str, ...] = (
    "N15_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
    "N09_M07_F10",
)

HEALTHY_CODES = {"K001", "K002", "K003", "K004", "K005", "K006"}
HEALTHY_ARTIFICIAL_CODES = {"K001", "K002", "K003"}
HEALTHY_REAL_CODES = {"K004", "K005", "K006"}

ARTIFICIAL_DAMAGED_CODES = {
    "KA01",
    "KA03",
    "KA05",
    "KA06",
    "KA07",
    "KA08",
    "KA09",
    "KI01",
    "KI03",
    "KI05",
    "KI07",
    "KI08",
}

REAL_DAMAGED_CODES = {
    "KA04",
    "KA15",
    "KA16",
    "KA22",
    "KA30",
    "KB23",
    "KB24",
    "KB27",
    "KI04",
    "KI14",
    "KI16",
    "KI17",
    "KI18",
    "KI21",
}

ARTIFICIAL_CODES = ARTIFICIAL_DAMAGED_CODES | HEALTHY_ARTIFICIAL_CODES
REAL_CODES = REAL_DAMAGED_CODES | HEALTHY_REAL_CODES


def _identity_transform(x: torch.Tensor) -> torch.Tensor:
    return x


def build_transforms(*_args, **_kwargs) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]:
    # No random crop / flip for vibration signals.
    return _identity_transform, _identity_transform


def domain_names_for_protocol(domain_protocol: str) -> List[str]:
    if domain_protocol in {"per_condition", "mixed"}:
        return list(CONDITION_DOMAINS)
    if domain_protocol == "artificial2real":
        return ["artificial", "real"]
    raise ValueError(f"Unsupported domain_protocol '{domain_protocol}'.")


def domain_token(domain_name: str) -> str:
    if domain_name == "artificial":
        return "A"
    if domain_name == "real":
        return "R"
    return domain_name.replace("_", "")


def _class_protocol_map(class_protocol: str) -> Tuple[List[str], Dict[str, str]]:
    if class_protocol == "3cl":
        class_names = ["healthy", "outer_fault", "inner_fault"]
        code_to_class: Dict[str, str] = {}

        for code in HEALTHY_CODES:
            code_to_class[code] = "healthy"

        outer_codes = {
            "KA01",
            "KA03",
            "KA04",
            "KA05",
            "KA06",
            "KA07",
            "KA08",
            "KA09",
            "KA15",
            "KA16",
            "KA22",
            "KA30",
            "KB27",  # combined, outer-dominant
        }
        for code in outer_codes:
            code_to_class[code] = "outer_fault"

        inner_codes = {
            "KI01",
            "KI03",
            "KI04",
            "KI05",
            "KI07",
            "KI08",
            "KI14",
            "KI16",
            "KI17",
            "KI18",
            "KI21",
            "KB23",  # combined, inner-dominant
            "KB24",  # combined, inner-dominant
        }
        for code in inner_codes:
            code_to_class[code] = "inner_fault"
        return class_names, code_to_class

    if class_protocol == "5cl":
        class_names = [
            "healthy",
            "inner_extent1",
            "inner_extent2",
            "outer_extent1",
            "outer_extent2",
        ]
        code_to_class = {code: "healthy" for code in HEALTHY_CODES}

        for code in {"KI01", "KI03", "KI04", "KI05", "KI14", "KI17", "KI21"}:
            code_to_class[code] = "inner_extent1"
        for code in {"KI07", "KI08", "KI18", "KB23"}:
            code_to_class[code] = "inner_extent2"

        for code in {"KA01", "KA04", "KA05", "KA07", "KA15", "KA22", "KA30", "KB27"}:
            code_to_class[code] = "outer_extent1"
        for code in {"KA03", "KA06", "KA08", "KA09", "KA16"}:
            code_to_class[code] = "outer_extent2"

        # extent level 3 excluded in 5-class protocol
        code_to_class.pop("KI16", None)
        code_to_class.pop("KB24", None)
        return class_names, code_to_class

    raise ValueError(f"Unsupported class_protocol '{class_protocol}'.")


def class_names_for_protocol(class_protocol: str) -> List[str]:
    class_names, _ = _class_protocol_map(class_protocol)
    return class_names


def _dataset_root(data_root: Path, dataset_name: str) -> Path:
    root = data_root / "paderborn_bearing" / dataset_name
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    return root


def _allowed_codes_for_domain(
    domain: str,
    *,
    domain_protocol: str,
    source_domain: str | None,
) -> set[str]:
    if domain_protocol == "per_condition":
        return ARTIFICIAL_CODES | REAL_CODES

    if domain_protocol == "artificial2real":
        if domain == "artificial":
            return ARTIFICIAL_CODES
        if domain == "real":
            return REAL_CODES
        raise ValueError(f"Invalid domain '{domain}' for protocol artificial2real.")

    if domain_protocol == "mixed":
        if domain not in CONDITION_DOMAINS:
            raise ValueError(f"Invalid condition domain '{domain}' for mixed protocol.")
        if source_domain is None:
            raise ValueError("source_domain must be provided for mixed protocol.")
        return ARTIFICIAL_CODES if domain == source_domain else REAL_CODES

    raise ValueError(f"Unsupported domain_protocol '{domain_protocol}'.")


def collect_domain_files(
    *,
    data_root: Path,
    dataset_name: str,
    domains: Sequence[str],
    domain_protocol: str = "per_condition",
    class_protocol: str = "3cl",
    source_domain: str | None = None,
) -> Tuple[Dict[str, int], Dict[str, List[Path]]]:
    root = _dataset_root(data_root, dataset_name)
    class_names, code_to_class = _class_protocol_map(class_protocol)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    valid_codes = set(code_to_class.keys())

    files_by_domain: Dict[str, List[Path]] = {}
    for domain in domains:
        if domain_protocol == "artificial2real":
            condition_roots = [root / name for name in CONDITION_DOMAINS]
        else:
            condition_roots = [root / domain]

        for condition_root in condition_roots:
            if not condition_root.exists():
                raise FileNotFoundError(f"Domain folder not found: {condition_root}")

        allowed_codes = _allowed_codes_for_domain(
            domain,
            domain_protocol=domain_protocol,
            source_domain=source_domain,
        )
        allowed_codes = allowed_codes & valid_codes

        files: List[Path] = []
        for condition_root in condition_roots:
            for path in sorted(condition_root.glob("*.npy")):
                code = path.stem.upper()
                if code in allowed_codes:
                    files.append(path)
        files_by_domain[domain] = files

    return class_to_idx, files_by_domain


class DomainImageDataset(Dataset):
    def __init__(
        self,
        files: Sequence[Path],
        class_to_idx: Dict[str, int],
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        return_index: bool = False,
        class_protocol: str = "3cl",
    ) -> None:
        files = [Path(path) for path in files]
        if not files:
            raise RuntimeError("No .npy files found for the requested domain.")

        _, code_to_class = _class_protocol_map(class_protocol)
        code_to_idx = {code: class_to_idx[class_name] for code, class_name in code_to_class.items() if class_name in class_to_idx}

        self.transform = transform
        self.return_index = return_index
        self.class_protocol = class_protocol
        self._arrays: Dict[Path, np.ndarray] = {}
        self._spans: List[Tuple[int, int, Path, int]] = []  # (start, end, file, class_idx)
        self._span_ends: List[int] = []
        target_chunks: List[np.ndarray] = []
        total_windows = 0

        for file_path in files:
            code = file_path.stem.upper()
            if code not in code_to_idx:
                continue
            arr = np.load(file_path, mmap_mode="c")
            if arr.ndim < 2:
                continue
            num_windows = int(arr.shape[0])
            if num_windows <= 0:
                continue
            self._arrays[file_path] = arr
            class_idx = int(code_to_idx[code])
            start = total_windows
            end = start + num_windows
            self._spans.append((start, end, file_path, class_idx))
            self._span_ends.append(end)
            target_chunks.append(np.full((num_windows,), class_idx, dtype=np.int64))
            total_windows = end

        if not self._spans:
            raise RuntimeError("No usable windows found for the selected files/protocol.")

        self.total_windows = total_windows
        self.files: List[Path] = [span[2] for span in self._spans]
        self.targets: np.ndarray = np.concatenate(target_chunks, axis=0)

    def __len__(self) -> int:
        return self.total_windows

    def _resolve_sample(self, index: int) -> Tuple[Path, int, int]:
        if index < 0:
            index += self.total_windows
        if index < 0 or index >= self.total_windows:
            raise IndexError(f"Index {index} out of range for dataset of length {self.total_windows}.")
        span_idx = bisect.bisect_right(self._span_ends, index)
        start, _end, file_path, class_idx = self._spans[span_idx]
        window_idx = index - start
        return file_path, window_idx, class_idx

    def _load_window(self, file_path: Path, window_idx: int) -> torch.Tensor:
        if file_path not in self._arrays:
            self._arrays[file_path] = np.load(file_path, mmap_mode="c")
        window = np.asarray(self._arrays[file_path][window_idx])

        tensor = torch.from_numpy(window)
        if tensor.ndim == 1:
            tensor = tensor.view(1, 1, -1)
        elif tensor.ndim == 2:
            # [1, N] -> [1, 1, N]
            tensor = tensor.unsqueeze(1)
        elif tensor.ndim != 3:
            raise ValueError(f"Unsupported window shape {tuple(tensor.shape)} in file {file_path}")
        return tensor.contiguous()

    def __getitem__(self, index: int):
        file_path, window_idx, target = self._resolve_sample(index)
        signal = self._load_window(file_path, window_idx)
        if self.transform is not None:
            signal = self.transform(signal)
        if self.return_index:
            return signal, target, index
        return signal, target


def _split_indices(length: int, train_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    if length == 0:
        return [], []
    if length == 1:
        return [0], [0]
    ratio = min(max(train_ratio, 0.0), 1.0)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(length, generator=generator).tolist()
    train_size = int(length * ratio)
    train_size = min(max(train_size, 1), length - 1)
    return indices[:train_size], indices[train_size:]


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

    tr_idx, te_idx = _split_indices(len(source_files), train_ratio, seed)
    source_tr_files = [source_files[i] for i in tr_idx]
    source_te_files = [source_files[i] for i in te_idx]

    source_tr = DomainImageDataset(source_tr_files, class_to_idx, transform=train_transform)
    source_te = DomainImageDataset(source_te_files, class_to_idx, transform=eval_transform)
    target_te = DomainImageDataset(target_files, class_to_idx, transform=eval_transform)

    common = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=False)
    return {
        "source_tr": DataLoader(source_tr, batch_size=batch_size, shuffle=True, drop_last=False, **common),
        "source_te": DataLoader(source_te, batch_size=batch_size, shuffle=False, drop_last=False, **common),
        "test": DataLoader(target_te, batch_size=batch_size, shuffle=False, drop_last=False, **common),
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
    target_tr = DomainImageDataset(target_files, class_to_idx, transform=train_transform, return_index=True)
    target_te = DomainImageDataset(target_files, class_to_idx, transform=eval_transform, return_index=True)

    common = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=False, drop_last=False)
    return {
        "target": DataLoader(target_tr, batch_size=batch_size, shuffle=True, **common),
        "target_te": DataLoader(target_te, batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(target_te, batch_size=batch_size, shuffle=False, **common),
    }
