
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = [
    "CONDITION_DOMAINS",
    "DomainImageDataset",
    "BearingFileRecord",
    "BearingWindowFile",
    "build_transforms",
    "collect_domain_files",
    "collect_bearing_records",
    "domain_names_for_protocol",
    "domain_token",
    "class_names_for_protocol",
    "ordered_codes_by_class",
    "deterministic_source_target_code_split",
    "code_split_tag",
    "sample_split_indices",
    "make_contiguous_spans",
    "split_contiguous_spans",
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
    # No crop / flip on vibration signals.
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


def code_split_tag(domain_protocol: str, share_codes_across_domains: bool) -> str:
    if domain_protocol != "per_condition":
        return "sharedcodes"
    return "sharedcodes" if share_codes_across_domains else "splitcodes"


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
            "KB27",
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
            "KB23",
            "KB24",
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


def ordered_codes_by_class(class_protocol: str) -> Dict[str, List[str]]:
    class_names, code_to_class = _class_protocol_map(class_protocol)
    grouped: Dict[str, List[str]] = {class_name: [] for class_name in class_names}
    for code, class_name in code_to_class.items():
        grouped[class_name].append(code)
    for class_name in grouped:
        grouped[class_name] = sorted(grouped[class_name])
    return grouped


def deterministic_source_target_code_split(
    class_protocol: str,
) -> Tuple[set[str], set[str], Dict[str, Tuple[List[str], List[str]]]]:
    grouped = ordered_codes_by_class(class_protocol)
    source_codes: set[str] = set()
    target_codes: set[str] = set()
    details: Dict[str, Tuple[List[str], List[str]]] = {}
    for class_name, codes in grouped.items():
        cut = (len(codes) + 1) // 2
        source_slice = codes[:cut]
        target_slice = codes[cut:]
        source_codes.update(source_slice)
        target_codes.update(target_slice)
        details[class_name] = (source_slice, target_slice)
    return source_codes, target_codes, details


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


def _apply_optional_code_split(
    allowed_codes: set[str],
    *,
    domain_protocol: str,
    class_protocol: str,
    share_codes_across_domains: bool,
    split_role: str,
) -> set[str]:
    split_role = split_role.lower()
    if split_role not in {"all", "source", "target"}:
        raise ValueError("split_role must be one of: all, source, target.")

    if domain_protocol != "per_condition" or share_codes_across_domains or split_role == "all":
        return allowed_codes

    source_codes, target_codes, _ = deterministic_source_target_code_split(class_protocol)
    if split_role == "source":
        return allowed_codes & source_codes
    return allowed_codes & target_codes


def collect_domain_files(
    *,
    data_root: Path,
    dataset_name: str,
    domains: Sequence[str],
    domain_protocol: str = "per_condition",
    class_protocol: str = "3cl",
    source_domain: str | None = None,
    share_codes_across_domains: bool = True,
    split_role: str = "all",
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
        allowed_codes &= valid_codes
        allowed_codes = _apply_optional_code_split(
            allowed_codes,
            domain_protocol=domain_protocol,
            class_protocol=class_protocol,
            share_codes_across_domains=share_codes_across_domains,
            split_role=split_role,
        )

        files: List[Path] = []
        for condition_root in condition_roots:
            for path in sorted(condition_root.glob("*.npy")):
                code = path.stem.upper()
                if code in allowed_codes:
                    files.append(path)
        files_by_domain[domain] = files

    return class_to_idx, files_by_domain


def _window_to_tensor(window: np.ndarray, *, file_path: Path | None = None) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(window))
    if tensor.ndim == 1:
        tensor = tensor.view(1, 1, -1)
    elif tensor.ndim == 2:
        if tensor.shape[0] in {1, 2}:
            tensor = tensor.unsqueeze(1)
        elif tensor.shape[1] in {1, 2}:
            tensor = tensor.transpose(0, 1).unsqueeze(1)
        else:
            raise ValueError(f"Unsupported 2D window shape {tuple(tensor.shape)} in file {file_path}")
    elif tensor.ndim == 3:
        if tensor.shape[0] in {1, 2} and tensor.shape[1] == 1:
            pass
        elif tensor.shape[0] == 1 and tensor.shape[2] in {1, 2}:
            tensor = tensor.permute(2, 0, 1)
        else:
            raise ValueError(f"Unsupported 3D window shape {tuple(tensor.shape)} in file {file_path}")
    else:
        raise ValueError(f"Unsupported window shape {tuple(tensor.shape)} in file {file_path}")
    return tensor.contiguous()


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
        code_to_idx = {
            code: class_to_idx[class_name]
            for code, class_name in code_to_class.items()
            if class_name in class_to_idx
        }

        self.transform = transform
        self.return_index = return_index
        self.class_protocol = class_protocol
        self._arrays: Dict[Path, np.ndarray] = {}
        self._spans: List[Tuple[int, int, Path, int]] = []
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
        return _window_to_tensor(window, file_path=file_path)

    def __getitem__(self, index: int):
        file_path, window_idx, target = self._resolve_sample(index)
        signal = self._load_window(file_path, window_idx)
        if self.transform is not None:
            signal = self.transform(signal)
        if self.return_index:
            return signal, target, index
        return signal, target


@dataclass(frozen=True)
class BearingFileRecord:
    domain: str
    code: str
    class_name: str
    class_idx: int
    file_path: Path
    num_windows: int


class BearingWindowFile:
    def __init__(
        self,
        record: BearingFileRecord,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.record = record
        self.transform = transform
        self._array = np.load(record.file_path, mmap_mode="c")
        self.num_windows = int(self._array.shape[0])

    def __len__(self) -> int:
        return self.num_windows

    def load_window(self, index: int) -> torch.Tensor:
        if index < 0:
            index += self.num_windows
        if index < 0 or index >= self.num_windows:
            raise IndexError(f"Index {index} out of range for bearing file with {self.num_windows} windows.")
        signal = _window_to_tensor(self._array[index], file_path=self.record.file_path)
        if self.transform is not None:
            signal = self.transform(signal)
        return signal

    def load_span(
        self,
        start: int,
        end: int,
        *,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if start < 0 or end < start or end > self.num_windows:
            raise IndexError(f"Invalid span [{start}, {end}) for bearing file with {self.num_windows} windows.")
        signals: List[torch.Tensor] = []
        applied_transform = transform if transform is not None else self.transform
        for index in range(start, end):
            signal = _window_to_tensor(self._array[index], file_path=self.record.file_path)
            if applied_transform is not None:
                signal = applied_transform(signal)
            signals.append(signal)
        if not signals:
            raise RuntimeError("Cannot load an empty span.")
        batch = torch.stack(signals, dim=0)
        labels = torch.full((end - start,), self.record.class_idx, dtype=torch.long)
        return batch, labels


def collect_bearing_records(
    *,
    data_root: Path,
    dataset_name: str,
    domains: Sequence[str],
    domain_protocol: str = "per_condition",
    class_protocol: str = "3cl",
    source_domain: str | None = None,
    share_codes_across_domains: bool = True,
    split_role: str = "all",
) -> Tuple[Dict[str, int], Dict[str, List[BearingFileRecord]]]:
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=data_root,
        dataset_name=dataset_name,
        domains=domains,
        domain_protocol=domain_protocol,
        class_protocol=class_protocol,
        source_domain=source_domain,
        share_codes_across_domains=share_codes_across_domains,
        split_role=split_role,
    )
    _, code_to_class = _class_protocol_map(class_protocol)
    records_by_domain: Dict[str, List[BearingFileRecord]] = {}

    for domain, files in files_by_domain.items():
        domain_records: List[BearingFileRecord] = []
        for file_path in files:
            code = file_path.stem.upper()
            class_name = code_to_class[code]
            class_idx = class_to_idx[class_name]
            arr = np.load(file_path, mmap_mode="c")
            num_windows = int(arr.shape[0]) if arr.ndim >= 2 else 0
            if num_windows <= 0:
                continue
            domain_records.append(
                BearingFileRecord(
                    domain=domain,
                    code=code,
                    class_name=class_name,
                    class_idx=class_idx,
                    file_path=file_path,
                    num_windows=num_windows,
                )
            )
        records_by_domain[domain] = domain_records
    return class_to_idx, records_by_domain


def sample_split_indices(
    targets: Sequence[int] | np.ndarray,
    train_ratio: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    y = np.asarray(targets, dtype=np.int64)
    length = int(y.size)
    if length == 0:
        return [], []
    if length == 1:
        return [0], [0]

    ratio = float(min(max(train_ratio, 0.0), 1.0))
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(length, generator=generator).tolist()
    train_size = int(round(length * ratio))
    train_size = max(1, min(train_size, length - 1))
    train_idx = perm[:train_size]
    test_idx = perm[train_size:]

    if not test_idx:
        test_idx = list(train_idx)
    if not train_idx:
        train_idx = list(test_idx)

    return train_idx, test_idx


def make_contiguous_spans(num_windows: int, chunk_size: int) -> List[Tuple[int, int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    spans: List[Tuple[int, int]] = []
    for start in range(0, num_windows, chunk_size):
        end = min(num_windows, start + chunk_size)
        spans.append((start, end))
    return spans


def split_contiguous_spans(
    spans: Sequence[Tuple[int, int]],
    train_split: int | None,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    spans = list(spans)
    if not spans:
        return [], []

    if train_split is None:
        return list(spans), list(spans)

    if len(spans) == 1:
        return list(spans), list(spans)

    ratio = max(1, min(99, int(train_split))) / 100.0
    train_batches = int(round(len(spans) * ratio))
    train_batches = max(1, min(train_batches, len(spans) - 1))
    train_spans = spans[:train_batches]
    test_spans = spans[train_batches:]
    if not test_spans:
        test_spans = list(train_spans)
    return train_spans, test_spans
