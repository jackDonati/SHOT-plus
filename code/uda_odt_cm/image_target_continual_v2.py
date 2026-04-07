from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from tqdm import tqdm

_SCRIPT_DIR = Path(__file__).resolve().parent
_CODE_DIR = _SCRIPT_DIR.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from uda_odt_cm.data import (
    DomainImageDataset,
    build_transforms,
    class_names_for_protocol,
    collect_domain_files,
    domain_names_for_protocol,
    domain_token,
    sample_split_indices,
)
from uda_odt_cm.loss import entropy
from uda_odt_cm import network as network_module
from uda_odt_cm.network import BackboneFactory, feat_bottleneck, feat_classifier


LR_GAMMA = 10.0
LR_POWER = 0.75
AVAILABLE_BACKBONES = getattr(
    network_module,
    "AVAILABLE_BACKBONES",
    ("vgg6", "cnn1", "cnn2", "cnn3", "cnn4"),
)
_ACTIVE_PROGRESS_BAR = None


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
        inputs = (
            inputs.to(device=device, dtype=torch.float32, non_blocking=True)
            .to(memory_format=torch.channels_last)
        )
        return inputs, labels, indices
    inputs, labels = batch
    inputs = (
        inputs.to(device=device, dtype=torch.float32, non_blocking=True)
        .to(memory_format=torch.channels_last)
    )
    return inputs, labels, None


def _sorted_class_names(class_to_idx: Dict[str, int]) -> List[str]:
    return [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]


def _source_ckpt_path(args, head: str) -> Path:
    return args.output_dir_src / f"{args.net}_source_{head}_{args.domain_protocol}_{args.class_protocol}.pt"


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
        if wasF:
            netF.train()
        if wasB:
            netB.train()
        if wasC:
            netC.train()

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


def _split_files(
    targets: Sequence[int] | np.ndarray,
    train_split: int | None,
    seed: int,
) -> Tuple[List[int], List[int]]:
    targets = np.asarray(targets, dtype=np.int64)
    if targets.size == 0:
        return [], []
    if train_split is None:
        all_indices = list(range(int(targets.size)))
        return all_indices, all_indices

    train_ratio = max(1, min(99, train_split)) / 100.0
    return sample_split_indices(targets, train_ratio, seed)


def _dataset_targets(dataset: Dataset) -> np.ndarray:
    if isinstance(dataset, DomainImageDataset):
        return dataset.targets
    if isinstance(dataset, Subset):
        parent_targets = _dataset_targets(dataset.dataset)
        subset_indices = np.asarray(dataset.indices, dtype=np.int64)
        return parent_targets[subset_indices]
    raise TypeError(f"Unsupported dataset type for target extraction: {type(dataset)}")


@dataclass(eq=False)
class SampleRecord:
    sample: torch.Tensor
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
    train_dataset: Dataset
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


    def update_domain(self, domain_pos: int, new_records: List[SampleRecord]) -> Dict[str, object]:
        stats: Dict[str, object] = {
            "before_size": sum(len(self._storage[(domain_pos, class_idx)]) for class_idx in range(self.class_num)),
            "after_size": 0,
            "inserted": 0,
            "replaced": 0,
            "per_class": [],
        }
        if self.class_buffer_size == 0:
            return stats

        grouped_new: Dict[int, List[SampleRecord]] = {c: [] for c in range(self.class_num)}
        for record in new_records:
            if record.pseudo_label < 0 or record.pseudo_label >= self.class_num:
                continue
            grouped_new[record.pseudo_label].append(record)

        for class_idx in range(self.class_num):
            bucket_key = (domain_pos, class_idx)
            current_bucket = self._storage[bucket_key]
            before_size = len(current_bucket)

            old_candidates = [
                rec
                for rec in current_bucket
                if rec.softmax is not None and int(rec.softmax.argmax().item()) == rec.pseudo_label
            ]
            new_candidates = grouped_new.get(class_idx, [])
            assigned_new = len(new_candidates)
            new_candidates = [
                rec
                for rec in new_candidates
                if rec.softmax is not None and int(rec.softmax.argmax().item()) == rec.pseudo_label
            ]
            consistent_new = len(new_candidates)

            combined_candidates = list(old_candidates) + list(new_candidates)
            combined_candidates.sort(key=lambda rec: rec.confidence, reverse=True)
            take: List[SampleRecord] = combined_candidates[: self.class_buffer_size]
            self._storage[bucket_key] = take

            selected_ids = {id(record) for record in take}
            retained_old = sum(1 for record in old_candidates if id(record) in selected_ids)
            inserted_new = sum(1 for record in new_candidates if id(record) in selected_ids)
            replaced_old = max(0, before_size - retained_old)
            after_size = len(take)

            stats["after_size"] = int(stats["after_size"]) + after_size
            stats["inserted"] = int(stats["inserted"]) + inserted_new
            stats["replaced"] = int(stats["replaced"]) + replaced_old
            per_class = stats["per_class"]
            if isinstance(per_class, list):
                per_class.append(
                    {
                        "class_idx": class_idx,
                        "before_size": before_size,
                        "after_size": after_size,
                        "assigned_new": assigned_new,
                        "consistent_new": consistent_new,
                        "inserted_new": inserted_new,
                        "retained_old": retained_old,
                        "replaced_old": replaced_old,
                    }
                )
        return stats

def format_buffer_update_log(
    domain_name: str,
    continual_batch_idx: int,
    num_cont_batches: int,
    stats: Dict[str, object],
) -> str:
    per_class_stats = stats.get("per_class", [])
    per_class_parts: List[str] = []
    if isinstance(per_class_stats, list):
        for entry in per_class_stats:
            if not isinstance(entry, dict):
                continue
            per_class_parts.append(
                "c{class_idx}: +{inserted_new}, -{replaced_old}, keep {retained_old}, "
                "valid {consistent_new}/{assigned_new}".format(**entry)
            )
    details = "; ".join(per_class_parts) if per_class_parts else "no class updates"
    return (
        f"[Buffer] {domain_name} continual batch {continual_batch_idx}/{num_cont_batches} - "
        f"inserted {int(stats.get('inserted', 0))}, replaced {int(stats.get('replaced', 0))}, "
        f"size {int(stats.get('before_size', 0))}->{int(stats.get('after_size', 0))} | {details}"
    )


def format_pseudolabel_trace_log(
    domain_name: str,
    continual_batch_idx: int,
    num_cont_batches: int,
    trace: Sequence[Tuple[str, float]],
) -> str:
    details = " | ".join(f"{stage} {accuracy:.2f}%" for stage, accuracy in trace)
    return f"[PseudoTrace] {domain_name} continual batch {continual_batch_idx}/{num_cont_batches} - {details}"


def format_interval_log_header(
    domain_name: str,
    continual_batch_idx: int,
    num_cont_batches: int,
) -> str:
    return f"\n===== {domain_name} continual batch {continual_batch_idx}/{num_cont_batches} ====="


class RecordImageDataset(Dataset):
    def __init__(self, records: Sequence[SampleRecord], transform) -> None:
        self.records = list(records)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        signal = record.sample
        if self.transform is not None:
            signal = self.transform(signal)
        return signal, record.pseudo_label


def _records_from_indices(
    labels: torch.Tensor,
    indices: torch.Tensor,
    domain_pos: int,
    train_dataset: Dataset,
) -> List[SampleRecord]:
    records: List[SampleRecord] = []
    labels_list = labels.tolist()
    indices_list = indices.tolist()
    for label, index in zip(labels_list, indices_list):
        sample, _, _ = train_dataset[int(index)]
        records.append(
            SampleRecord(
                sample=sample.to(dtype=torch.float32).contiguous().clone(),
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
                inputs = (
                    inputs.to(device=device, dtype=torch.float32, non_blocking=True)
                    .to(memory_format=torch.channels_last)
                )
                features = netB(netF(inputs))
                logits = netC(features)
                feats.append(features.float().cpu())
                outputs.append(logits.float().cpu())
    finally:
        torch.backends.cudnn.benchmark = old_bench
        if wasF:
            netF.train()
        if wasB:
            netB.train()

    return torch.cat(feats, dim=0), torch.cat(outputs, dim=0)



def _support_count(num_items: int, ratio: float, min_support: int, max_support: int) -> int:
    if num_items <= 0:
        return 0
    count = int(math.ceil(max(0.0, ratio) * num_items))
    count = max(1, count)
    count = max(max(0, min_support), count)
    count = min(count, num_items)
    if max_support > 0:
        count = min(count, max_support)
    return count


def _class_margin_scores(probabilities_np: np.ndarray) -> np.ndarray:
    num_samples, num_classes = probabilities_np.shape
    if num_classes <= 1:
        return probabilities_np.copy()

    scores = np.empty_like(probabilities_np)
    for class_idx in range(num_classes):
        other_probs = np.delete(probabilities_np, class_idx, axis=1)
        max_other = other_probs.max(axis=1)
        scores[:, class_idx] = probabilities_np[:, class_idx] - max_other
    return scores


def _build_support_centroids(
    all_fea_np: np.ndarray,
    probabilities_np: np.ndarray,
    margin_scores_np: np.ndarray,
    predict_np: np.ndarray,
    args,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_samples, num_classes = probabilities_np.shape
    support_mask = np.zeros(num_samples, dtype=bool)

    cls_count = np.bincount(predict_np, minlength=num_classes)
    labelset = np.where(cls_count > args.threshold)[0]
    if labelset.size == 0:
        labelset = np.arange(num_classes)

    centroids: List[np.ndarray] = []
    centroid_classes: List[int] = []
    fallback_topk = max(1, int(args.pseudo_support_fallback_topk))

    for class_idx in labelset.tolist():
        class_members = np.where(predict_np == class_idx)[0]
        if class_members.size > 0:
            order = np.argsort(-margin_scores_np[class_members, class_idx], kind="stable")
            class_members = class_members[order]
            support_count = _support_count(
                class_members.size,
                args.pseudo_support_ratio,
                args.pseudo_support_min,
                args.pseudo_support_max,
            )
            support_indices = class_members[:support_count]
            support_mask[support_indices] = True
        else:
            support_count = min(num_samples, fallback_topk)
            if args.pseudo_support_max > 0:
                support_count = min(support_count, args.pseudo_support_max)
            order = np.argsort(-margin_scores_np[:, class_idx], kind="stable")
            support_indices = order[:support_count]

        if support_indices.size == 0:
            continue

        weights = np.maximum(probabilities_np[support_indices, class_idx], 1e-8) ** args.pseudo_support_weight_power
        weight_sum = float(weights.sum())
        if weight_sum <= 0.0:
            centroid = all_fea_np[support_indices].mean(axis=0)
        else:
            centroid = (all_fea_np[support_indices] * weights[:, None]).sum(axis=0) / weight_sum

        if args.distance == "cosine":
            norm = np.linalg.norm(centroid)
            if norm > 0.0:
                centroid = centroid / norm

        centroids.append(centroid.astype(all_fea_np.dtype, copy=False))
        centroid_classes.append(class_idx)

    if not centroids:
        return (
            support_mask,
            np.empty((0, all_fea_np.shape[1]), dtype=all_fea_np.dtype),
            np.empty((0,), dtype=np.int64),
        )

    return support_mask, np.stack(centroids, axis=0), np.asarray(centroid_classes, dtype=np.int64)



def assign_pseudo_labels(
    records: List[SampleRecord],
    netF,
    netB,
    netC,
    device: torch.device,
    args,
) -> Tuple[np.ndarray, List[Tuple[str, float]]]:
    if not records:
        return np.array([], dtype=np.int64), []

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
        args.halfp,
    )
    probabilities = torch.softmax(all_output, dim=1)
    _, predict = torch.max(probabilities, 1)
    predict_np = predict.cpu().numpy().astype(np.int64, copy=False)
    trace: List[Tuple[str, float]] = []

    trace_count = min(
        getattr(args, "_pseudo_trace_new_count", 0),
        len(predict_np),
        len(getattr(args, "_pseudo_trace_new_gt", [])),
    )
    if getattr(args, "_pseudo_trace_enabled", False) and trace_count > 0:
        trace.append(
            (
                "target-model argmax",
                float((predict_np[:trace_count] == args._pseudo_trace_new_gt[:trace_count]).mean() * 100.0),
            )
        )

    if args.distance == "cosine":
        all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1)), dim=1)
        all_fea = F.normalize(all_fea, dim=1)

    all_fea_np = all_fea.float().cpu().numpy()
    if args.distance == "cosine":
        all_fea_np = all_fea_np / np.maximum(np.linalg.norm(all_fea_np, axis=1, keepdims=True), 1e-8)

    probabilities_np = probabilities.float().cpu().numpy()
    margin_scores_np = _class_margin_scores(probabilities_np)
    num_refinement_iters = max(1, int(args.pseudo_refine_iters))

    for refine_idx in range(num_refinement_iters):
        support_mask, centroids, centroid_classes = _build_support_centroids(
            all_fea_np,
            probabilities_np,
            margin_scores_np,
            predict_np,
            args,
        )
        if centroids.size == 0 or centroid_classes.size == 0:
            break

        dd = cdist(all_fea_np, centroids, args.distance)
        nearest_labels = centroid_classes[dd.argmin(axis=1)]

        new_predict = predict_np.copy()
        relabel_mask = ~support_mask
        if np.any(relabel_mask):
            new_predict[relabel_mask] = nearest_labels[relabel_mask]

        predict_np = new_predict

        if getattr(args, "_pseudo_trace_enabled", False) and trace_count > 0:
            trace.append(
                (
                    f"clustering iter {refine_idx + 1}",
                    float((predict_np[:trace_count] == args._pseudo_trace_new_gt[:trace_count]).mean() * 100.0),
                )
            )

    return predict_np.astype(np.int64), trace

def predict_classifier_labels(
    records: List[SampleRecord],
    netF,
    netB,
    netC,
    device: torch.device,
    args,
    *,
    seed_components: Sequence[int],
) -> np.ndarray:
    if not records:
        return np.array([], dtype=np.int64)

    _, logits = _run_inference(
        records,
        netF,
        netB,
        netC,
        device,
        args.inference_batch_size,
        args.eval_transform,
        compose_seed(args.seed, *seed_components),
        args.amp,
        args.halfp,
    )
    return logits.argmax(dim=1).cpu().numpy().astype(np.int64)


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
    if _ACTIVE_PROGRESS_BAR is not None:
        _ACTIVE_PROGRESS_BAR.write(message)
    else:
        print(message)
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
        domain_protocol=args.domain_protocol,
        class_protocol=args.class_protocol,
        source_domain=args.source_domain,
    )
    args.class_names = _sorted_class_names(class_to_idx)

    loader_workers = 0 if args.deterministic else args.worker
    streams: List[DomainStream] = []
    for seq_pos, domain_index in enumerate(args.target_sequence):
        domain_name = domain_names[domain_index]
        files = files_by_domain[domain_name]
        train_base_dataset = DomainImageDataset(
            files,
            class_to_idx,
            transform=None,
            return_index=True,
            class_protocol=args.class_protocol,
        )
        train_indices, test_indices = _split_files(train_base_dataset.targets, args.train_split, seed=args.seed + seq_pos)
        train_dataset = Subset(train_base_dataset, train_indices)
        test_dataset = Subset(
            DomainImageDataset(
                files,
                class_to_idx,
                transform=args.eval_transform,
                return_index=True,
                class_protocol=args.class_protocol,
            ),
            test_indices,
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


def build_optimizer(args, netF, netB) -> optim.Optimizer:
    param_group = []
    for param in netF.parameters():
        if args.lr_decay1 > 0:
            param_group.append({"params": param, "lr": args.lr * args.lr_decay1})
        else:
            param.requires_grad = False
    for param in netB.parameters():
        if args.lr_decay2 > 0:
            param_group.append({"params": param, "lr": args.lr * args.lr_decay2})
        else:
            param.requires_grad = False
    optimizer = optim.SGD(param_group)
    return op_copy(optimizer)


def _build_backbone(net_name: str):
    return BackboneFactory(net_name).build()


def continual_adaptation(args, device: torch.device) -> None:
    streams = prepare_domain_streams(args, device, args.domain_names)
    buffer = ReplayBuffer(len(streams), args.class_num, args.class_buffer_size, seed=args.seed)
    est_total_updates = estimate_total_updates(streams, args)

    netF = _build_backbone(args.net).to(device)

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

    source_f_state = torch.load(_source_ckpt_path(args, "F"), map_location=device)
    source_b_state = torch.load(_source_ckpt_path(args, "B"), map_location=device)
    source_c_state = torch.load(_source_ckpt_path(args, "C"), map_location=device)

    netF.load_state_dict(source_f_state)
    netB.load_state_dict(source_b_state)
    netC.load_state_dict(source_c_state)
    netC.eval()
    for param in netC.parameters():
        param.requires_grad = False

    source_netF = _build_backbone(args.net).to(device)
    source_netB = feat_bottleneck(
        feature_dim=source_netF.in_features,
        bottleneck_dim=args.bottleneck,
        type=args.classifier,
    ).to(device)
    source_netC = feat_classifier(
        class_num=args.class_num,
        bottleneck_dim=args.bottleneck,
        type=args.layer,
    ).to(device)
    source_netF = source_netF.to(memory_format=torch.channels_last)
    source_netB = source_netB.to(memory_format=torch.channels_last)
    source_netF.load_state_dict(source_f_state)
    source_netB.load_state_dict(source_b_state)
    source_netC.load_state_dict(source_c_state)
    source_netF.eval()
    source_netB.eval()
    source_netC.eval()
    for module in (source_netF, source_netB, source_netC):
        for param in module.parameters():
            param.requires_grad = False

    global _ACTIVE_PROGRESS_BAR
    progress_bar = tqdm(total=est_total_updates, dynamic_ncols=True, desc="Continual SHOT")
    _ACTIVE_PROGRESS_BAR = progress_bar
    acc_matrix = np.full((len(streams), len(streams)), np.nan, dtype=np.float32)

    for domain_pos, domain in enumerate(streams):
        optimizer = build_optimizer(args, netF, netB)
        reset_optimizer_lrs(optimizer)
        scaler = amp_grad_scaler(device, enabled=args.amp, halfp=args.halfp)
        domain_iter = 0
        domain_max_iter = estimate_domain_updates(domain, args, len(buffer))
        feature_lr = args.lr * args.lr_decay1 if args.lr_decay1 > 0 else 0.0
        bottleneck_lr = args.lr * args.lr_decay2 if args.lr_decay2 > 0 else 0.0

        log_and_print(
            args,
            f"\n=== Adapting to {domain.name} ({domain_pos + 1}/{len(streams)}) - {domain.train_length} samples ===",
        )
        log_and_print(
            args,
            f"[Optim] feature_lr={feature_lr:.2e}, bottleneck_lr={bottleneck_lr:.2e}, "
            f"continual_batch_size={args.continual_batch_size}, replay={args.replay}, "
            f"class_buffer_size={args.class_buffer_size}",
        )
        pre_acc, _ = cal_acc(domain.test_loader, netF, netB, netC, device, False)
        log_and_print(args, f"[Eval] Before adaptation on {domain.name}: accuracy {pre_acc:.2f}%")

        stream_targets = torch.tensor(_dataset_targets(domain.train_dataset), dtype=torch.long)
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
            current_batch_gt = np.asarray([record.gt_label for record in records_new], dtype=np.int64)
            replay_records = buffer.sample(args.replay)
            union_records = records_new + replay_records
            should_log_pseudo = continual_batch_idx == 1 or (
                args.interval_batch and args.interval_batch > 0 and continual_batch_idx % args.interval_batch == 0
            )

            args._pseudo_trace_enabled = args.log_pseudolabel_refinement_accuracy and should_log_pseudo
            args._pseudo_trace_new_count = len(records_new)
            args._pseudo_trace_new_gt = current_batch_gt

            if args.force_source_pseudolabels:
                pseudo_trace: List[Tuple[str, float]] = []
                if args._pseudo_trace_enabled:
                    _, pseudo_trace = assign_pseudo_labels(union_records, netF, netB, netC, device, args)
                pseudo_labels = predict_classifier_labels(
                    union_records,
                    source_netF,
                    source_netB,
                    source_netC,
                    device,
                    args,
                    seed_components=(43, domain_pos, continual_batch_idx, len(union_records)),
                )
            else:
                pseudo_labels, pseudo_trace = assign_pseudo_labels(union_records, netF, netB, netC, device, args)
            for record, label in zip(union_records, pseudo_labels):
                record.pseudo_label = int(label)

            current_batch_pseudo = np.asarray(pseudo_labels[: len(records_new)], dtype=np.int64)
            current_batch_pseudo_acc = float((current_batch_pseudo == current_batch_gt).mean() * 100.0)
            if should_log_pseudo:
                log_and_print(
                    args,
                    format_interval_log_header(
                        domain.name,
                        continual_batch_idx,
                        domain.num_cont_batches,
                    ),
                )
                if args.log_pseudolabel_refinement_accuracy and pseudo_trace:
                    log_and_print(
                        args,
                        format_pseudolabel_trace_log(
                            domain.name,
                            continual_batch_idx,
                            domain.num_cont_batches,
                            pseudo_trace,
                        ),
                    )
                source_batch_acc_str = ""
                if args.log_source_batch_accuracy:
                    source_batch_pred = predict_classifier_labels(
                        records_new,
                        source_netF,
                        source_netB,
                        source_netC,
                        device,
                        args,
                        seed_components=(47, domain_pos, continual_batch_idx, len(records_new)),
                    )
                    source_batch_acc = float((source_batch_pred == current_batch_gt).mean() * 100.0)
                    source_batch_acc_str = f" | source-model classifier accuracy {source_batch_acc:.2f}%"
                log_and_print(
                    args,
                    f"[Pseudo] {domain.name} continual batch {continual_batch_idx}/{domain.num_cont_batches} - "
                    f"current batch pseudo-label accuracy {current_batch_pseudo_acc:.2f}%"
                    f"{source_batch_acc_str}",
                )

            args._pseudo_trace_enabled = False
            args._pseudo_trace_new_count = 0
            args._pseudo_trace_new_gt = np.empty((0,), dtype=np.int64)

            if args.max_epoch > 0 and union_records:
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
                        mini_inputs = (
                            mini_inputs.to(device=device, dtype=torch.float32, non_blocking=True)
                            .to(memory_format=torch.channels_last)
                        )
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

            refresh_soft_labels(records_new, netF, netB, netC, device, args)
            existing_records = buffer.all_records()
            refresh_soft_labels(existing_records, netF, netB, netC, device, args)
            dropped = buffer.drop_inconsistent()
            if dropped > 0:
                log_and_print(args, f"[Buffer] Removed {dropped} inconsistent samples.")
            buffer_update_stats = buffer.update_domain(domain_pos, records_new)
            log_and_print(
                args,
                format_buffer_update_log(
                    domain.name,
                    continual_batch_idx,
                    domain.num_cont_batches,
                    buffer_update_stats,
                ),
            )

            if args.interval_batch and args.interval_batch > 0 and continual_batch_idx % args.interval_batch == 0:
                acc, _ = cal_acc(domain.test_loader, netF, netB, netC, device, False)
                log_and_print(
                    args,
                    f"[{domain.name}] Continual batch {continual_batch_idx}/{domain.num_cont_batches} - accuracy {acc:.2f}%",
                )

        for eval_idx, eval_stream in enumerate(streams):
            acc, _ = cal_acc(eval_stream.test_loader, netF, netB, netC, device, False)
            acc_matrix[eval_idx, domain_pos] = acc
            log_and_print(args, f"[Eval] After domain {domain.name}: {eval_stream.name} accuracy {acc:.2f}%")

        if args.issave:
            suffix = f"{domain_token(domain.name)}_{domain_pos + 1}"
            torch.save(netF.state_dict(), args.output_dir_seq / f"{args.net}_target_F_{suffix}.pt")
            torch.save(netB.state_dict(), args.output_dir_seq / f"{args.net}_target_B_{suffix}.pt")
            torch.save(netC.state_dict(), args.output_dir_seq / f"{args.net}_target_C_{suffix}.pt")

    progress_bar.close()
    _ACTIVE_PROGRESS_BAR = None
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
    parser.add_argument("--s", type=int, default=0, help="source domain index")
    parser.add_argument(
        "--t",
        type=int,
        nargs="+",
        default=None,
        help="sequence of target domain indices (space separated)",
    )
    parser.add_argument("--max_epoch", type=int, default=1, help="epochs per continual batch")
    parser.add_argument("--batch_size", type=int, default=16, help="inner mini-batch size")
    parser.add_argument(
        "--inference_batch_size",
        type=int,
        default=32,
        help="mini-batch size used only for pseudo-label and softmax inference",
    )
    parser.add_argument("--worker", type=int, default=2, help="number of dataloader workers")
    parser.add_argument("--dset", type=str, default="processed", choices=["processed", "fft"])
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument(
        "--net",
        type=str,
        default="vgg6",
        choices=AVAILABLE_BACKBONES,
        help=f"backbone ({', '.join(AVAILABLE_BACKBONES)})",
    )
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
    parser.add_argument(
        "--log_source_batch_accuracy",
        type=str2bool,
        default=True,
        help="log source-model classifier accuracy on the same new-batch samples used for pseudo-label accuracy",
    )
    parser.add_argument(
        "--force_source_pseudolabels",
        type=str2bool,
        default=False,
        help="force pseudo-labels to be the predictions of the initial frozen source model",
    )
    parser.add_argument(
        "--log_pseudolabel_refinement_accuracy",
        type=str2bool,
        default=True,
        help="log target-model argmax and every clustering refinement accuracy on the same new-batch samples",
    )
    parser.add_argument(
        "--pseudo_refine_iters",
        type=int,
        default=1,
        help="number of hybrid centroid-refinement passes per union set",
    )
    parser.add_argument(
        "--pseudo_support_ratio",
        type=float,
        default=0.4,
        help="fraction of current class assignments used as high-confidence centroid support",
    )
    parser.add_argument(
        "--pseudo_support_min",
        type=int,
        default=3,
        help="minimum number of support samples per class when building centroids",
    )
    parser.add_argument(
        "--pseudo_support_max",
        type=int,
        default=10,
        help="maximum number of support samples per class when building centroids (<=0 disables the cap)",
    )
    parser.add_argument(
        "--pseudo_support_weight_power",
        type=float,
        default=2.0,
        help="power applied to class probabilities when computing support-weighted centroids",
    )
    parser.add_argument(
        "--pseudo_support_fallback_topk",
        type=int,
        default=3,
        help="top-k fallback support size for classes absent from the current hard assignments",
    )
    parser.add_argument(
        "--skip_second_centroid_refinement",
        type=str2bool,
        default=True,
        help="stop pseudo-label clustering after the first centroid refinement iteration",
    )
    parser.add_argument("--threshold", type=int, default=-1)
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
    parser.add_argument("--continual_batch_size", type=int, default=64, help="size of each continual batch")
    parser.add_argument(
        "--class_buffer_size",
        type=int,
        default=10,
        help="slots per class per target domain inside the replay buffer",
    )
    parser.add_argument(
        "--replay",
        type=int_or_none,
        default=None,
        help="number of replay samples to mix at each continual batch (None -> use entire buffer)",
    )
    parser.add_argument(
        "--interval_batch",
        type=int,
        default=50,
        help="evaluate the current domain every N continual batches",
    )
    parser.add_argument(
        "--domain_protocol",
        type=str,
        default="per_condition",
        choices=["per_condition", "artificial2real", "mixed"],
    )
    parser.add_argument(
        "--class_protocol",
        type=str,
        default="3cl",
        choices=["3cl", "5cl"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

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

    domain_names = domain_names_for_protocol(args.domain_protocol)
    args.class_num = len(class_names_for_protocol(args.class_protocol))

    args.train_transform, args.eval_transform = build_transforms()
    args.domain_names = domain_names
    if args.domain_protocol == "artificial2real":
        args.s = 0
        args.t = [1]
    elif args.t is None:
        args.t = [idx for idx in range(len(domain_names)) if idx != args.s]

    if args.s < 0 or args.s >= len(domain_names):
        raise ValueError(f"--s must be in [0, {len(domain_names) - 1}] for protocol {args.domain_protocol}.")
    if any(idx < 0 or idx >= len(domain_names) for idx in args.t):
        raise ValueError(f"--t contains invalid indices for protocol {args.domain_protocol}.")
    if args.domain_protocol == "per_condition" and any(idx == args.s for idx in args.t):
        raise ValueError("For per_condition, target sequence must not include the source domain index.")
    args.target_sequence = args.t

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ### ADDED

    if args.amp and args.halfp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("--halfp bf16 requested, but the current CUDA device does not support bfloat16.")
    if not args.amp:
        args.halfp = None

    base_dir = Path(__file__).resolve().parent
    data_folder = base_dir / "../data"
    args.data_root = data_folder.resolve()

    args.source_domain = domain_names[args.s]
    args.name_src = domain_token(args.source_domain)
    source_output_base = (base_dir / args.output_src).resolve()
    args.output_dir_src = source_output_base / args.da / args.dset / args.name_src

    target_output_base = (base_dir / args.output).resolve()
    sequence_token = args.name_src + "_" + "-".join(domain_token(domain_names[idx]) for idx in args.target_sequence)
    args.sequence_token = sequence_token
    args.output_dir_seq = target_output_base / args.da / args.dset / f"continual_{sequence_token}"
    args.output_dir_seq.mkdir(parents=True, exist_ok=True)

    args.savename = f"{args.net}_par_{args.cls_par}_cb{args.class_buffer_size}_bs{args.continual_batch_size}_mb{args.batch_size}_epoch{args.max_epoch}"
    args.savename += "_v2hyb"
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

    log_path = args.output_dir_seq / f"log_{args.savename}.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        args.out_file = log_file
        log_file.write(print_args(args) + "\n")
        log_file.flush()
        continual_adaptation(args, device)


if __name__ == "__main__":
    main()
