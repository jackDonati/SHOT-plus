from __future__ import annotations

import argparse
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
_PARENT_DIR = _SCRIPT_DIR.parent
if str(_PARENT_DIR) not in sys.path:
    sys.path.insert(0, str(_PARENT_DIR))

try:
    from uda_odt_cm.data_bearing_batch import (
        BearingFileRecord,
        BearingWindowFile,
        build_transforms,
        class_names_for_protocol,
        collect_bearing_records,
        code_split_tag,
        domain_names_for_protocol,
        domain_token,
        make_contiguous_spans,
        split_contiguous_spans,
    )
    from uda_odt_cm.loss import entropy
    from uda_odt_cm import network as network_module
    from uda_odt_cm.network import BackboneFactory, feat_bottleneck, feat_classifier
except ImportError:
    from data_bearing_batch import (
        BearingFileRecord,
        BearingWindowFile,
        build_transforms,
        class_names_for_protocol,
        collect_bearing_records,
        code_split_tag,
        domain_names_for_protocol,
        domain_token,
        make_contiguous_spans,
        split_contiguous_spans,
    )
    from loss import entropy
    import network as network_module
    from network import BackboneFactory, feat_bottleneck, feat_classifier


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


def int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    lowered = value.strip().lower()
    if lowered == "none":
        return None
    return int(value)


def half_precision_or_none(value: str | None) -> str | None:
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered == "none":
        return None
    if lowered in {"fp16", "bf16"}:
        return lowered
    raise argparse.ArgumentTypeError("--halfp must be one of: None, fp16, bf16")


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


def op_copy(optimizer: optim.Optimizer) -> optim.Optimizer:
    for param_group in optimizer.param_groups:
        param_group["lr0"] = param_group["lr"]
    return optimizer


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


def reset_optimizer_lrs(optimizer: optim.Optimizer) -> None:
    for param_group in optimizer.param_groups:
        if "lr0" in param_group:
            param_group["lr"] = param_group["lr0"]


def _build_backbone(net_name: str):
    return BackboneFactory(net_name).build()


def _source_ckpt_path(args, head: str) -> Path:
    split_tag = code_split_tag(args.domain_protocol, args.share_codes_across_domains)
    return args.output_dir_src / f"{args.net}_source_{head}_{args.domain_protocol}_{args.class_protocol}_{split_tag}.pt"


def _forward_logits(inputs: torch.Tensor, netF, netB, netC) -> torch.Tensor:
    return netC(netB(netF(inputs)))


def _majority_vote(preds: torch.Tensor, class_num: int) -> Tuple[int, float]:
    counts = torch.bincount(preds.to(torch.long), minlength=class_num)
    label = int(torch.argmax(counts).item())
    ratio = float(counts[label].item() / max(1, preds.numel()))
    return label, ratio


def _preds_from_probs(probs: torch.Tensor, class_num: int, mode: str) -> torch.Tensor:
    sample_preds = torch.argmax(probs, dim=1)
    if mode == "sample":
        return sample_preds
    if mode == "batch":
        pred_label, _ = _majority_vote(sample_preds, class_num)
        return torch.full_like(sample_preds, pred_label)
    raise ValueError(f"Unsupported prediction mode: {mode}")


def _to_device_inputs(inputs: torch.Tensor, device: torch.device) -> torch.Tensor:
    return inputs.to(device=device, dtype=torch.float32, non_blocking=True).to(memory_format=torch.channels_last)


@dataclass
class SampleRecord:
    sample: torch.Tensor
    pseudo_label: int
    confidence: float
    domain_pos: int
    code: str
    gt_label: int
    arrival_step: int = -1


@dataclass
class BatchPseudoInfo:
    batch_label: int
    batch_confidence: float
    batch_margin: float
    sample_support_ratio: float
    source_majority_label: int
    source_majority_ratio: float
    current_majority_label: int
    current_majority_ratio: float
    accepted: bool


@dataclass
class BearingState:
    domain_name: str
    domain_pos: int
    record: BearingFileRecord
    accessor: BearingWindowFile
    train_spans: List[Tuple[int, int]]
    test_spans: List[Tuple[int, int]]
    seen_batches: int = 0
    accepted_batches: int = 0
    posterior: torch.Tensor = field(default_factory=lambda: torch.empty(0))

    def init_posterior(self, class_num: int) -> None:
        if self.posterior.numel() == 0:
            self.posterior = torch.full((class_num,), 1.0 / class_num, dtype=torch.float32)

    @property
    def code(self) -> str:
        return self.record.code

    @property
    def class_idx(self) -> int:
        return self.record.class_idx

    def has_train_batches(self) -> bool:
        return self.seen_batches < len(self.train_spans)

    def next_train_span(self) -> Tuple[int, int]:
        span = self.train_spans[self.seen_batches]
        self.seen_batches += 1
        return span


@dataclass
class DomainStream:
    name: str
    original_index: int
    seq_pos: int
    bearings: List[BearingState]

    @property
    def num_train_batches(self) -> int:
        return sum(len(b.train_spans) for b in self.bearings)


class ReplayBuffer:
    def __init__(
        self,
        num_domains: int,
        class_num: int,
        class_buffer_size: int,
        seed: int,
        *,
        per_bearing_cap: int = 2,
    ) -> None:
        self.class_buffer_size = max(0, class_buffer_size)
        self.class_num = int(class_num)
        self.num_domains = int(num_domains)
        self.per_bearing_cap = max(0, int(per_bearing_cap))
        self._rng = random.Random(seed)
        self._storage: Dict[Tuple[int, int], List[SampleRecord]] = {
            (domain_pos, class_idx): []
            for domain_pos in range(self.num_domains)
            for class_idx in range(self.class_num)
        }

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._storage.values())

    def classes_present(self) -> set[int]:
        classes: set[int] = set()
        for (_domain_pos, class_idx), records in self._storage.items():
            if records:
                classes.add(class_idx)
        return classes

    def all_records(self) -> List[SampleRecord]:
        records: List[SampleRecord] = []
        for bucket in self._storage.values():
            records.extend(bucket)
        return records

    def sample_balanced(self, per_class: int | None) -> List[SampleRecord]:
        if per_class is None:
            return self.all_records()
        per_class = max(0, int(per_class))
        if per_class == 0:
            return []
        selected: List[SampleRecord] = []
        for class_idx in range(self.class_num):
            pool: List[SampleRecord] = []
            for domain_pos in range(self.num_domains):
                pool.extend(self._storage[(domain_pos, class_idx)])
            if not pool:
                continue
            pool.sort(key=lambda rec: (rec.confidence, rec.arrival_step), reverse=True)
            if len(pool) <= per_class:
                selected.extend(pool)
            else:
                top_pool = pool[: max(per_class * 2, per_class)]
                selected.extend(self._rng.sample(top_pool, per_class))
        return selected

    def add_records(self, domain_pos: int, records: Sequence[SampleRecord]) -> Dict[str, int]:
        stats = {"inserted": 0, "replaced": 0, "before": 0, "after": 0}
        if self.class_buffer_size == 0:
            return stats

        grouped: Dict[int, List[SampleRecord]] = {class_idx: [] for class_idx in range(self.class_num)}
        for record in records:
            if 0 <= int(record.pseudo_label) < self.class_num:
                grouped[int(record.pseudo_label)].append(record)

        for class_idx in range(self.class_num):
            key = (domain_pos, class_idx)
            existing = list(self._storage[key])
            stats["before"] += len(existing)
            candidates = existing + grouped[class_idx]
            if not candidates:
                continue

            by_code: Dict[str, List[SampleRecord]] = defaultdict(list)
            for rec in candidates:
                by_code[rec.code].append(rec)

            diversified: List[SampleRecord] = []
            for recs in by_code.values():
                recs.sort(key=lambda rec: (rec.confidence, rec.arrival_step), reverse=True)
                if self.per_bearing_cap > 0:
                    diversified.extend(recs[: self.per_bearing_cap])
                else:
                    diversified.extend(recs)

            diversified.sort(key=lambda rec: (rec.confidence, rec.arrival_step), reverse=True)
            kept = diversified[: self.class_buffer_size]
            existing_ids = {id(rec) for rec in existing}
            kept_old = sum(1 for rec in kept if id(rec) in existing_ids)
            inserted_new = sum(1 for rec in kept if id(rec) not in existing_ids)
            replaced_old = max(0, len(existing) - kept_old)
            stats["inserted"] += inserted_new
            stats["replaced"] += replaced_old
            self._storage[key] = kept
            stats["after"] += len(kept)
        return stats


class RecordDataset(Dataset):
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
    dataset = RecordDataset(records, transform=transform)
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


def log_and_print(args, message: str) -> None:
    if _ACTIVE_PROGRESS_BAR is not None:
        _ACTIVE_PROGRESS_BAR.write(message)
    else:
        print(message)
    args.out_file.write(message + "\n")
    args.out_file.flush()


def _prepare_domain_streams(args) -> List[DomainStream]:
    target_domains = [args.domain_names[idx] for idx in args.target_sequence]
    class_to_idx, records_by_domain = collect_bearing_records(
        data_root=args.data_root,
        dataset_name=args.dset,
        domains=target_domains,
        domain_protocol=args.domain_protocol,
        class_protocol=args.class_protocol,
        source_domain=args.source_domain,
        share_codes_across_domains=args.share_codes_across_domains,
        split_role="target",
    )
    args.class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]

    streams: List[DomainStream] = []
    for seq_pos, domain_index in enumerate(args.target_sequence):
        domain_name = args.domain_names[domain_index]
        bearing_states: List[BearingState] = []
        for record in records_by_domain[domain_name]:
            accessor = BearingWindowFile(record, transform=None)
            spans = make_contiguous_spans(len(accessor), args.continual_batch_size)
            train_spans, test_spans = split_contiguous_spans(spans, args.train_split)
            if not train_spans:
                continue
            state = BearingState(
                domain_name=domain_name,
                domain_pos=seq_pos,
                record=record,
                accessor=accessor,
                train_spans=train_spans,
                test_spans=test_spans if test_spans else list(train_spans),
            )
            state.init_posterior(args.class_num)
            bearing_states.append(state)
        if not bearing_states:
            raise RuntimeError(f"No target bearings found for domain '{domain_name}'.")
        streams.append(
            DomainStream(
                name=domain_name,
                original_index=domain_index,
                seq_pos=seq_pos,
                bearings=bearing_states,
            )
        )
    return streams


def _iter_domain_batches(domain: DomainStream, *, switch_bearing: bool, seed: int):
    rng = random.Random(seed)
    if switch_bearing:
        active = [bearing for bearing in domain.bearings if bearing.has_train_batches()]
        while active:
            bearing = rng.choice(active)
            start, end = bearing.next_train_span()
            yield bearing, start, end
            active = [item for item in active if item.has_train_batches()]
    else:
        order = list(domain.bearings)
        rng.shuffle(order)
        for bearing in order:
            while bearing.has_train_batches():
                start, end = bearing.next_train_span()
                yield bearing, start, end


def _estimate_total_updates(streams: Sequence[DomainStream], args) -> int:
    per_event_records = max(1, args.max_new_per_batch + args.replay_per_class * max(1, args.min_update_classes))
    per_event_steps = max(1, math.ceil(per_event_records / max(1, args.batch_size)))
    total_events = sum(domain.num_train_batches for domain in streams)
    return max(1, total_events * max(1, args.max_epoch) * per_event_steps)


def _batch_teacher(
    inputs_cpu: torch.Tensor,
    bearing: BearingState,
    netF,
    netB,
    netC,
    source_netF,
    source_netB,
    source_netC,
    device: torch.device,
    args,
) -> Tuple[BatchPseudoInfo, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    inputs = _to_device_inputs(inputs_cpu, device)

    wasF, wasB, wasC = netF.training, netB.training, netC.training
    netF.eval()
    netB.eval()
    netC.eval()
    try:
        with torch.no_grad(), amp_autocast(device, enabled=args.amp, halfp=args.halfp):
            cur_logits = _forward_logits(inputs, netF, netB, netC)
            src_logits = _forward_logits(inputs, source_netF, source_netB, source_netC)
    finally:
        if wasF:
            netF.train()
        if wasB:
            netB.train()
        if wasC:
            netC.train()

    cur_probs = torch.softmax(cur_logits.float(), dim=1).cpu()
    src_probs = torch.softmax(src_logits.float(), dim=1).cpu()

    mean_log_src = torch.log(src_probs.clamp_min(args.epsilon)).mean(dim=0)
    mean_log_cur = torch.log(cur_probs.clamp_min(args.epsilon)).mean(dim=0)
    batch_log = args.source_batch_weight * mean_log_src + args.current_batch_weight * mean_log_cur

    if args.teacher_mode == "batch":
        combined_log = batch_log
    elif args.teacher_mode == "batch_with_bearing_prior":
        combined_log = batch_log
        if bearing.posterior.numel() == args.class_num:
            combined_log = combined_log + args.bearing_prior_weight * torch.log(bearing.posterior.clamp_min(args.epsilon))
    else:
        raise ValueError(f"Unsupported teacher mode: {args.teacher_mode}")

    combined_prob = torch.softmax(combined_log, dim=0)
    batch_label = int(torch.argmax(combined_prob).item())
    top_values = torch.topk(combined_prob, k=min(2, args.class_num)).values
    batch_conf = float(top_values[0].item())
    batch_margin = float((top_values[0] - top_values[1]).item()) if args.class_num > 1 else batch_conf

    src_sample_pred = torch.argmax(src_probs, dim=1)
    cur_sample_pred = torch.argmax(cur_probs, dim=1)

    src_majority_label, src_majority_ratio = _majority_vote(src_sample_pred, args.class_num)
    cur_majority_label, cur_majority_ratio = _majority_vote(cur_sample_pred, args.class_num)

    sample_teacher = args.source_sample_weight * src_probs + args.current_sample_weight * cur_probs
    sample_support_ratio = float((torch.argmax(sample_teacher, dim=1) == batch_label).float().mean().item())

    accepted = (
        batch_conf >= args.teacher_conf_thresh
        and batch_margin >= args.teacher_margin_thresh
        and sample_support_ratio >= args.teacher_support_thresh
    )

    if args.teacher_mode == "batch_with_bearing_prior":
        accepted = accepted and bearing.seen_batches > args.bearing_warmup_batches

    if args.require_model_agreement:
        accepted = accepted and (src_majority_label == cur_majority_label == batch_label)

    info = BatchPseudoInfo(
        batch_label=batch_label,
        batch_confidence=batch_conf,
        batch_margin=batch_margin,
        sample_support_ratio=sample_support_ratio,
        source_majority_label=src_majority_label,
        source_majority_ratio=src_majority_ratio,
        current_majority_label=cur_majority_label,
        current_majority_ratio=cur_majority_ratio,
        accepted=accepted,
    )
    return info, src_probs, cur_probs, sample_teacher, combined_prob


def _update_bearing_posterior(bearing: BearingState, combined_prob: torch.Tensor, args) -> None:
    posterior = bearing.posterior
    alpha = float(args.bearing_posterior_momentum)
    bearing.posterior = alpha * posterior + (1.0 - alpha) * combined_prob.cpu()
    bearing.posterior = bearing.posterior.clamp_min(args.epsilon)
    bearing.posterior = bearing.posterior / bearing.posterior.sum()


def _select_records_from_batch(
    inputs_cpu: torch.Tensor,
    labels_cpu: torch.Tensor,
    bearing: BearingState,
    batch_info: BatchPseudoInfo,
    sample_teacher: torch.Tensor,
    args,
    *,
    arrival_step: int,
) -> List[SampleRecord]:
    class_idx = batch_info.batch_label
    label_scores = sample_teacher[:, class_idx]
    teacher_argmax = torch.argmax(sample_teacher, dim=1)
    valid_indices = torch.nonzero(teacher_argmax == class_idx, as_tuple=False).flatten()

    if valid_indices.numel() == 0:
        ordered = torch.argsort(label_scores, descending=True)
    else:
        ordered_subset = torch.argsort(label_scores[valid_indices], descending=True)
        ordered = valid_indices[ordered_subset]

    keep = ordered[: min(args.max_new_per_batch, ordered.numel())]
    records: List[SampleRecord] = []
    for idx in keep.tolist():
        confidence = float(batch_info.batch_confidence * label_scores[idx].item())
        records.append(
            SampleRecord(
                sample=inputs_cpu[idx].to(dtype=torch.float32).contiguous().clone(),
                pseudo_label=class_idx,
                confidence=confidence,
                domain_pos=bearing.domain_pos,
                code=bearing.code,
                gt_label=int(labels_cpu[idx].item()),
                arrival_step=int(arrival_step),
            )
        )
    return records


def _build_optimizer(args, netF, netB) -> optim.Optimizer:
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
    if not param_group:
        raise RuntimeError("No trainable parameters selected. Increase lr_decay1 and/or lr_decay2.")
    optimizer = optim.SGD(param_group)
    return op_copy(optimizer)


def _adapt_on_records(
    records: Sequence[SampleRecord],
    *,
    netF,
    netB,
    netC,
    source_netF,
    source_netB,
    source_netC,
    optimizer: optim.Optimizer,
    scaler,
    device: torch.device,
    args,
    domain_iter_state: Dict[str, int],
    max_iter: int,
) -> None:
    if not records:
        return

    loader = _build_record_loader(
        records,
        transform=args.train_transform,
        batch_size=args.batch_size,
        shuffle=True,
        seed=compose_seed(args.seed, 301, domain_iter_state["train_event"]),
        device=device,
        drop_last=True,
    )
    if len(loader) == 0:
        loader = _build_record_loader(
            records,
            transform=args.train_transform,
            batch_size=min(len(records), args.batch_size),
            shuffle=True,
            seed=compose_seed(args.seed, 302, domain_iter_state["train_event"]),
            device=device,
            drop_last=False,
        )

    netF.train()
    netB.train()
    netC.eval()

    for _epoch in range(args.max_epoch):
        for mini_inputs, pseudo_targets in loader:
            if mini_inputs.size(0) < 2:
                continue
            mini_inputs = _to_device_inputs(mini_inputs, device)
            pseudo_targets = pseudo_targets.to(device=device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if args.use_lr_decay:
                domain_iter_state["iter"] += 1
                lr_scheduler(optimizer, iter_num=domain_iter_state["iter"], max_iter=max_iter)

            with amp_autocast(device, enabled=args.amp, halfp=args.halfp):
                outputs = _forward_logits(mini_inputs, netF, netB, netC)
                total_loss = outputs.new_zeros(())

                ce_loss = F.cross_entropy(outputs, pseudo_targets)
                total_loss = total_loss + args.cls_par * ce_loss

                anchor_loss = outputs.new_zeros(())
                if args.anchor_par > 0:
                    with torch.no_grad():
                        source_outputs = _forward_logits(mini_inputs, source_netF, source_netB, source_netC)
                        source_probs = torch.softmax(source_outputs / args.anchor_temp, dim=1)
                    anchor_loss = F.kl_div(
                        F.log_softmax(outputs / args.anchor_temp, dim=1),
                        source_probs,
                        reduction="batchmean",
                    ) * (args.anchor_temp ** 2)
                    total_loss = total_loss + args.anchor_par * anchor_loss

                entropy_loss = outputs.new_zeros(())
                if args.ent:
                    softmax_out = torch.softmax(outputs, dim=1)
                    entropy_loss = entropy(softmax_out).mean()
                    if args.gent:
                        msoftmax = softmax_out.mean(dim=0)
                        gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + args.epsilon))
                        entropy_loss = entropy_loss - gentropy_loss
                    total_loss = total_loss + args.ent_par * entropy_loss

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if _ACTIVE_PROGRESS_BAR is not None:
                _ACTIVE_PROGRESS_BAR.set_postfix(
                    {
                        "ce": f"{ce_loss.item():.4f}",
                        "anch": f"{anchor_loss.item():.4f}",
                        "loss": f"{total_loss.item():.4f}",
                    }
                )
                _ACTIVE_PROGRESS_BAR.update(1)


def _evaluate_model_on_stream(
    domain: DomainStream,
    netF,
    netB,
    netC,
    device: torch.device,
    args,
    *,
    pred_mode: str | None = None,
) -> float:
    total_correct = 0
    total_samples = 0
    pred_mode = pred_mode or args.eval_pred_mode

    wasF, wasB, wasC = netF.training, netB.training, netC.training
    netF.eval()
    netB.eval()
    netC.eval()
    try:
        with torch.no_grad():
            for bearing in domain.bearings:
                if pred_mode == "bearing":
                    all_preds: List[torch.Tensor] = []
                    all_labels: List[torch.Tensor] = []
                    for start, end in bearing.test_spans:
                        inputs_cpu, labels_cpu = bearing.accessor.load_span(start, end, transform=args.eval_transform)
                        inputs = _to_device_inputs(inputs_cpu, device)
                        logits = _forward_logits(inputs, netF, netB, netC)
                        probs = torch.softmax(logits.float().cpu(), dim=1)
                        all_preds.append(torch.argmax(probs, dim=1))
                        all_labels.append(labels_cpu)
                    if not all_preds:
                        continue
                    stacked_preds = torch.cat(all_preds, dim=0)
                    stacked_labels = torch.cat(all_labels, dim=0)
                    pred_label, _ = _majority_vote(stacked_preds, args.class_num)
                    preds = torch.full_like(stacked_labels, pred_label)
                    total_correct += int((preds == stacked_labels).sum().item())
                    total_samples += int(stacked_labels.numel())
                    continue

                for start, end in bearing.test_spans:
                    inputs_cpu, labels_cpu = bearing.accessor.load_span(start, end, transform=args.eval_transform)
                    inputs = _to_device_inputs(inputs_cpu, device)
                    logits = _forward_logits(inputs, netF, netB, netC)
                    probs = torch.softmax(logits.float().cpu(), dim=1)
                    preds = _preds_from_probs(probs, args.class_num, pred_mode)
                    total_correct += int((preds == labels_cpu).sum().item())
                    total_samples += int(labels_cpu.numel())
    finally:
        if wasF:
            netF.train()
        if wasB:
            netB.train()
        if wasC:
            netC.train()

    return 100.0 * total_correct / max(1, total_samples)


def continual_adaptation(args, device: torch.device) -> None:
    streams = _prepare_domain_streams(args)
    buffer = ReplayBuffer(len(streams), args.class_num, args.class_buffer_size, seed=args.seed, per_bearing_cap=args.buffer_per_bearing_cap)
    est_total_updates = _estimate_total_updates(streams, args)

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
    progress_bar = tqdm(total=est_total_updates, dynamic_ncols=True, desc="Bearing-continual")
    _ACTIVE_PROGRESS_BAR = progress_bar

    adapted_acc_matrix = np.full((len(streams), len(streams)), np.nan, dtype=np.float32)
    source_acc_matrix = np.full((len(streams), len(streams)), np.nan, dtype=np.float32)

    for domain_pos, domain in enumerate(streams):
        optimizer = _build_optimizer(args, netF, netB)
        reset_optimizer_lrs(optimizer)
        scaler = amp_grad_scaler(device, enabled=args.amp, halfp=args.halfp)
        domain_iter_state = {"iter": 0, "train_event": 0}
        max_iter = max(
            1,
            domain.num_train_batches
            * max(1, args.max_epoch)
            * max(1, math.ceil((args.max_new_per_batch + args.replay_per_class * max(1, args.min_update_classes)) / max(1, args.batch_size))),
        )

        feature_lr = args.lr * args.lr_decay1 if args.lr_decay1 > 0 else 0.0
        bottleneck_lr = args.lr * args.lr_decay2 if args.lr_decay2 > 0 else 0.0

        log_and_print(
            args,
            f"\n=== Adapting to {domain.name} ({domain_pos + 1}/{len(streams)}) - "
            f"{len(domain.bearings)} bearings, {domain.num_train_batches} continual batches ===",
        )
        log_and_print(
            args,
            f"[Optim] feature_lr={feature_lr:.2e}, bottleneck_lr={bottleneck_lr:.2e}, "
            f"continual_batch_size={args.continual_batch_size}, mini_batch_size={args.batch_size}, "
            f"replay_per_class={args.replay_per_class}, class_buffer_size={args.class_buffer_size}, "
            f"buffer_per_bearing_cap={args.buffer_per_bearing_cap}, update_only_on_buffer_change={args.update_only_on_buffer_change}, "
            f"teacher_mode={args.teacher_mode}, eval_pred_mode={args.eval_pred_mode}, ablation_pred_mode={args.ablation_pred_mode}",
        )

        if args.ablation:
            source_before = _evaluate_model_on_stream(
                domain,
                source_netF,
                source_netB,
                source_netC,
                device,
                args,
                pred_mode=args.ablation_pred_mode,
            )
            log_and_print(args, f"[Ablation] Source-only on {domain.name}: {source_before:.2f}%")

        pending_records: List[SampleRecord] = []
        pending_changed_batches = 0

        for continual_batch_idx, (bearing, start, end) in enumerate(
            _iter_domain_batches(domain, switch_bearing=args.switch_bearing, seed=compose_seed(args.seed, 101, domain.seq_pos)),
            start=1,
        ):
            inputs_cpu, labels_cpu = bearing.accessor.load_span(start, end, transform=args.eval_transform)
            batch_info, _src_probs, _cur_probs, sample_teacher, combined_prob = _batch_teacher(
                inputs_cpu,
                bearing,
                netF,
                netB,
                netC,
                source_netF,
                source_netB,
                source_netC,
                device,
                args,
            )

            _update_bearing_posterior(bearing, combined_prob, args)

            batch_correct = float(100.0 if batch_info.batch_label == bearing.class_idx else 0.0)
            source_batch_majority_correct = float(100.0 if batch_info.source_majority_label == bearing.class_idx else 0.0)
            current_batch_majority_correct = float(100.0 if batch_info.current_majority_label == bearing.class_idx else 0.0)
            src_sample_acc = float((torch.argmax(_src_probs, dim=1) == labels_cpu).float().mean().item() * 100.0)
            cur_sample_acc = float((torch.argmax(_cur_probs, dim=1) == labels_cpu).float().mean().item() * 100.0)

            should_log_batch = continual_batch_idx == 1 or (
                args.interval_batch and args.interval_batch > 0 and continual_batch_idx % args.interval_batch == 0
            )
            if should_log_batch:
                log_and_print(
                    args,
                    f"[Batch] {domain.name} #{continual_batch_idx}/{domain.num_train_batches} | "
                    f"bearing={bearing.code} gt={bearing.class_idx} pseudo={batch_info.batch_label} "
                    f"batch_acc={batch_correct:.2f}% src_major={batch_info.source_majority_label} "
                    f"src_batch_acc={source_batch_majority_correct:.2f}% src_sample_acc={src_sample_acc:.2f}% "
                    f"cur_major={batch_info.current_majority_label} cur_batch_acc={current_batch_majority_correct:.2f}% "
                    f"cur_sample_acc={cur_sample_acc:.2f}% src_ratio={batch_info.source_majority_ratio:.3f} "
                    f"cur_ratio={batch_info.current_majority_ratio:.3f} conf={batch_info.batch_confidence:.3f} "
                    f"margin={batch_info.batch_margin:.3f} support={batch_info.sample_support_ratio:.3f} "
                    f"accepted={batch_info.accepted}",
                )

            selected_records: List[SampleRecord] = []
            buffer_stats = None
            buffer_changed = False
            if batch_info.accepted:
                selected_records = _select_records_from_batch(
                    inputs_cpu,
                    labels_cpu,
                    bearing,
                    batch_info,
                    sample_teacher,
                    args,
                    arrival_step=continual_batch_idx,
                )
                if selected_records:
                    bearing.accepted_batches += 1
                    buffer_stats = buffer.add_records(domain_pos, selected_records)
                    buffer_changed = (buffer_stats["inserted"] + buffer_stats["replaced"]) > 0
                    if buffer_changed or not args.update_only_on_buffer_change:
                        pending_records.extend(selected_records)
                        pending_changed_batches += 1

            present_classes = set(buffer.classes_present())
            pending_classes = {int(rec.pseudo_label) for rec in pending_records}
            should_update = (
                bool(pending_records)
                and len(present_classes.union(pending_classes)) >= args.min_update_classes
                and pending_changed_batches >= args.update_every_accepted_batches
            )

            if should_update:
                domain_iter_state["train_event"] += 1
                replay_records = buffer.sample_balanced(args.replay_per_class)
                replay_ids = {id(rec) for rec in pending_records}
                replay_records = [rec for rec in replay_records if id(rec) not in replay_ids]
                train_records = list(pending_records) + replay_records
                _adapt_on_records(
                    train_records,
                    netF=netF,
                    netB=netB,
                    netC=netC,
                    source_netF=source_netF,
                    source_netB=source_netB,
                    source_netC=source_netC,
                    optimizer=optimizer,
                    scaler=scaler,
                    device=device,
                    args=args,
                    domain_iter_state=domain_iter_state,
                    max_iter=max_iter,
                )
                pending_records.clear()
                pending_changed_batches = 0

            if selected_records and should_log_batch and buffer_stats is not None:
                log_and_print(
                    args,
                    f"[Buffer] size_before={buffer_stats['before']} size_after={buffer_stats['after']} "
                    f"inserted={buffer_stats['inserted']} replaced={buffer_stats['replaced']} changed={buffer_changed} "
                    f"pending={len(pending_records)} classes_present={sorted(buffer.classes_present())}",
                )

            if args.interval_batch and args.interval_batch > 0 and continual_batch_idx % args.interval_batch == 0:
                online_acc = _evaluate_model_on_stream(domain, netF, netB, netC, device, args, pred_mode=args.eval_pred_mode)
                log_and_print(args, f"[Eval] Interim {domain.name}: adapted={online_acc:.2f}%")

        for eval_idx, eval_stream in enumerate(streams):
            adapted_acc = _evaluate_model_on_stream(eval_stream, netF, netB, netC, device, args, pred_mode=args.eval_pred_mode)
            adapted_acc_matrix[eval_idx, domain_pos] = adapted_acc
            log_and_print(args, f"[Eval] After {domain.name}: adapted on {eval_stream.name} = {adapted_acc:.2f}%")
            if args.ablation:
                source_acc = _evaluate_model_on_stream(
                    eval_stream,
                    source_netF,
                    source_netB,
                    source_netC,
                    device,
                    args,
                    pred_mode=args.ablation_pred_mode,
                )
                source_acc_matrix[eval_idx, domain_pos] = source_acc
                log_and_print(args, f"[Ablation] Source-only on {eval_stream.name} = {source_acc:.2f}%")

        if args.issave:
            suffix = f"{domain_token(domain.name)}_{domain_pos + 1}_{code_split_tag(args.domain_protocol, args.share_codes_across_domains)}"
            torch.save(netF.state_dict(), args.output_dir_seq / f"{args.net}_target_F_{suffix}.pt")
            torch.save(netB.state_dict(), args.output_dir_seq / f"{args.net}_target_B_{suffix}.pt")
            torch.save(netC.state_dict(), args.output_dir_seq / f"{args.net}_target_C_{suffix}.pt")

    progress_bar.close()
    _ACTIVE_PROGRESS_BAR = None

    log_and_print(args, "\nAdapted accuracy matrix (rows=evaluation domain, cols=stage):")
    for row_idx, eval_stream in enumerate(streams):
        values = " ".join(f"{value:.2f}" if not math.isnan(value) else "nan" for value in adapted_acc_matrix[row_idx])
        log_and_print(args, f"{eval_stream.name}: {values}")
    np.save(args.output_dir_seq / f"acc_matrix_adapted_{args.sequence_token}.npy", adapted_acc_matrix)

    if args.ablation:
        log_and_print(args, "\nSource-only ablation matrix (rows=evaluation domain, cols=stage):")
        for row_idx, eval_stream in enumerate(streams):
            values = " ".join(f"{value:.2f}" if not math.isnan(value) else "nan" for value in source_acc_matrix[row_idx])
            log_and_print(args, f"{eval_stream.name}: {values}")
        np.save(args.output_dir_seq / f"acc_matrix_source_{args.sequence_token}.npy", source_acc_matrix)


def print_args(args) -> str:
    s = "==========================================\n"
    skip_keys = {"out_file", "train_transform", "eval_transform", "class_names"}
    for arg, content in vars(args).items():
        if arg in skip_keys:
            continue
        s += f"{arg}:{content}\n"
    return s


def parse_args():
    parser = argparse.ArgumentParser(description="Bearing-batch continual target adaptation")
    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument("--s", type=int, default=0, help="source domain index")
    parser.add_argument("--t", type=int, nargs="+", default=None, help="sequence of target domain indices")
    parser.add_argument("--max_epoch", type=int, default=1, help="epochs per weight-update event")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="mini-batch size used only when updating the weights on replay/current records",
    )
    parser.add_argument(
        "--continual_batch_size",
        type=int,
        default=64,
        help="streaming target batch size; every continual batch is assumed to come from a single bearing",
    )
    parser.add_argument("--worker", type=int, default=2, help="number of dataloader workers")
    parser.add_argument("--dset", type=str, default="fft", choices=["processed", "fft"])
    parser.add_argument("--lr", type=float, default=5e-5, help="learning rate")
    parser.add_argument(
        "--net",
        type=str,
        default="cnn3",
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
    parser.add_argument("--gent", type=str2bool, default=False)
    parser.add_argument("--ent", type=str2bool, default=False)
    parser.add_argument("--cls_par", type=float, default=1.0)
    parser.add_argument("--ent_par", type=float, default=0.05)
    parser.add_argument("--anchor_par", type=float, default=0.2, help="KL anchor weight toward the frozen source model")
    parser.add_argument("--anchor_temp", type=float, default=1.0)
    parser.add_argument("--lr_decay1", type=float, default=0.0, help="relative LR multiplier for netF")
    parser.add_argument("--lr_decay2", type=float, default=1.0, help="relative LR multiplier for netB")
    parser.add_argument("--use_lr_decay", type=str2bool, default=False)
    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--layer", type=str, default="wn", choices=["linear", "wn"])
    parser.add_argument("--classifier", type=str, default="bn", choices=["ori", "bn"])
    parser.add_argument("--output", type=str, default="san_bearing")
    parser.add_argument("--output_src", type=str, default="san_bearing")
    parser.add_argument("--da", type=str, default="uda", choices=["uda"])
    parser.add_argument("--issave", type=str2bool, default=True)

    parser.add_argument(
        "--train_split",
        type=int_or_none,
        default=70,
        help=(
            "percentage of contiguous continual batches per bearing used for adaptation; the remaining future batches "
            "of the same bearing are used for test. Use None to evaluate on all seen batches after the domain."
        ),
    )
    parser.add_argument(
        "--eval_pred_mode",
        type=str,
        default="batch",
        choices=["sample", "batch", "bearing"],
        help=(
            "evaluation prediction granularity: sample = per-window argmax, batch = majority vote inside each continual "
            "batch, bearing = one majority label for all test windows of the same bearing"
        ),
    )
    parser.add_argument(
        "--ablation_pred_mode",
        type=str,
        default="same",
        choices=["same", "sample", "batch", "bearing"],
        help="prediction granularity for the source-only ablation baseline; 'same' reuses --eval_pred_mode",
    )
    parser.add_argument(
        "--batch_majority_pred",
        type=str2bool,
        default=None,
        help="deprecated alias: True -> --eval_pred_mode batch, False -> --eval_pred_mode sample",
    )
    parser.add_argument(
        "--ablation",
        type=str2bool,
        default=True,
        help="if true, also evaluate the naive source-only baseline under --ablation_pred_mode",
    )
    parser.add_argument(
        "--switch_bearing",
        type=str2bool,
        default=True,
        help=(
            "if true, randomly switch bearing from continual batch to continual batch while preserving temporal order "
            "inside each bearing; otherwise finish one random bearing before moving to the next"
        ),
    )
    parser.add_argument(
        "--share_codes_across_domains",
        type=str2bool,
        default=True,
        help=(
            "Only used for per_condition. True = same bearing codes may appear in source and target domains "
            "(legacy setup). False = deterministic 50/50 class-wise split of bearing codes between source and target."
        ),
    )

    parser.add_argument("--class_buffer_size", type=int, default=10, help="max replay samples per class per target domain")
    parser.add_argument("--buffer_per_bearing_cap", type=int, default=2, help="max replay samples kept for the same bearing inside one class/domain bucket")
    parser.add_argument("--replay_per_class", type=int, default=4, help="how many replay samples to draw per class at each update")
    parser.add_argument("--max_new_per_batch", type=int, default=6, help="how many new current-batch samples to keep when a batch is accepted")
    parser.add_argument("--min_update_classes", type=int, default=2, help="start weight updates only when replay+current covers at least this many classes")
    parser.add_argument("--update_every_accepted_batches", type=int, default=1, help="perform a weight update every N buffer-changing accepted continual batches")
    parser.add_argument("--update_only_on_buffer_change", type=str2bool, default=True, help="if true, skip optimizer updates on accepted batches that do not modify the replay buffer")

    parser.add_argument(
        "--teacher_mode",
        type=str,
        default="batch",
        choices=["batch", "batch_with_bearing_prior"],
        help=(
            "how to build the batch pseudo-label teacher: 'batch' uses only the current continual batch, "
            "'batch_with_bearing_prior' also injects the running posterior of the same bearing"
        ),
    )
    parser.add_argument("--source_batch_weight", type=float, default=1.0, help="weight of frozen-source mean log-probabilities in batch pseudo-labelling")
    parser.add_argument("--current_batch_weight", type=float, default=0.5, help="weight of current-model mean log-probabilities in batch pseudo-labelling")
    parser.add_argument("--bearing_prior_weight", type=float, default=0.75, help="weight of the running bearing posterior in batch pseudo-labelling")
    parser.add_argument("--source_sample_weight", type=float, default=1.0, help="source weight in sample-level teacher scores for record selection")
    parser.add_argument("--current_sample_weight", type=float, default=0.5, help="current-model weight in sample-level teacher scores for record selection")
    parser.add_argument("--bearing_posterior_momentum", type=float, default=0.7, help="EMA momentum for the running bearing posterior")
    parser.add_argument("--bearing_warmup_batches", type=int, default=1, help="need at least this many past batches of the same bearing before accepting updates")
    parser.add_argument("--teacher_conf_thresh", type=float, default=0.60)
    parser.add_argument("--teacher_margin_thresh", type=float, default=0.05)
    parser.add_argument("--teacher_support_thresh", type=float, default=0.50)
    parser.add_argument(
        "--require_model_agreement",
        type=str2bool,
        default=False,
        help="if true, accept a batch only when source-majority and current-majority agree with the batch pseudo-label",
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
        default="5cl",
        choices=["3cl", "5cl"],
    )
    parser.add_argument(
        "--interval_batch",
        type=int,
        default=10,
        help="log current-batch diagnostics every N continual batches",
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

    if args.batch_majority_pred is not None:
        args.eval_pred_mode = "batch" if args.batch_majority_pred else "sample"
    if args.ablation_pred_mode == "same":
        args.ablation_pred_mode = args.eval_pred_mode

    args.domain_names = domain_names_for_protocol(args.domain_protocol)
    args.class_num = len(class_names_for_protocol(args.class_protocol))

    args.train_transform, args.eval_transform = build_transforms()
    if args.domain_protocol == "artificial2real":
        args.s = 0
        args.t = [1]
    elif args.t is None:
        args.t = [idx for idx in range(len(args.domain_names)) if idx != args.s]

    if args.s < 0 or args.s >= len(args.domain_names):
        raise ValueError(f"--s must be in [0, {len(args.domain_names) - 1}] for protocol {args.domain_protocol}.")
    if any(idx < 0 or idx >= len(args.domain_names) for idx in args.t):
        raise ValueError(f"--t contains invalid indices for protocol {args.domain_protocol}.")
    if args.domain_protocol == "per_condition" and any(idx == args.s for idx in args.t):
        raise ValueError("For per_condition, target sequence must not include the source domain index.")
    args.target_sequence = args.t

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp and args.halfp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("--halfp bf16 requested, but the current CUDA device does not support bfloat16.")
    if not args.amp:
        args.halfp = None

    base_dir = Path(__file__).resolve().parent
    args.data_root = (base_dir / "../data").resolve()
    args.source_domain = args.domain_names[args.s]
    args.name_src = domain_token(args.source_domain)

    source_output_base = (base_dir / args.output_src).resolve()
    args.output_dir_src = source_output_base / args.da / args.dset / args.name_src

    target_output_base = (base_dir / args.output).resolve()
    sequence_token = args.name_src + "_" + "-".join(domain_token(args.domain_names[idx]) for idx in args.target_sequence)
    args.sequence_token = sequence_token
    args.output_dir_seq = target_output_base / args.da / args.dset / f"continual_bearing_{sequence_token}"
    args.output_dir_seq.mkdir(parents=True, exist_ok=True)

    split_tag = code_split_tag(args.domain_protocol, args.share_codes_across_domains)
    args.savename = f"{args.net}_{args.domain_protocol}_{args.class_protocol}_{split_tag}_cb{args.continual_batch_size}_mb{args.batch_size}"
    if args.train_split is not None:
        args.savename += f"_tr{args.train_split}"
    else:
        args.savename += "_trNone"
    if args.switch_bearing:
        args.savename += "_switch"
    args.savename += f"_tm{args.teacher_mode}"
    args.savename += f"_ev{args.eval_pred_mode}"
    if args.ablation_pred_mode != args.eval_pred_mode:
        args.savename += f"_ab{args.ablation_pred_mode}"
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
