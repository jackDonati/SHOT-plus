
from __future__ import annotations

import argparse
import math
import os
import random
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
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data import DomainImageDataset, build_transforms, collect_domain_files, create_target_loaders
from loss import entropy
from network import ResBase, VGGBase, feat_bottleneck, feat_classifier
from rotation import rotate_batch_with_labels


LR_GAMMA = 10.0
LR_POWER = 0.75
MODEL_NAME = "ResNet18_"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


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


def _to_device(batch, device: torch.device):
    if len(batch) == 3:
        inputs, labels, indices = batch
        return inputs.to(device, non_blocking=True), labels, indices
    inputs, labels = batch
    return inputs.to(device, non_blocking=True), labels, None


def cal_acc(loader, netF, netB, netC, device: torch.device, flag: bool = False) -> Tuple[float, float]:
    # force eval during test (BN/Dropout in evaluation mode)
    wasF, wasB, wasC = netF.training, netB.training, netC.training
    netF.eval(); netB.eval(); netC.eval()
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
        if wasF: netF.train()
        if wasB: netB.train()
        if wasC: netC.train()

    probabilities = torch.softmax(all_output, dim=1)
    _, predict = torch.max(probabilities, 1)
    accuracy = torch.sum(predict.float() == all_label).item() / float(all_label.size(0))
    mean_ent = entropy(probabilities).mean().item()

    if flag:
        labels_np = all_label.numpy().astype(int)
        preds_np = predict.numpy().astype(int)
        matrix = confusion_matrix(labels_np, preds_np)
        matrix = matrix[np.unique(labels_np), :]
        acc = matrix.diagonal() / matrix.sum(axis=1) * 100
        acc_str = " ".join(str(np.round(v, 2)) for v in acc)
        return accuracy * 100, acc_str
    return accuracy * 100, mean_ent


def cal_acc_rot(loader, netF, netB, netR, device: torch.device) -> float:
    start_test = True
    with torch.no_grad():
        for batch in loader:
            inputs, _, _ = _to_device(batch, device)
            rot_labels = np.random.randint(0, 4, len(inputs))
            rot_inputs = rotate_batch_with_labels(inputs, rot_labels)
            rot_labels_tensor = torch.from_numpy(rot_labels).to(device, non_blocking=True)

            features = netB(netF(inputs))
            rot_features = netB(netF(rot_inputs))
            outputs = netR(torch.cat((features, rot_features), dim=1))

            if start_test:
                all_output = outputs.float().cpu()
                all_label = rot_labels_tensor.float().cpu()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), dim=0)
                all_label = torch.cat((all_label, rot_labels_tensor.float().cpu()), dim=0)

    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(predict.float() == all_label).item() / float(all_label.size(0))
    return accuracy * 100


def train_target_rot(args, target_domain: str, log_name: str, device: torch.device):
    loaders = create_target_loaders(
        data_root=args.data_root,
        dataset_name=args.dset,
        source_domain=args.source_domain,
        target_domain=target_domain,
        batch_size=args.batch_size,
        num_workers=args.worker,
        pin_memory=device.type == "cuda",
    )

    if args.net.startswith("res"):
        netF = ResBase(args.net).to(device)
    elif args.net.startswith("vgg"):
        netF = VGGBase(args.net).to(device)
    else:
        raise ValueError(f"Unsupported backbone {args.net}")

    netB = feat_bottleneck(
        feature_dim=netF.in_features,
        bottleneck_dim=args.bottleneck,
        type=args.classifier,
    ).to(device)
    netR = feat_classifier(
        class_num=4,
        bottleneck_dim=2 * args.bottleneck,
        type="linear",
    ).to(device)

    netF.load_state_dict(torch.load(args.output_dir_src / f"{MODEL_NAME}source_F.pt", map_location=device))
    netB.load_state_dict(torch.load(args.output_dir_src / f"{MODEL_NAME}source_B.pt", map_location=device))
    netF.eval()
    netB.eval()
    for param in netF.parameters():
        param.requires_grad = False
    for param in netB.parameters():
        param.requires_grad = False

    optimizer = optim.SGD(netR.parameters(), lr=args.lr)
    optimizer = op_copy(optimizer)

    max_iter = args.max_epoch * len(loaders["target"])
    interval_iter = max(1, max_iter // 10)
    iter_num = 0
    best_state = None
    best_acc = 0.0

    target_iter = iter(loaders["target"])
    while iter_num < max_iter:
        optimizer.zero_grad()
        try:
            batch = next(target_iter)
        except StopIteration:
            target_iter = iter(loaders["target"])
            batch = next(target_iter)

        inputs, _, _ = _to_device(batch, device)
        if inputs.size(0) == 1:
            continue

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        rot_labels = np.random.randint(0, 4, len(inputs))
        rot_inputs = rotate_batch_with_labels(inputs, rot_labels)
        rot_labels_tensor = torch.from_numpy(rot_labels).to(device=device, dtype=torch.long, non_blocking=True)

        features = netB(netF(inputs))
        rot_features = netB(netF(rot_inputs))
        outputs = netR(torch.cat((features, rot_features), dim=1))

        loss = nn.CrossEntropyLoss()(outputs, rot_labels_tensor)
        loss.backward()
        optimizer.step()

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            netR.eval()
            acc_rot = cal_acc_rot(loaders["target"], netF, netB, netR, device)
            log_str = f"Task: {log_name}, Iter:{iter_num}/{max_iter}; Accuracy = {acc_rot:.2f}%"
            print(log_str + "\n")
            args.out_file.write(log_str + "\n")
            args.out_file.flush()

            if acc_rot > best_acc:
                best_acc = acc_rot
                best_state = netR.state_dict()

            netR.train()

    log_str = f"Best Accuracy = {best_acc:.2f}%"
    print(log_str + "\n")
    args.out_file.write(log_str + "\n")
    args.out_file.flush()

    if best_state is None:
        best_state = netR.state_dict()
    return best_state, best_acc


def int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    value = value.strip()
    if value.lower() == "none":
        return None
    return int(value)


# Deterministic (seeded) split so we can keep a held-out test slice whenever --train_split is provided.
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


# Metadata that travels with each sample as it moves from stream -> replay buffer.
@dataclass(eq=False)
class SampleRecord:
    image: torch.Tensor
    domain_pos: int
    index: int
    gt_label: int
    pseudo_label: int = -1
    softmax: torch.Tensor | None = None
    confidence: float = 0.0


# Fixed info per target domain in the continual sequence (train loader, test loader, counts, ...).
@dataclass
class DomainStream:
    name: str
    original_index: int
    seq_pos: int
    train_dataset: DomainImageDataset
    test_loader: DataLoader
    train_length: int
    num_cont_batches: int


# Replay buffer keeps independent slots per (domain, class) so replacement policies stay encapsulated.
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

    def refresh_softmax(self, records: List[SampleRecord], softmax_list: torch.Tensor) -> None:
        if not records:
            return
        assert softmax_list.size(0) == len(records)
        for record, probs in zip(records, softmax_list):
            record.softmax = probs.detach().cpu()
            record.confidence = float(record.softmax.max().item())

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
            # Highest-confidence, label-agreeing samples get priority (policy described in context.md).
            candidates.sort(key=lambda rec: rec.confidence, reverse=True)
            take: List[SampleRecord] = candidates[: self.class_buffer_size]
            remaining_slots = self.class_buffer_size - len(take)
            if remaining_slots > 0 and current_bucket:
                taken_ids = {id(r) for r in take}
                fill_candidates = [
                    rec for rec in current_bucket if id(rec) not in taken_ids and rec.softmax is not None      
                ]
                fill = self._rng_sample(fill_candidates, remaining_slots)
                take.extend(fill)
            self._storage[bucket_key] = take


def _records_from_batch(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    indices: torch.Tensor,
    domain_pos: int,
) -> List[SampleRecord]:
    records: List[SampleRecord] = []
    inputs_cpu = inputs.detach().cpu()
    for idx in range(inputs_cpu.size(0)):
        tensor = inputs_cpu[idx].contiguous()  # 3D [C,H,W], 
        records.append(
            SampleRecord(
                image=tensor,
                domain_pos=domain_pos,
                index=int(indices[idx]),
                gt_label=int(labels[idx]),
            )
        )
    return records


def _tensor_dataset_from_records(records: List[SampleRecord]) -> TensorDataset:
    images = torch.stack([rec.image for rec in records], dim=0)
    images = images.to(memory_format=torch.channels_last)
    labels = torch.tensor([rec.pseudo_label for rec in records], dtype=torch.long)
    return TensorDataset(images, labels)


def _run_inference(
    records: List[SampleRecord],
    netF,
    netB,
    netC,
    device: torch.device,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    images = torch.stack([rec.image for rec in records], dim=0)  # CPU [N,C,H,W]
    N = images.size(0)
    rem = N % batch_size
    if rem != 0:
        pad = batch_size - rem
        pad_imgs = torch.zeros((pad, *images.shape[1:]), dtype=images.dtype)
        images = torch.cat([images, pad_imgs], dim=0)
    dataset = TensorDataset(images, torch.zeros(images.size(0), dtype=torch.long))
    # fixed_batch
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=True,
                        pin_memory=(device.type == "cuda"))
    feats: List[torch.Tensor] = []
    outputs: List[torch.Tensor] = []

    was_training = netF.training
    netF.eval()
    netB.eval()
    # cuDNN: no benchmark 
    old_bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type=="cuda")):
            for inputs, _ in loader:
                inputs = inputs.to(device=device, non_blocking=True).to(memory_format=torch.channels_last)
                features = netB(netF(inputs))
                logits = netC(features)
                feats.append(features.float().cpu())
                outputs.append(logits.float().cpu())
    finally:
       torch.backends.cudnn.benchmark = old_bench
       if was_training:
           netF.train(); netB.train()
    feats = torch.cat(feats, dim=0)[:N]
    outputs = torch.cat(outputs, dim=0)[:N]
    return feats, outputs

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

    all_fea, all_output = _run_inference(records, netF, netB, netC, device, args.batch_size)
    probabilities = torch.softmax(all_output, dim=1)
    _, predict = torch.max(probabilities, 1)

    if args.distance == "cosine":
        all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1)), dim=1)
        all_fea = F.normalize(all_fea, dim=1)

    all_fea_np = all_fea.float().cpu().numpy()
    aff = probabilities.float().cpu().numpy()
    predict_np = predict.numpy()
    K = aff.shape[1]

    # Same iterative refinement as SHOT: recompute prototypes and snap to closest class twice for stability.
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
    batch_size: int,
) -> None:
    if not records:
        return
    _, logits = _run_inference(records, netF, netB, netC, device, batch_size)
    probs = torch.softmax(logits, dim=1)
    for record, prob in zip(records, probs):
        record.softmax = prob.cpu()
        record.confidence = float(record.softmax.max().item())


def estimate_total_updates(
    domains: Sequence[DomainStream],
    args,
    buffer_capacity: int,
) -> int:
    if not domains:
        return 1
    total_batches = sum(domain.num_cont_batches for domain in domains)
    if total_batches == 0:
        return 1
    replay_guess = args.replay if args.replay is not None else buffer_capacity
    replay_guess = max(0, replay_guess)
    ut_guess = max(1, args.continual_batch_size) + min(replay_guess, buffer_capacity)
    ut_guess = max(ut_guess, args.continual_batch_size)
    mini_batches = max(1, math.ceil(ut_guess / max(1, args.batch_size)))
    return max(1, args.max_epoch * mini_batches * total_batches)


def log_and_print(args, message: str) -> None:
    print(message)
    args.out_file.write(message + "\n")
    args.out_file.flush()


def prepare_domain_streams(
    args,
    device: torch.device,
    domain_names: Sequence[str],
) -> List[DomainStream]:
    train_transform, eval_transform = build_transforms()
    selected_domains = [args.source_domain] + [domain_names[idx] for idx in args.target_sequence]
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=args.data_root,
        dataset_name=args.dset,
        domains=selected_domains,
    )

    streams: List[DomainStream] = []
    for seq_pos, domain_index in enumerate(args.target_sequence):
        domain_name = domain_names[domain_index]
        files = files_by_domain[domain_name]
        train_files, test_files = _split_files(files, args.train_split, seed=args.seed + seq_pos)
        train_dataset = DomainImageDataset(
            train_files,
            class_to_idx,
            transform=train_transform,
            return_index=True,
        )
        test_dataset = DomainImageDataset(
            test_files,
            class_to_idx,
            transform=eval_transform,
            return_index=True,
        )
        # Stream this domain once by iterating over continual batches drawn from its (optional) train split.
        loader_kwargs = {
            "batch_size": args.batch_size,
            "shuffle": False,
            "drop_last": False,
            "num_workers": args.worker,
            "pin_memory": device.type == "cuda",
            "persistent_workers": False,
        }
        if args.worker > 0:
            loader_kwargs["prefetch_factor"] = 1
            loader_kwargs["timeout"] = 60
        test_loader = DataLoader(test_dataset, **loader_kwargs)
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


def continual_adaptation(args, device: torch.device) -> None:
    streams = prepare_domain_streams(args, device, args.domain_names)
    buffer = ReplayBuffer(len(streams), args.class_num, args.class_buffer_size, seed=args.seed)
    est_total_updates = estimate_total_updates(streams, args, buffer.capacity)

    if args.net.startswith("res"):
        netF = ResBase(args.net).to(device)
    elif args.net.startswith("vgg"):
        netF = VGGBase(args.net).to(device)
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

    if args.ssl != 0.0:
        rot_name = f"{args.sequence_token}_rot"
        # ssl is violating CL protocol, skip 
        rot_state, _ = train_target_rot(args, streams[0].name, rot_name, device)
        netR = feat_classifier(
            class_num=4,
            bottleneck_dim=2 * args.bottleneck,
            type="linear",
        ).to(device)
        netR.load_state_dict(rot_state)
    else:
        log_and_print(args, "No rotation loss used.\n")
        netR = None

    netF.load_state_dict(torch.load(args.output_dir_src / f"{MODEL_NAME}source_F.pt", map_location=device))
    netB.load_state_dict(torch.load(args.output_dir_src / f"{MODEL_NAME}source_B.pt", map_location=device))
    netC.load_state_dict(torch.load(args.output_dir_src / f"{MODEL_NAME}source_C.pt", map_location=device))
    netC.eval()
    for param in netC.parameters():
        param.requires_grad = False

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
    if netR is not None:
        for param in netR.parameters():
            param_group.append({"params": param, "lr": args.lr * args.lr_decay2})
        netR.train()

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    progress_bar = tqdm(total=est_total_updates, dynamic_ncols=True, desc="Continual SHOT")
    global_iter = 0
    acc_matrix = np.full((len(streams), len(streams)), np.nan, dtype=np.float32)

    for domain_pos, domain in enumerate(streams):
        log_and_print(
            args,
            f"\n=== Adapting to {domain.name} ({domain_pos + 1}/{len(streams)}) - "
            f"{domain.train_length} samples ===",
        )
        loader_kwargs = {
            "batch_size": args.continual_batch_size,
            "shuffle": True,
            "drop_last": False,
            "num_workers": args.worker,
            "pin_memory": device.type == "cuda",
            "persistent_workers": False,
        }
        if args.worker > 0:
            loader_kwargs["prefetch_factor"] = 1
            loader_kwargs["timeout"] = 60
        loader_kwargs["generator"] = torch.Generator().manual_seed(args.seed + domain.seq_pos)
        train_loader = DataLoader(domain.train_dataset, **loader_kwargs)

        continual_batch_idx = 0
        for batch in train_loader:
            inputs, labels, indices = batch
            if inputs.size(0) == 0:
                continue
            continual_batch_idx += 1
            records_new = _records_from_batch(inputs, labels, indices, domain_pos)
            replay_records = buffer.sample(args.replay)
            union_records = records_new + replay_records
            pseudo_labels = assign_pseudo_labels(union_records, netF, netB, netC, device, args)
            for record, label in zip(union_records, pseudo_labels):
                record.pseudo_label = int(label)

            if args.max_epoch > 0 and union_records:
                train_dataset = _tensor_dataset_from_records(union_records)
                session_loader = DataLoader(
                    train_dataset,
                    batch_size=args.batch_size,
                    shuffle=True,
                    #### dropping last to ensure consistent batchnorm statistics
                    drop_last=True,
                    num_workers=0,
                )
                for epoch in range(args.max_epoch):
                    for mini_idx, (mini_inputs, pseudo_targets) in enumerate(session_loader):
                        if mini_inputs.size(0) < 2:
                            continue
                        mini_inputs = mini_inputs.to(device=device, non_blocking=True).to(memory_format=torch.channels_last)
                        pseudo_targets = pseudo_targets.to(device=device, non_blocking=True)
                        optimizer.zero_grad()
                        global_iter += 1
                        lr_scheduler(optimizer, iter_num=global_iter, max_iter=max(est_total_updates, global_iter))

                        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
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
                            if netR is not None:
                                rot_labels = np.random.randint(0, 4, len(mini_inputs))
                                rot_inputs = rotate_batch_with_labels(mini_inputs, rot_labels)
                                rot_labels_tensor = torch.from_numpy(rot_labels).to(
                                    device=device, dtype=torch.long, non_blocking=True
                                )
                                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                                    with torch.no_grad():
                                        features_detached = netB(netF(mini_inputs)).detach()
                                    rot_features = netB(netF(rot_inputs))
                                    rot_outputs = netR(torch.cat((features_detached, rot_features), dim=1))
                                    rotation_loss = args.ssl * nn.CrossEntropyLoss()(rot_outputs, rot_labels_tensor)
                                    total_loss = total_loss + rotation_loss

                        scaler.scale(total_loss).backward()
                        scaler.step(optimizer)
                        scaler.update()

                        # Keep users informed about domain / continual batch / inner loop progression.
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

            refresh_soft_labels(records_new, netF, netB, netC, device, args.batch_size)
            existing_records = buffer.all_records()
            refresh_soft_labels(existing_records, netF, netB, netC, device, args.batch_size)
            dropped = buffer.drop_inconsistent()
            if dropped > 0:
                log_and_print(args, f"[Buffer] Removed {dropped} inconsistent samples.")
            buffer.update_domain(domain_pos, records_new)

            if args.interval_batch and args.interval_batch > 0:
                if continual_batch_idx % args.interval_batch == 0:
                    acc, _ = cal_acc(domain.test_loader, netF, netB, netC, device, False)
                    log_and_print(
                        args,
                        f"[{domain.name}] Continual batch {continual_batch_idx}/{domain.num_cont_batches} "
                        f"- accuracy {acc:.2f}%",
                    )

        # After finishing the stream, evaluate on every target (past + future) to populate the TxT matrix.
        for eval_idx, eval_stream in enumerate(streams):
            acc, _ = cal_acc(eval_stream.test_loader, netF, netB, netC, device, False)
            acc_matrix[eval_idx, domain_pos] = acc
            log_and_print(
                args,
                f"[Eval] After domain {domain.name}: {eval_stream.name} accuracy {acc:.2f}%",
            )

        if args.issave:
            suffix = f"{domain.name[0].upper()}_{domain_pos + 1}"
            torch.save(netF.state_dict(), args.output_dir_seq / f"{MODEL_NAME}target_F_{suffix}.pt")
            torch.save(netB.state_dict(), args.output_dir_seq / f"{MODEL_NAME}target_B_{suffix}.pt")
            torch.save(netC.state_dict(), args.output_dir_seq / f"{MODEL_NAME}target_C_{suffix}.pt")

    progress_bar.close()
    log_and_print(args, "\nAccuracy matrix (rows=evaluation domain, cols=stage):")
    for row_idx, eval_stream in enumerate(streams):
        values = " ".join(f"{v:.2f}" if not math.isnan(v) else "nan" for v in acc_matrix[row_idx])
        log_and_print(args, f"{eval_stream.name}: {values}")

    np.save(args.output_dir_seq / f"acc_matrix_{args.sequence_token}.npy", acc_matrix)


def print_args(args) -> str:
    s = "==========================================\n"
    skip_keys = {"out_file"}
    for arg, content in vars(args).items():
        if arg in skip_keys:
            continue
        s += f"{arg}:{content}\n"
    return s


def parse_args():
    parser = argparse.ArgumentParser(description="Continual SHOT++ Target Adaptation (Torch 2)")
    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument("--s", type=int, default=3, help="source domain index")
    parser.add_argument(
        "--t",
        type=int,
        nargs="+",
        default=[2,1,0],
        help="sequence of target domain indices (space separated)",
    )
    parser.add_argument("--max_epoch", type=int, default=2, help="epochs per continual batch")
    parser.add_argument("--batch_size", type=int, default=32, help="inner mini batch size")
    parser.add_argument("--worker", type=int, default=2, help="number of dataloader workers")
    parser.add_argument("--dset", type=str, default="office-home", choices=["VISDA-C", "office", "office-home"])
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument("--net", type=str, default="resnet18", help="vgg16, resnet18, resnet50")
    # TODO: attention, the results are not totally reproducible even with a fixed seed due to some non-deterministic operations
    parser.add_argument("--seed", type=int, default=2020, help="random seed")
    parser.add_argument("--gent", type=bool, default=True)
    parser.add_argument("--ent", type=bool, default=True)
    parser.add_argument("--threshold", type=int, default=0)
    parser.add_argument("--cls_par", type=float, default=0.3)
    parser.add_argument("--ent_par", type=float, default=1.0)
    parser.add_argument("--lr_decay1", type=float, default=0.1)
    parser.add_argument("--lr_decay2", type=float, default=1.0)
    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--layer", type=str, default="wn", choices=["linear", "wn"])
    parser.add_argument("--classifier", type=str, default="bn", choices=["ori", "bn"])
    parser.add_argument("--distance", type=str, default="cosine", choices=["euclidean", "cosine"])
    parser.add_argument("--output", type=str, default="san")
    parser.add_argument("--output_src", type=str, default="san")
    parser.add_argument("--da", type=str, default="uda", choices=["uda", "pda"])
    # TODO: ssl still not implemented with CL protocol
    parser.add_argument("--ssl", type=float, default=0.0)
    parser.add_argument("--issave", type=bool, default=True)
    parser.add_argument(
        "--train_split",
        type=int_or_none,
        default=None,
        help="percentage of samples for continual training (e.g., 70 -> 70% train / 30% test)",
    )
    parser.add_argument("--continual_batch_size", type=int, default=128, help="size of each continual batch")
    parser.add_argument(
        "--class_buffer_size",
        type=int,
        default=5,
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
        default=5,
        help="evaluate current domain every N continual batches",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(args.gpu_id.split(","))

    set_seed(args.seed)

    if args.dset == "office-home":
        domain_names = ["Art", "Clipart", "Product", "RealWorld"]
        args.class_num = 65
    elif args.dset == "office":
        domain_names = ["amazon", "dslr", "webcam"]
        args.class_num = 31
    elif args.dset == "VISDA-C":
        domain_names = ["train", "validation"]
        args.class_num = 12
        args.lr = min(args.lr, 1e-3)
    else:
        raise ValueError(f"Unsupported dataset {args.dset}")

    args.domain_names = domain_names
    args.target_sequence = args.t

    if any(idx == args.s for idx in args.target_sequence):
        raise ValueError("Target sequence must not include the source domain index.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    base_dir = Path(__file__).resolve().parent
    data_folder = base_dir / "../data"
    args.data_root = data_folder.resolve()

    args.source_domain = domain_names[args.s]
    args.name_src = args.source_domain[0].upper()
    source_output_base = (base_dir / args.output_src).resolve()
    args.output_dir_src = source_output_base / args.da / args.dset / args.name_src

    target_output_base = (base_dir / args.output).resolve()
    sequence_token = args.source_domain[0].upper() + "".join(
        domain_names[idx][0].upper() for idx in args.target_sequence
    )
    args.sequence_token = sequence_token
    args.output_dir_seq = target_output_base / args.da / args.dset / f"continual_{sequence_token}"
    args.output_dir_seq.mkdir(parents=True, exist_ok=True)

    args.savename = f"par_{args.cls_par}_cb{args.class_buffer_size}_bs{args.continual_batch_size}_epoch{args.max_epoch}"
    if args.ssl > 0:
        args.savename += f"_ssl_{args.ssl}"
    if args.train_split is not None:
        args.savename += f"_tr{args.train_split}"

    log_path = args.output_dir_seq / f"log_{args.savename}.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        args.out_file = log_file
        log_file.write(print_args(args) + "\n")
        log_file.flush()
        continual_adaptation(args, device)


if __name__ == "__main__":
    main()
