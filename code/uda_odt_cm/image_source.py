from __future__ import annotations

import argparse
import copy
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from data import (
    DomainImageDataset,
    build_transforms,
    class_names_for_protocol,
    collect_domain_files,
    domain_names_for_protocol,
    domain_token,
)
from loss import CrossEntropyLabelSmooth, entropy
from network import BackboneFactory, feat_bottleneck, feat_classifier


TRAIN_SPLIT = 0.9
LR_GAMMA = 10.0
LR_POWER = 0.75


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
    files: Sequence[Path],
    train_ratio: float,
    seed: int,
) -> Tuple[List[Path], List[Path]]:
    files = list(files)
    if not files:
        return [], []

    train_ratio = float(max(0.01, min(0.99, train_ratio)))
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(len(files), generator=generator).tolist()

    train_size = max(1, int(len(files) * train_ratio))
    train_size = min(train_size, len(files) - 1) if len(files) > 1 else 1
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    if not test_indices:
        test_indices = indices[:1]

    train_files = [files[i] for i in train_indices]
    test_files = [files[i] for i in test_indices]
    return train_files, test_files


def _sorted_class_names(class_to_idx: Dict[str, int]) -> List[str]:
    return [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]


def _build_loader(
    files: Sequence[Path],
    *,
    class_to_idx: Dict[str, int],
    class_protocol: str,
    transform,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    seed: int,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    dataset = DomainImageDataset(
        files,
        class_to_idx,
        transform=transform,
        return_index=False,
        class_protocol=class_protocol,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        generator=torch.Generator().manual_seed(seed),
    )


def _prepare_source_loaders(args, device: torch.device) -> Dict[str, DataLoader]:
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=args.data_root,
        dataset_name=args.dset,
        domains=[args.source_domain],
        domain_protocol=args.domain_protocol,
        class_protocol=args.class_protocol,
        source_domain=args.source_domain,
    )
    args.class_names = _sorted_class_names(class_to_idx)

    source_files = files_by_domain[args.source_domain]
    source_tr_files, source_te_files = _split_files(source_files, TRAIN_SPLIT, seed=args.seed)
    loader_workers = 0 if args.deterministic else args.worker

    loaders = {
        "source_tr": _build_loader(
            source_tr_files,
            class_to_idx=class_to_idx,
            class_protocol=args.class_protocol,
            transform=args.train_transform,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            seed=compose_seed(args.seed, 11),
            device=device,
            num_workers=loader_workers,
        ),
        "source_te": _build_loader(
            source_te_files,
            class_to_idx=class_to_idx,
            class_protocol=args.class_protocol,
            transform=args.eval_transform,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            seed=compose_seed(args.seed, 12),
            device=device,
            num_workers=loader_workers,
        ),
    }
    return loaders


def _prepare_target_loader(args, device: torch.device, target_domain: str) -> DataLoader:
    domains = [args.source_domain] if target_domain == args.source_domain else [args.source_domain, target_domain]
    class_to_idx, files_by_domain = collect_domain_files(
        data_root=args.data_root,
        dataset_name=args.dset,
        domains=domains,
        domain_protocol=args.domain_protocol,
        class_protocol=args.class_protocol,
        source_domain=args.source_domain,
    )

    class_names = _sorted_class_names(class_to_idx)
    if getattr(args, "class_names", None) is None:
        args.class_names = class_names

    loader_workers = 0 if args.deterministic else args.worker
    return _build_loader(
        files_by_domain[target_domain],
        class_to_idx=class_to_idx,
        class_protocol=args.class_protocol,
        transform=args.eval_transform,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        seed=compose_seed(args.seed, 21, len(files_by_domain[target_domain])),
        device=device,
        num_workers=loader_workers,
    )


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
):
    wasF, wasB, wasC = netF.training, netB.training, netC.training
    netF.eval()
    netB.eval()
    netC.eval()
    start_test = True

    try:
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = (
                    inputs.to(device=device, dtype=torch.float32, non_blocking=True)
                    .to(memory_format=torch.channels_last)
                )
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

    all_output = torch.softmax(all_output, dim=1)
    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size(0))
    mean_ent = entropy(all_output).mean().item()

    if flag:
        return _format_visda_per_class(all_label, torch.squeeze(predict).cpu(), class_names)
    return accuracy * 100, mean_ent


def _build_backbone(net_name: str):
    return BackboneFactory(net_name).build()


def _build_log_stem(args) -> str:
    stem = f"{args.net}_mb{args.batch_size}"
    if args.deterministic:
        stem += "_det"
    if args.amp:
        stem += "_amp"
    if args.halfp is not None:
        stem += f"_{args.halfp}"
    return stem


def train_source(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = _prepare_source_loaders(args, device)

    if len(loaders["source_tr"]) == 0:
        raise RuntimeError("Source training loader is empty.")

    netF = _build_backbone(args.net).to(device)
    netB = feat_bottleneck(feature_dim=netF.in_features, bottleneck_dim=args.bottleneck, type=args.classifier).to(device)
    netC = feat_classifier(class_num=args.class_num, bottleneck_dim=args.bottleneck, type=args.layer).to(device)

    netF = netF.to(memory_format=torch.channels_last)
    netB = netB.to(memory_format=torch.channels_last)
    scaler = amp_grad_scaler(device, enabled=args.amp, halfp=args.halfp)

    ckpt_f = args.output_dir_src / f"{args.net}_source_F.pt"
    ckpt_b = args.output_dir_src / f"{args.net}_source_B.pt"
    ckpt_c = args.output_dir_src / f"{args.net}_source_C.pt"
    if args.start_from_ckp:
        if ckpt_f.exists() and ckpt_b.exists() and ckpt_c.exists():
            netF.load_state_dict(torch.load(ckpt_f, map_location=device))
            netB.load_state_dict(torch.load(ckpt_b, map_location=device))
            netC.load_state_dict(torch.load(ckpt_c, map_location=device))
            print(f"[Checkpoint] Loaded source model weights from {args.output_dir_src}")
        else:
            print("[Checkpoint] start_from_ckp=True but one or more checkpoint files are missing. Training from scratch.")

    best_netF = copy.deepcopy(netF.state_dict())
    best_netB = copy.deepcopy(netB.state_dict())
    best_netC = copy.deepcopy(netC.state_dict())

    param_group = []
    learning_rate = args.lr
    for param in netF.parameters():
        param_group.append({"params": param, "lr": learning_rate * 0.1})
    for param in netB.parameters():
        param_group.append({"params": param, "lr": learning_rate})
    for param in netC.parameters():
        param_group.append({"params": param, "lr": learning_rate})

    optimizer = op_copy(optim.SGD(param_group))

    acc_init = 0.0
    n_batches_per_epoch = len(loaders["source_tr"])
    n_samples = len(loaders["source_tr"].dataset)
    print(
        f"[Loader] source_tr: {n_samples} samples, batch_size={loaders['source_tr'].batch_size}, "
        f"batches/epoch={n_batches_per_epoch}"
    )
    max_iter = args.max_epoch * n_batches_per_epoch

    interval_iter = max(1, max_iter // 10)
    iter_num = 0

    netF.train()
    netB.train()
    netC.train()

    iter_source = iter(loaders["source_tr"])
    pbar = tqdm(total=max_iter, dynamic_ncols=True, desc=f"Train {args.name_src}")
    while iter_num < max_iter:
        try:
            inputs_source, labels_source = next(iter_source)
        except StopIteration:
            iter_source = iter(loaders["source_tr"])
            inputs_source, labels_source = next(iter_source)

        if inputs_source.size(0) == 1:
            continue

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        inputs_source = (
            inputs_source.to(device=device, dtype=torch.float32, non_blocking=True)
            .to(memory_format=torch.channels_last)
        )
        labels_source = labels_source.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp_autocast(device, enabled=args.amp, halfp=args.halfp):
            feats = netF(inputs_source)
            feats = netB(feats)
            outputs_source = netC(feats)
            classifier_loss = CrossEntropyLabelSmooth(
                num_classes=args.class_num,
                epsilon=args.smooth,
            )(outputs_source, labels_source)

        scaler.scale(classifier_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        cur_epoch = 1 + (iter_num - 1) // n_batches_per_epoch
        cur_batch = 1 + (iter_num - 1) % n_batches_per_epoch
        pbar.set_postfix(
            {
                "epoch": f"{cur_epoch}/{args.max_epoch}",
                "batch": f"{cur_batch}/{n_batches_per_epoch}",
                "loss": f"{classifier_loss.item():.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            }
        )
        pbar.update(1)

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            acc_s_te, _ = cal_acc(loaders["source_te"], netF, netB, netC, device, False)
            log_str = "Task: {}, Iter:{}/{}; Accuracy = {:.2f}%".format(
                args.name_src,
                iter_num,
                max_iter,
                acc_s_te,
            )
            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            pbar.write(log_str + "\n")

            if acc_s_te >= acc_init:
                acc_init = acc_s_te
                best_netF = copy.deepcopy(netF.state_dict())
                best_netB = copy.deepcopy(netB.state_dict())
                best_netC = copy.deepcopy(netC.state_dict())
                torch.save(best_netF, args.output_dir_src / f"{args.net}_source_F.pt")
                torch.save(best_netB, args.output_dir_src / f"{args.net}_source_B.pt")
                torch.save(best_netC, args.output_dir_src / f"{args.net}_source_C.pt")

    pbar.close()
    
    return netF, netB, netC


def test_target(args, target_domain: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = _prepare_target_loader(args, device, target_domain)

    netF = _build_backbone(args.net).to(device)
    netB = feat_bottleneck(feature_dim=netF.in_features, bottleneck_dim=args.bottleneck, type=args.classifier).to(device)
    netC = feat_classifier(class_num=args.class_num, bottleneck_dim=args.bottleneck, type=args.layer).to(device)

    netF = netF.to(memory_format=torch.channels_last)
    netB = netB.to(memory_format=torch.channels_last)

    netF.load_state_dict(torch.load(args.output_dir_src / f"{args.net}_source_F.pt", map_location=device))
    netB.load_state_dict(torch.load(args.output_dir_src / f"{args.net}_source_B.pt", map_location=device))
    netC.load_state_dict(torch.load(args.output_dir_src / f"{args.net}_source_C.pt", map_location=device))
    netF.eval()
    netB.eval()
    netC.eval()

    name = f"{args.name_src}_{domain_token(target_domain)}"
    acc, _ = cal_acc(loader, netF, netB, netC, device, False)
    log_str = "\nTask: {}, Accuracy = {:.2f}%".format(name, acc)
    print(log_str)
    args.out_file.write(log_str + "\n")
    args.out_file.flush()


def print_args(args) -> str:
    s = "==========================================\n"
    skip_keys = {"out_file", "source_domain", "data_root", "train_transform", "eval_transform", "class_names"}
    for arg, content in args.__dict__.items():
        if arg in skip_keys:
            continue
        s += f"{arg}:{content}\n"
    return s


def parse_args():
    parser = argparse.ArgumentParser(description="SHOT++ source training (Torch 2 refresh)")
    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument("--s", type=int, default=0, help="source index")
    parser.add_argument("--t", type=int, nargs="+", default=None, help="optional target sequence/domain indices")
    parser.add_argument("--max_epoch", type=int, default=10, help="epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="mini-batch size")
    parser.add_argument("--worker", type=int, default=2, help="number of workers")
    parser.add_argument("--dset", type=str, default="processed", choices=["processed", "fft"])
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument(
        "--net",
        type=str,
        default="vgg6",
        help="custom backbones (default: vgg6)",
    )
    parser.add_argument("--seed", type=int, default=2020, help="random seed")
    parser.add_argument("--deterministic", type=str2bool, default=True, help="enable deterministic execution")
    parser.add_argument("--amp", type=str2bool, default=True, help="enable mixed precision")
    parser.add_argument(
        "--halfp",
        type=half_precision_or_none,
        default=None,
        help='autocast dtype override: None, "fp16", or "bf16"',
    )
    parser.add_argument("--train_again", type=str2bool, default=True, help="retrain the source model before testing")
    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--layer", type=str, default="wn", choices=["linear", "wn"])
    parser.add_argument("--classifier", type=str, default="bn", choices=["ori", "bn"])
    parser.add_argument("--smooth", type=float, default=0.1)
    parser.add_argument("--output", type=str, default="san")
    parser.add_argument("--da", type=str, default="uda", choices=["uda"])
    parser.add_argument("--start_from_ckp", type=str2bool, default=False, help="start source training from saved best checkpoint")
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp and args.halfp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("--halfp bf16 requested, but the current CUDA device does not support bfloat16.")
    if not args.amp:
        args.halfp = None

    args.train_transform, args.eval_transform = build_transforms()

    base_dir = Path(__file__).resolve().parent
    args.data_root = (base_dir / "../data").resolve()

    if args.domain_protocol == "artificial2real":
        args.s = 0
    if args.s < 0 or args.s >= len(domain_names):
        raise ValueError(f"--s must be in [0, {len(domain_names) - 1}] for protocol {args.domain_protocol}.")

    args.source_domain = domain_names[args.s]
    args.name_src = domain_token(args.source_domain)
    args.output_dir_src = (base_dir / args.output / args.da / args.dset / args.name_src).resolve()
    args.output_dir_src.mkdir(parents=True, exist_ok=True)

    args.log_stem = _build_log_stem(args)

    if args.train_again:
        with (args.output_dir_src / f"log_{args.log_stem}.txt").open("w", encoding="utf-8") as log_file:
            args.out_file = log_file
            log_file.write(print_args(args) + "\n")
            log_file.flush()
            train_source(args)

    with (args.output_dir_src / f"log_test_{args.log_stem}.txt").open("w", encoding="utf-8") as test_log:
        args.out_file = test_log
        if args.domain_protocol == "artificial2real":
            test_domains = ["real"]
        elif args.t is not None and len(args.t) > 0:
            test_domains = [domain_names[idx] for idx in args.t if 0 <= idx < len(domain_names)]
            if args.domain_protocol == "per_condition":
                test_domains = [d for d in test_domains if d != args.source_domain]
        else:
            test_domains = [domain for domain in domain_names if domain != args.source_domain]

        for target_domain in test_domains:
            test_target(args, target_domain)


if __name__ == "__main__":
    main()
