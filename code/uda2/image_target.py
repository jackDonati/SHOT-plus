from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from data import create_target_loaders
from loss import entropy
from network import ResBase, VGGBase, feat_bottleneck, feat_classifier
from rotation import rotate_batch_with_labels


LR_GAMMA = 10.0
LR_POWER = 0.75
MODEL_NAME = ""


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
    start_test = True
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
        _ = acc.mean()  # kept for parity with legacy code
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


def train_target_rot(args, device: torch.device):
    loaders = create_target_loaders(
        data_root=args.data_root,
        dataset_name=args.dset,
        source_domain=args.source_domain,
        target_domain=args.target_domain,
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
            log_str = f"Task: {args.name}, Iter:{iter_num}/{max_iter}; Accuracy = {acc_rot:.2f}%"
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


def train_target(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    loaders = create_target_loaders(
        data_root=args.data_root,
        dataset_name=args.dset,
        source_domain=args.source_domain,
        target_domain=args.target_domain,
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

    # netF extracts deep features, netB projects them through a task-specific bottleneck,
    # and netC performs the final classification on top of those features.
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

    # SPEED: layout canali per conv2d
    netF = netF.to(memory_format=torch.channels_last)
    netB = netB.to(memory_format=torch.channels_last)

    if args.ssl != 0.0:
        # la netR viene addestrata per riconoscere la rotazione sul target domain congelando il backbone,
        # questo viene fatto prima dell'adattamento vero e proprio,
        # poi quando faccio adattamento viene ancora aggiornata insieme a netF e netB
        netR_state, _ = train_target_rot(args, device)
        netR = feat_classifier(
            class_num=4,
            bottleneck_dim=2 * args.bottleneck,
            type="linear",
        ).to(device)
        netR.load_state_dict(netR_state)
    else:
        print("No rotation loss used.\n")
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
    # SPEED: Mixed Precision (AMP)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    n_batches_per_epoch = len(loaders["target"])
    max_iter = args.max_epoch * n_batches_per_epoch
    # ogni interval_iter iterazioni faccio il test
    interval_iter = max(1, max_iter // max(1, args.interval))
    iter_num = 0

    target_iter = iter(loaders["target"])
    mem_label = None
    pbar = tqdm(total=max_iter, dynamic_ncols=True, desc=f"Adapt {args.name}")

    while iter_num < max_iter:
        optimizer.zero_grad()
        try:
            batch = next(target_iter)
        except StopIteration:
            target_iter = iter(loaders["target"])
            batch = next(target_iter)

        inputs, _, tar_idx = _to_device(batch, device)
        inputs = inputs.to(memory_format=torch.channels_last)
        tar_idx = torch.as_tensor(tar_idx, device=device, dtype=torch.long)
        if inputs.size(0) == 1:
            continue

        # se max_epoch è uguale interval_iter allora riassegni i label ad ogni epoca
        if iter_num % interval_iter == 0 and args.cls_par > 0:
            netF.eval()
            netB.eval()
            mem_label = obtain_label(loaders["target_te"], netF, netB, netC, device, args)
            mem_label = torch.from_numpy(mem_label).to(device=device, dtype=torch.long, non_blocking=True)
            netF.train()
            netB.train()

        iter_num += 1
        lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            features = netB(netF(inputs))
            outputs = netC(features)

        total_loss = torch.zeros(1, device=device, dtype=outputs.dtype)
        if args.cls_par > 0 and mem_label is not None:
            pred = mem_label.index_select(0, tar_idx)
            ce = nn.CrossEntropyLoss()(outputs, pred) * args.cls_par
            # With VISDA-C, warm-up the classifier loss
            if iter_num < interval_iter and args.dset == "VISDA-C":
                ce = ce * 0.0
            total_loss = total_loss + ce
        # altrimenti total_loss resta 0

        if args.ent:
            softmax_out = torch.softmax(outputs, dim=1)
            entropy_loss = entropy(softmax_out).mean()
            if args.gent:
                msoftmax = softmax_out.mean(dim=0)
                gentropy_loss = torch.sum(-msoftmax * torch.log(msoftmax + args.epsilon))
                entropy_loss -= gentropy_loss
            total_loss = total_loss + args.ent_par * entropy_loss

        # SSL (rotazione) opzionale
        if netR is not None:
            rot_labels = np.random.randint(0, 4, len(inputs))
            rot_inputs = rotate_batch_with_labels(inputs, rot_labels)
            rot_labels_tensor = torch.from_numpy(rot_labels).to(device=device, dtype=torch.long, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                with torch.no_grad():
                    features_detached = netB(netF(inputs)).detach()
                rot_features = netB(netF(rot_inputs))
                rot_outputs = netR(torch.cat((features_detached, rot_features), dim=1))
                rotation_loss = args.ssl * nn.CrossEntropyLoss()(rot_outputs, rot_labels_tensor)
                total_loss = total_loss + rotation_loss

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # --- tqdm: aggiorna la progress bar per ogni iterazione
        cur_epoch = 1 + (iter_num - 1) // n_batches_per_epoch
        cur_batch = 1 + (iter_num - 1) % n_batches_per_epoch
        pbar.set_postfix({
            "epoch": f"{cur_epoch}/{args.max_epoch}",
            "batch": f"{cur_batch}/{n_batches_per_epoch}",
            "loss": f"{total_loss.item():.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
        })
        pbar.update(1)

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            netF.eval()
            netB.eval()
            if args.dset == "VISDA-C":
                acc, acc_list = cal_acc(loaders["test"], netF, netB, netC, device, True)
                log_str = f"\nTask: {args.name}, Iter:{iter_num}/{max_iter}; Accuracy = {acc:.2f}%\n{acc_list}"
            else:
                acc, _ = cal_acc(loaders["test"], netF, netB, netC, device, False)
                log_str = f"\nTask: {args.name}, Iter:{iter_num}/{max_iter}; Accuracy = {acc:.2f}%"
            print(log_str + "\n")
            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            pbar.write(log_str + "\n")
            netF.train()
            netB.train()
            if netR is not None:
                netR.train()

    if args.issave:
        torch.save(netF.state_dict(), args.output_dir / f"{MODEL_NAME}target_F_{args.savename}.pt")
        torch.save(netB.state_dict(), args.output_dir / f"{MODEL_NAME}target_B_{args.savename}.pt")
        torch.save(netC.state_dict(), args.output_dir / f"{MODEL_NAME}target_C_{args.savename}.pt")

    pbar.close()
    return netF, netB, netC


def obtain_label(loader, netF, netB, netC, device: torch.device, args) -> np.ndarray:
    start_test = True
    with torch.no_grad():
        for batch in loader:
            inputs, labels, _ = _to_device(batch, device)
            features = netB(netF(inputs))
            outputs = netC(features)
            if start_test:
                all_fea = features.float().cpu()
                all_output = outputs.float().cpu()
                all_label = labels.float()
                start_test = False
            else:
                all_fea = torch.cat((all_fea, features.float().cpu()), dim=0)
                all_output = torch.cat((all_output, outputs.float().cpu()), dim=0)
                all_label = torch.cat((all_label, labels.float()), dim=0)

    probabilities = torch.softmax(all_output, dim=1)
    ent = torch.sum(-probabilities * torch.log(probabilities + args.epsilon), dim=1)
    _unknown_weight = 1 - ent / np.log(args.class_num)
    _, predict = torch.max(probabilities, 1)

    accuracy = torch.sum(predict.float() == all_label).item() / float(all_label.size(0))

    if args.distance == "cosine":
        all_fea = torch.cat((all_fea, torch.ones(all_fea.size(0), 1)), dim=1)
        all_fea = F.normalize(all_fea, dim=1)

    all_fea_np = all_fea.float().cpu().numpy()
    aff = probabilities.float().cpu().numpy()
    all_label_np = all_label.float().cpu().numpy()

    K = aff.shape[1]
    for _ in range(2):
        initc = aff.transpose().dot(all_fea_np)
        initc = initc / (1e-8 + aff.sum(axis=0)[:, None])
        cls_count = np.eye(K)[predict.numpy()].sum(axis=0)
        labelset = np.where(cls_count > args.threshold)[0]

        dd = cdist(all_fea_np, initc[labelset], args.distance)
        pred_label = dd.argmin(axis=1)
        predict = torch.from_numpy(labelset[pred_label])
        aff = np.eye(K)[predict.numpy()]

    acc = np.sum(predict.numpy() == all_label_np) / len(all_fea_np)
    log_str = f"\nAccuracy = {accuracy * 100:.2f}% -> {acc * 100:.2f}%"
    print(log_str + "\n")
    args.out_file.write(log_str + "\n")
    args.out_file.flush()

    return predict.numpy().astype(np.int64)


def print_args(args) -> str:
    s = "==========================================\n"
    skip_keys = {"out_file", "data_root"}
    for arg, content in vars(args).items():
        if arg in skip_keys:
            continue
        s += f"{arg}:{content}\n"
    return s


def parse_args():
    parser = argparse.ArgumentParser(description="SHOT++ Target Adaptation (Torch 2)")
    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument("--s", type=int, default=0, help="source")
    parser.add_argument("--t", type=int, default=1, help="target")
    parser.add_argument("--max_epoch", type=int, default=10, help="max iterations")
    # faccio il test dutante l'adattamento --interval volte
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64, help="batch_size")
    parser.add_argument("--worker", type=int, default=2, help="number of workers")
    parser.add_argument("--dset", type=str, default="office", choices=["VISDA-C", "office", "office-home"])
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument("--net", type=str, default="resnet50", help="vgg16, resnet18, resnet50")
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
    parser.add_argument("--ssl", type=float, default=0.0)
    parser.add_argument("--issave", type=bool, default=True)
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

    base_dir = Path(__file__).resolve().parent
    data_folder = base_dir / "../data"
    args.data_root = data_folder.resolve()

    args.source_domain = domain_names[args.s]
    args.name_src = args.source_domain[0].upper()
    source_output_base = (base_dir / args.output_src).resolve()
    args.output_dir_src = source_output_base / args.da / args.dset / args.name_src

    target_output_base = (base_dir / args.output).resolve()

    for idx, target_domain in enumerate(domain_names):
        if idx == args.s:
            continue
        args.t = idx
        args.target_domain = target_domain
        args.name = args.name_src + target_domain[0].upper()
        args.output_dir = target_output_base / args.da / args.dset / args.name
        args.output_dir.mkdir(parents=True, exist_ok=True)

        args.savename = f"par_{args.cls_par}"
        if args.ssl > 0:
            args.savename += f"_ssl_{args.ssl}"

        log_path = args.output_dir / f"log_{args.savename}.txt"
        with log_path.open("w", encoding="utf-8") as log_file:
            args.out_file = log_file
            log_file.write(print_args(args) + "\n")
            log_file.flush()
            train_target(args)


if __name__ == "__main__":
    main()
