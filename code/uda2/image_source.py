from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from data import create_domain_loaders
from loss import CrossEntropyLabelSmooth, entropy
from network import ResBase, VGGBase, feat_bottleneck, feat_classifier


TRAIN_SPLIT = 0.9
LR_GAMMA = 10.0
LR_POWER = 0.75
MODEL_NAME = ""
TRAIN_AGAIN = False  # <--- added flag to control retraining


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


def cal_acc(loader, netF, netB, netC, flag: bool = False):
    device = next(netF.parameters()).device
    start_test = True
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = netC(netB(netF(inputs)))
            if start_test:
                all_output = outputs.float().cpu()
                all_label = labels.float()
                start_test = False
            else:
                all_output = torch.cat((all_output, outputs.float().cpu()), 0)
                all_label = torch.cat((all_label, labels.float()), 0)

    all_output = torch.softmax(all_output, dim=1)
    _, predict = torch.max(all_output, 1)
    accuracy = torch.sum(torch.squeeze(predict).float() == all_label).item() / float(all_label.size()[0])
    mean_ent = entropy(all_output).mean().item()

    if flag:
        labels_np = all_label.numpy().astype(int)
        preds_np = torch.squeeze(predict).cpu().numpy().astype(int)
        matrix = confusion_matrix(labels_np, preds_np)
        matrix = matrix[np.unique(labels_np).astype(int), :]
        acc = matrix.diagonal() / matrix.sum(axis=1) * 100
        aacc = acc.mean()
        aa = [str(np.round(i, 2)) for i in acc]
        acc = " ".join(aa)
        return aacc, acc
    else:
        return accuracy * 100, mean_ent


def train_source(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = create_domain_loaders(
        data_root=args.data_root,
        dataset_name=args.dset,
        source_domain=args.source_domain,
        target_domain=args.target_domain,
        batch_size=args.batch_size,
        num_workers=args.worker,
        train_ratio=TRAIN_SPLIT,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )

    if len(loaders["source_tr"]) == 0:
        raise RuntimeError("Source training loader is empty.")

    if args.net.startswith("res"):
        netF = ResBase(args.net).to(device)
    elif args.net.startswith("vgg"):
        netF = VGGBase(args.net).to(device)
    else:
        raise ValueError(f"Unsupported backbone {args.net}")

    # netF extracts features, netB adapts them via a bottleneck, netC performs the final classification.
    netB = feat_bottleneck(feature_dim=netF.in_features, bottleneck_dim=args.bottleneck, type=args.classifier).to(device)
    netC = feat_classifier(class_num=args.class_num, bottleneck_dim=args.bottleneck, type=args.layer).to(device)

     #### added
    torch.backends.cudnn.benchmark = True       # <— disabilita tuning lento del 1° batch

    # (B) TF32 su Ampere (RTX 3050): accelera le conv/matmul in FP32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

    # c) channels_last (ottimizza layout memoria per conv2d)
    netF = netF.to(memory_format=torch.channels_last)
    netB = netB.to(memory_format=torch.channels_last)
    netC = netC.to(memory_format=torch.channels_last)

    # (C) Mixed Precision (AMP) + GradScaler
    scaler = torch.amp.GradScaler('cuda',enabled=(torch.cuda.is_available()))
    #### fine added

   
    best_netF = netF.state_dict()
    best_netB = netB.state_dict()
    best_netC = netC.state_dict()

    param_group = []
    learning_rate = args.lr
    for _, param in netF.named_parameters():
        param_group += [{"params": param, "lr": learning_rate * 0.1}]
    for _, param in netB.named_parameters():
        param_group += [{"params": param, "lr": learning_rate}]
    for _, param in netC.named_parameters():
        param_group += [{"params": param, "lr": learning_rate}]

    optimizer = optim.SGD(param_group)
    optimizer = op_copy(optimizer)

    acc_init = 0
    n_batches_per_epoch = len(loaders["source_tr"])
    n_samples = len(loaders["source_tr"].dataset)
    print(f"[Loader] source_tr: {n_samples} samples, batch_size={loaders['source_tr'].batch_size}, "
          f"batches/epoch={n_batches_per_epoch}")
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
        optimizer = lr_scheduler(optimizer, iter_num=iter_num, max_iter=max_iter)

        # sposta input su GPU e imposta il layout channels_last
        inputs_source = inputs_source.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        labels_source = labels_source.to(device, non_blocking=True)

        # forward in mixed precision
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',enabled=(device.type == "cuda")):
            feats = netF(inputs_source)
            feats = netB(feats)
            outputs_source = netC(feats)
            classifier_loss = CrossEntropyLabelSmooth(
                num_classes=args.class_num, epsilon=args.smooth
            )(outputs_source, labels_source)

        # backward + step con GradScaler
        scaler.scale(classifier_loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ###


        cur_epoch = 1 + (iter_num - 1) // n_batches_per_epoch
        cur_batch = 1 + (iter_num - 1) % n_batches_per_epoch
        pbar.set_postfix({
            "epoch": f"{cur_epoch}/{args.max_epoch}",
            "batch": f"{cur_batch}/{n_batches_per_epoch}",
            "loss": f"{classifier_loss.item():.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
        })
        pbar.update(1)

        if iter_num % interval_iter == 0 or iter_num == max_iter:
            netF.eval()
            netB.eval()
            netC.eval()
            if args.dset == "VISDA-C":
                acc_s_te, acc_list = cal_acc(loaders["source_te"], netF, netB, netC, True)
                log_str = "Task: {}, Iter:{}/{}; Accuracy = {:.2f}%".format(
                    args.name_src, iter_num, max_iter, acc_s_te
                ) + "\n" + acc_list
            else:
                acc_s_te, _ = cal_acc(loaders["source_te"], netF, netB, netC, False)
                log_str = "Task: {}, Iter:{}/{}; Accuracy = {:.2f}%".format(
                    args.name_src, iter_num, max_iter, acc_s_te
                )
            args.out_file.write(log_str + "\n")
            args.out_file.flush()
            pbar.write(log_str + "\n")

            if acc_s_te >= acc_init:
                acc_init = acc_s_te
                best_netF = netF.state_dict()
                best_netB = netB.state_dict()
                best_netC = netC.state_dict()

            netF.train()
            netB.train()
            netC.train()

    pbar.close()
    torch.save(best_netF, os.path.join(args.output_dir_src, f"{MODEL_NAME}source_F.pt"))
    torch.save(best_netB, os.path.join(args.output_dir_src, f"{MODEL_NAME}source_B.pt"))
    torch.save(best_netC, os.path.join(args.output_dir_src, f"{MODEL_NAME}source_C.pt"))

    return netF, netB, netC


def test_target(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = create_domain_loaders(
        data_root=args.data_root,
        dataset_name=args.dset,
        source_domain=args.source_domain,
        target_domain=args.target_domain,
        batch_size=args.batch_size,
        num_workers=args.worker,
        train_ratio=TRAIN_SPLIT,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )

    if args.net.startswith("res"):
        netF = ResBase(args.net).to(device)
    elif args.net.startswith("vgg"):
        netF = VGGBase(args.net).to(device)
    else:
        raise ValueError(f"Unsupported backbone {args.net}")
    netB = feat_bottleneck(feature_dim=netF.in_features, bottleneck_dim=args.bottleneck, type=args.classifier).to(device)
    netC = feat_classifier(class_num=args.class_num, bottleneck_dim=args.bottleneck, type=args.layer).to(device)

    netF.load_state_dict(torch.load(os.path.join(args.output_dir_src, f"{MODEL_NAME}source_F.pt"), map_location=device))
    netB.load_state_dict(torch.load(os.path.join(args.output_dir_src, f"{MODEL_NAME}source_B.pt"), map_location=device))
    netC.load_state_dict(torch.load(os.path.join(args.output_dir_src, f"{MODEL_NAME}source_C.pt"), map_location=device))
    netF.eval(); netB.eval(); netC.eval()

    if args.dset == "VISDA-C":
        acc, acc_list = cal_acc(loaders["test"], netF, netB, netC, True)
        log_str = "\nTask: {}, Accuracy = {:.2f}%".format(args.name, acc) + "\n" + acc_list
    else:
        acc, _ = cal_acc(loaders["test"], netF, netB, netC, False)
        log_str = "\nTask: {}, Accuracy = {:.2f}%".format(args.name, acc)
    print(log_str)
    args.out_file.write(log_str + "\n")
    args.out_file.flush()


def print_args(args) -> str:
    s = "==========================================\n"
    skip_keys = {"out_file", "source_domain", "target_domain", "data_root"}
    for arg, content in args.__dict__.items():
        if arg in skip_keys:
            continue
        s += "{}:{}\n".format(arg, content)
    return s


def parse_args():
    parser = argparse.ArgumentParser(description="SHOT++ (Torch 2 refresh)")
    parser.add_argument("--gpu_id", type=str, nargs="?", default="0", help="device id to run")
    parser.add_argument("--s", type=int, default=0, help="source index")
    parser.add_argument("--t", type=int, default=1, help="target index")
    parser.add_argument("--max_epoch", type=int, default=20, help="epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="mini-batch size")
    parser.add_argument("--worker", type=int, default=2, help="number of workers")
    parser.add_argument("--dset", type=str, default="office", choices=["VISDA-C", "office", "office-home"])
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate")
    parser.add_argument("--net", type=str, default="resnet50", help="vgg16, resnet18, resnet34, resnet50, resnet101")
    parser.add_argument("--seed", type=int, default=2020, help="random seed")
    parser.add_argument("--bottleneck", type=int, default=256)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--layer", type=str, default="wn", choices=["linear", "wn"])
    parser.add_argument("--classifier", type=str, default="bn", choices=["ori", "bn"])
    parser.add_argument("--smooth", type=float, default=0.1)
    parser.add_argument("--output", type=str, default="san")
    parser.add_argument("--da", type=str, default="uda", choices=["uda"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    os_env_gpu = ",".join(args.gpu_id.split(",")) if args.gpu_id else ""
    if os_env_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = os_env_gpu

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

    folder = "../data/"
    args.source_domain = domain_names[args.s]
    args.target_domain = domain_names[args.t]

    base_dir = Path(__file__).resolve().parent
    args.data_root = (base_dir / folder).resolve()
    
    args.name_src = args.source_domain[0].upper()
    args.output_dir_src = os.path.join(args.output, args.da, args.dset, args.name_src)
    os.makedirs(args.output_dir_src, exist_ok=True)

    if TRAIN_AGAIN:
        with open(os.path.join(args.output_dir_src, "log.txt"), "w", encoding="utf-8") as log_file:
            args.out_file = log_file
            log_file.write(print_args(args) + "\n")
            log_file.flush()
            train_source(args)

    with open(os.path.join(args.output_dir_src, "log_test.txt"), "w", encoding="utf-8") as test_log:
        args.out_file = test_log
        for i, target_domain in enumerate(domain_names):
            if i == args.s:
                continue
            args.t = i
            args.name = args.name_src + target_domain[0].upper()
            args.target_domain = target_domain
            test_target(args)


if __name__ == "__main__":
    main()
