import sys
import traceback

import torch
import torch.nn as nn

try:
    from torchinfo import summary
except ImportError as e:
    raise ImportError("torchinfo not installed") from e

from network import BackboneFactory


BACKBONES = [
    # "resnet18",
    # "resnet34",
    #"resnet50",
    # "resnet101",
    # "resnet152",
    # "vgg11",
    # "vgg13",
    # "vgg16",
    # "vgg19",
    # "vgg11bn",
    # "vgg13bn",
    # "vgg16bn",
    # "vgg19bn",
    "mobilevitv2_175",
    #"mobilevitv2_200",
]


def count_params(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def module_param_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters(recurse=False))


def print_module_tree(model: nn.Module, max_depth: int = 8):
    print("\n[MODULE TREE]")
    for name, module in model.named_modules():
        depth = name.count(".")
        if depth > max_depth:
            continue
        indent = "  " * depth
        display_name = name if name else "<root>"
        own_params = module_param_count(module)
        print(f"{indent}{display_name}: {module.__class__.__name__} (own_params={own_params:,})")


def print_leaf_modules(model: nn.Module, limit: int | None = None):
    print("\n[LEAF MODULES]")
    count = 0
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            nparams = sum(p.numel() for p in module.parameters())
            print(f"{name}: {module.__class__.__name__} (params={nparams:,})")
            count += 1
            if limit is not None and count >= limit:
                print(f"... truncated after {limit} leaf modules")
                break


def print_modules_by_type(model: nn.Module, module_type, title: str):
    print(f"\n[{title}]")
    found = False
    for name, module in model.named_modules():
        if isinstance(module, module_type):
            found = True
            shape_bits = []
            if hasattr(module, "in_features"):
                shape_bits.append(f"in={module.in_features}")
            if hasattr(module, "out_features"):
                shape_bits.append(f"out={module.out_features}")
            if hasattr(module, "in_channels"):
                shape_bits.append(f"in_ch={module.in_channels}")
            if hasattr(module, "out_channels"):
                shape_bits.append(f"out_ch={module.out_channels}")
            if hasattr(module, "kernel_size"):
                shape_bits.append(f"k={module.kernel_size}")
            if hasattr(module, "stride"):
                shape_bits.append(f"s={module.stride}")
            extra = ", ".join(shape_bits)
            nparams = sum(p.numel() for p in module.parameters())
            print(f"{name}: {module.__class__.__name__} ({extra}) params={nparams:,}")
    if not found:
        print("None")


def print_modules_by_name_pattern(model: nn.Module, patterns):
    print(f"\n[MODULES MATCHING NAMES: {patterns}]")
    found = False
    patterns = [p.lower() for p in patterns]
    for name, module in model.named_modules():
        low = name.lower()
        if any(p in low for p in patterns):
            found = True
            nparams = sum(p.numel() for p in module.parameters())
            print(f"{name}: {module.__class__.__name__} (params={nparams:,})")
    if not found:
        print("None")


def main():
    device = "cpu"
    input_size = (1, 3, 224, 224)

    print(f"Using device: {device}")
    print(f"Input size for summary: {input_size}")

    for name in BACKBONES:
        print("\n" + "=" * 120)
        print(f"BACKBONE: {name}")
        print("=" * 120)

        try:
            model = BackboneFactory(name).build().to(device)
            model.eval()
            print("\n[CHECK NN.LINEAR]")
            linears = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
            print(f"# nn.Linear: {len(linears)}")
            for n, m in linears:
                print(n, m)

            total_params, trainable_params = count_params(model)
            print(f"in_features: {getattr(model, 'in_features', 'N/A')}")
            print(f"total params: {total_params:,}")
            print(f"trainable params: {trainable_params:,}")

            print("\n[TORCHINFO SUMMARY]")
            summary(
                model,
                input_size=input_size,
                device=device,
                depth=4,   # 4 -> 10
                col_names=("input_size", "output_size", "num_params", "trainable"),
                row_settings=("var_names", "depth"),
                verbose=1,
            )

            print_module_tree(model, max_depth=10)
            print_modules_by_type(model, nn.Linear, "NN.LINEAR")
            print_modules_by_type(model, nn.Conv2d, "NN.CONV2D")
            print_modules_by_type(model, nn.MultiheadAttention, "NN.MULTIHEADATTENTION")
            print_modules_by_name_pattern(model, ["attn", "attention", "mlp", "proj", "qkv", "transformer"])
            print_leaf_modules(model, limit=300)

        except Exception as e:
            print(f"[ERROR] Failed on backbone '{name}': {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()