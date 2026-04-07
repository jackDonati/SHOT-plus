import sys
import traceback

import torch

try:
    from torchinfo import summary
except ImportError as e:
    raise ImportError(
        "torchinfo not installed"
    ) from e

from network import BackboneFactory


BACKBONES = [
    #"resnet18",
    #"resnet34",
    #"resnet50",
    "resnet101",
    #"resnet152",
    #"vgg11",
    # "vgg13",
    # "vgg16",
    # "vgg19",
    # "vgg11bn",
    # "vgg13bn",
    # "vgg16bn",
    # "vgg19bn",
    #"mobilevitv2_175",
    #"mobilevitv2_200",
]


def count_params(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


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

            total_params, trainable_params = count_params(model)
            print(f"in_features: {getattr(model, 'in_features', 'N/A')}")
            print(f"total params: {total_params:,}")
            print(f"trainable params: {trainable_params:,}")

            summary(
                model,
                input_size=input_size,
                device=device,
                depth=4,
                col_names=("input_size", "output_size", "num_params", "trainable"),
                row_settings=("var_names", "depth"),
                verbose=1,
            )

        except Exception as e:
            print(f"[ERROR] Failed on backbone '{name}': {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()