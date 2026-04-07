import traceback
import sys

import torch

try:
    from torchinfo import summary
except ImportError as e:
    raise ImportError("torchinfo not installed") from e

from network import BackboneFactory


BACKBONES = [
    "vgg6",
    "cnn1",
    "cnn2",
]

INPUT_SPECS = [
    ("processed", (1, 1, 1, 2048)),
    ("fft", (1, 2, 1, 1025)),
]


def count_params(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        sanitized = text.encode("ascii", errors="replace").decode("ascii")
        print(sanitized)


def run_torchinfo(model: torch.nn.Module, input_size, device: str) -> None:
    report = summary(
        model,
        input_size=input_size,
        device=device,
        depth=4,
        col_names=("input_size", "output_size", "num_params", "trainable"),
        row_settings=("var_names", "depth"),
        verbose=0,
    )
    safe_print(str(report))


def main():
    device = "cpu"
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    print(f"Using device: {device}")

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

            for spec_name, input_size in INPUT_SPECS:
                print(f"\n[torchinfo] input spec: {spec_name} -> {input_size}")
                run_torchinfo(model, input_size, device)

        except Exception as e:
            print(f"[ERROR] Failed on backbone '{name}': {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
