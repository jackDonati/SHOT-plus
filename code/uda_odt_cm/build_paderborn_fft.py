#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import numpy as np


CODE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = CODE_DIR / "data" / "paderborn_bearing" / "processed"
FFT_DIR = CODE_DIR / "data" / "paderborn_bearing" / "fft"
OUTPUT_DTYPE = np.float32


def _iter_npy_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.npy") if p.is_file())


def _fft_windows(time_windows: np.ndarray) -> np.ndarray:
    if time_windows.ndim != 3:
        raise ValueError(f"Expected [K, 1, N], got shape {time_windows.shape}")
    if time_windows.shape[1] != 1:
        raise ValueError(f"Expected channel dimension == 1, got shape {time_windows.shape}")

    # One-sided FFT (non-redundant). For N even, M = N//2 + 1.
    spectrum = np.fft.rfft(time_windows, axis=-1)
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)
    fft_windows = np.stack((magnitude, phase), axis=-1)
    return fft_windows.astype(OUTPUT_DTYPE, copy=False)


def main() -> None:
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {PROCESSED_DIR}")

    input_files = _iter_npy_files(PROCESSED_DIR)
    if not input_files:
        raise FileNotFoundError(f"No .npy files found in: {PROCESSED_DIR}")

    FFT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(input_files)} input files in {PROCESSED_DIR}")
    for idx, input_path in enumerate(input_files, start=1):
        time_windows = np.load(input_path)
        fft_windows = _fft_windows(time_windows)

        rel_path = input_path.relative_to(PROCESSED_DIR)
        output_path = FFT_DIR / rel_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, fft_windows)

        print(
            f"[{idx}/{len(input_files)}] {rel_path.as_posix()} -> {fft_windows.shape} ({fft_windows.dtype})"
        )

    print("Done.")


if __name__ == "__main__":
    main()
