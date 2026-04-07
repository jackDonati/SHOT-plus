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


def _to_canonical_time_windows(time_windows: np.ndarray) -> np.ndarray:
    """Convert legacy layouts to [K, C=1, H=1, W=T]."""
    arr = np.asarray(time_windows)
    if arr.ndim == 2:
        # [K, T] -> [K, 1, 1, T]
        arr = arr[:, np.newaxis, np.newaxis, :]
    elif arr.ndim == 3:
        # Legacy [K, 1, T] -> [K, 1, 1, T]
        if arr.shape[1] == 1:
            arr = arr[:, :, np.newaxis, :]
        # Legacy channel-last [K, 1, T, 1] sliced once by mistake should not happen here,
        # but keep explicit validation for clarity.
        else:
            raise ValueError(f"Expected [K, 1, T] for 3D input, got shape {arr.shape}")
    elif arr.ndim == 4:
        # Already canonical [K, 1, 1, T]
        if arr.shape[1] == 1 and arr.shape[2] == 1:
            pass
        # Channel-last [K, 1, T, 1] -> [K, 1, 1, T]
        elif arr.shape[1] == 1 and arr.shape[3] == 1:
            arr = arr.transpose(0, 1, 3, 2)
        else:
            raise ValueError(f"Unsupported 4D time-window shape {arr.shape}")
    else:
        raise ValueError(f"Unsupported time-window shape {arr.shape}")

    if arr.shape[1] != 1 or arr.shape[2] != 1:
        raise ValueError(f"Expected canonical [K, 1, 1, T], got shape {arr.shape}")
    return np.ascontiguousarray(arr)


def _fft_windows(time_windows: np.ndarray) -> np.ndarray:
    canonical = _to_canonical_time_windows(time_windows)
    signal = canonical[:, 0, 0, :]  # [K, T]

    # One-sided FFT (non-redundant). For T even, M = T//2 + 1.
    spectrum = np.fft.rfft(signal, axis=-1)
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)
    # PyTorch-friendly Conv2d layout: [K, C=2 (mag/phase), H=1, W=T_fft]
    fft_windows = np.stack((magnitude, phase), axis=1)[:, :, np.newaxis, :]
    return np.ascontiguousarray(fft_windows.astype(OUTPUT_DTYPE, copy=False))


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
