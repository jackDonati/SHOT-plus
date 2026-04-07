#!/usr/bin/env python3
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat


# =========================
# Hard-coded hyperparameters
# =========================
WINDOW_SIZE = 16384  # N
OVERLAP = 0  # overlap in samples between consecutive windows
OUTPUT_DTYPE = np.float32


DOMAINS = (
    "N15_M07_F10",
    "N15_M01_F10",
    "N15_M07_F04",
    "N09_M07_F10",
)
VIBRATION_CHANNEL_NAME = "vibration_1"

CODE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = CODE_DIR / "data" / "paderborn_bearing" / "raw"
PROCESSED_DIR = CODE_DIR / "data" / "paderborn_bearing" / "processed"


def _find_unrar_executable() -> Path | None:
    candidates: list[str] = []
    env_unrar = os.environ.get("UNRAR_PATH")
    if env_unrar:
        candidates.append(env_unrar)

    for cmd_name in ("unrar", "UnRAR", "UnRAR.exe", "rar"):
        resolved = shutil.which(cmd_name)
        if resolved:
            candidates.append(resolved)

    candidates.extend(
        [
            r"C:\Program Files\WinRAR\UnRAR.exe",
            r"C:\Program Files (x86)\WinRAR\UnRAR.exe",
        ]
    )

    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path

    return None


def _extract_rar(
    rar_path: Path, output_dir: Path, unrar_executable: Path | None = None
) -> None:
    if unrar_executable is not None:
        cmd = [
            str(unrar_executable),
            "x",
            "-o+",
            str(rar_path),
            str(output_dir),
        ]
        subprocess.run(cmd, check=True)
        return

    tar_executable = shutil.which("tar")
    if tar_executable:
        cmd = [tar_executable, "-xf", str(rar_path), "-C", str(output_dir)]
        subprocess.run(cmd, check=True)
        return

    raise FileNotFoundError(
        "No extractor available. Install WinRAR/UnRAR or tar with RAR support."
    )


def _to_scalar_string(value: object) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        if value.shape == ():
            value = value.item()
        else:
            value = value.flat[0]
    return str(value)


def _domain_from_mat_stem(mat_stem: str) -> str:
    # Example: N15_M07_F04_K001_4 -> N15_M07_F04
    parts = mat_stem.split("_")
    if len(parts) < 4:
        return ""
    return "_".join(parts[:3])


def _load_vibration_signal(mat_path: Path) -> np.ndarray:
    mat = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    root_keys = [k for k in mat.keys() if not k.startswith("__")]
    if not root_keys:
        raise ValueError(f"No data variable found in MAT file: {mat_path}")

    root = mat[root_keys[0]]
    y_channels = np.atleast_1d(getattr(root, "Y", []))

    for channel in y_channels.tolist():
        name = _to_scalar_string(getattr(channel, "Name", "")).strip()
        if name == VIBRATION_CHANNEL_NAME:
            data = np.asarray(getattr(channel, "Data", []), dtype=OUTPUT_DTYPE).reshape(-1)
            return data

    raise KeyError(f"'{VIBRATION_CHANNEL_NAME}' not found in: {mat_path}")


def _window_signal(signal: np.ndarray, window_size: int, overlap: int) -> np.ndarray:
    if signal.ndim != 1:
        signal = signal.reshape(-1)

    if signal.size < window_size:
        return np.empty((0, 1, 1, window_size), dtype=OUTPUT_DTYPE)

    step = window_size - overlap
    windows = sliding_window_view(signal, window_size)[::step]
    windows = np.ascontiguousarray(windows, dtype=OUTPUT_DTYPE)
    # PyTorch-friendly Conv2d layout: [K, C=1, H=1, W=T]
    return windows[:, np.newaxis, np.newaxis, :]


def main() -> None:
    if WINDOW_SIZE <= 0:
        raise ValueError("WINDOW_SIZE must be > 0.")
    if OVERLAP < 0:
        raise ValueError("OVERLAP must be >= 0.")
    if OVERLAP >= WINDOW_SIZE:
        raise ValueError("OVERLAP must be < WINDOW_SIZE.")
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Input directory not found: {RAW_DIR}")

    rar_paths = sorted(p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".rar")
    if not rar_paths:
        raise FileNotFoundError(f"No .rar files found in: {RAW_DIR}")

    unrar_executable = _find_unrar_executable()
    if unrar_executable is None and shutil.which("tar") is None:
        raise FileNotFoundError(
            "No extractor found. Install WinRAR/UnRAR or tar with RAR support."
        )
    for domain in DOMAINS:
        (PROCESSED_DIR / domain).mkdir(parents=True, exist_ok=True)

    total = len(rar_paths)
    print(f"Found {total} archives in {RAW_DIR}")
    print(f"Window size N={WINDOW_SIZE}, overlap={OVERLAP}")

    for idx, rar_path in enumerate(rar_paths, start=1):
        print(f"[{idx}/{total}] Processing {rar_path.name}")
        extracted_dir = RAW_DIR.parent / f"_extract_{rar_path.stem}"
        if extracted_dir.exists():
            shutil.rmtree(extracted_dir)
        extracted_dir.mkdir(parents=True, exist_ok=False)
        domain_batches: dict[str, list[np.ndarray]] = {domain: [] for domain in DOMAINS}

        try:
            _extract_rar(rar_path, extracted_dir, unrar_executable)
            mat_paths = sorted(
                p for p in extracted_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".mat"
            )

            for mat_path in mat_paths:
                domain = _domain_from_mat_stem(mat_path.stem)
                if domain not in domain_batches:
                    continue

                try:
                    vibration_signal = _load_vibration_signal(mat_path)
                    windows = _window_signal(vibration_signal, WINDOW_SIZE, OVERLAP)
                    if windows.size > 0:
                        domain_batches[domain].append(windows)
                except Exception as exc:
                    print(f"  ! Skipping {mat_path.name}: {exc}")

            for domain in DOMAINS:
                if domain_batches[domain]:
                    domain_array = np.concatenate(domain_batches[domain], axis=0)
                else:
                    domain_array = np.empty((0, 1, 1, WINDOW_SIZE), dtype=OUTPUT_DTYPE)
                domain_array = domain_array.astype(OUTPUT_DTYPE, copy=False)

                output_path = PROCESSED_DIR / domain / f"{rar_path.stem}.npy"
                np.save(output_path, domain_array)
                print(f"  - {domain}/{rar_path.stem}.npy -> shape {tuple(domain_array.shape)}")

        finally:
            # Permanent deletion from disk (no recycle bin).
            shutil.rmtree(extracted_dir)

    print("Done.")


if __name__ == "__main__":
    main()
