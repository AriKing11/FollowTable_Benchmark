"""Explicit device selection with no import-time GPU side effects."""

from __future__ import annotations

import os
import subprocess


def configure_cuda(gpu: str | None) -> str | None:
    """Configure CUDA before importing torch.

    ``gpu`` may be an explicit physical index, ``auto``, ``cpu``, or ``None``.
    """
    if gpu in (None, ""):
        return None
    if gpu.lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    if gpu.lower() != "auto":
        index = int(gpu)
        if index < 0:
            raise ValueError("GPU index must be non-negative")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
        return str(index)

    process = subprocess.run(
        [
            "nvidia-smi", "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, timeout=10, check=False,
    )
    if process.returncode != 0 or not process.stdout.strip():
        raise RuntimeError("Unable to auto-select a GPU with nvidia-smi")
    candidates: list[tuple[int, int]] = []
    for line in process.stdout.splitlines():
        index_text, free_text = (part.strip() for part in line.split(",", 1))
        candidates.append((int(free_text), int(index_text)))
    _, selected = max(candidates)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected)
    return str(selected)


def clear_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
