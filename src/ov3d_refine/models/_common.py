from __future__ import annotations

import contextlib
from pathlib import Path

import torch


def checkpoint_path(cfg: dict, name: str) -> Path:
    p = Path(name)
    if not p.is_absolute():
        p = Path(cfg["paths"]["checkpoints"]) / p
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    return p


def device_scope(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
