from __future__ import annotations

import time
from contextlib import contextmanager

import torch

from ..types import RunLedger


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageTimer:
    """Adds each stage's wall time to ``ledger.stage_times``; does nothing when ``ledger.stage_timing`` is off."""

    def __init__(self, ledger: RunLedger, sync_cuda: bool = True):
        self.ledger = ledger
        self.sync_cuda = sync_cuda
        self.enabled = ledger.stage_timing

    @contextmanager
    def __call__(self, name: str):
        if not self.enabled:
            yield
            return
        if self.sync_cuda:
            cuda_sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync_cuda:
                cuda_sync()
            dt = time.perf_counter() - t0
            self.ledger.stage_times[name] = self.ledger.stage_times.get(name, 0.0) + dt
