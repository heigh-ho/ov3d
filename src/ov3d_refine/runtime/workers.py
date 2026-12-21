from __future__ import annotations

import os
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import contextmanager
from typing import NamedTuple


def _available_cpus() -> set[int] | range:
    try:
        return os.sched_getaffinity(0)
    except AttributeError:
        return range(os.cpu_count() or 1)


def cpu_workers() -> int:
    """Default CPU budget: one per physical core this process may run on.

    The SMT siblings stay free for the Python threads that read frames, drive the GPU and write outputs: a pool on
    every logical CPU slowed single-process scene runs down (uncached and cached replay: more contention, slower
    fork-join, also in the stages that only run C++). OV3D_CPU_WORKERS overrides the count (clamped to the CPUs in
    the affinity mask).
    """
    cpus = _available_cpus()
    if "OV3D_CPU_WORKERS" in os.environ:
        return max(1, min(len(cpus), int(os.environ["OV3D_CPU_WORKERS"])))
    cores = set()
    for cpu in cpus:
        try:  # the same list (e.g. "1,65") for every hardware thread of a core
            with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as fh:
                cores.add(fh.read().strip())
        except OSError:  # topology unknown: every CPU
            return max(1, len(cpus))
    return max(1, len(cores))


# Physical cores per CPU inference stream (cpu_stream_groups). YOLOE-26l forward passes of 64 ScanNet frames on 32
# physical cores of two sockets (float32): in batches of 16, one team of 48 unpinned threads 1.27 s, one of 32
# threads pinned one per core 0.90 s, 2 streams x 16 threads 0.72 s, 4 x 8 0.69 s (also with the SMT siblings: 4 x 16
# 0.72 s); 8 x 4 in passes of 8 frames 0.67 s. Scene runs (64 frames): 4 x 8 6% faster than 2 x 16, 8 x 4 (passes of
# 8) 2-6% faster than 4 x 8, 16 x 2 (passes of 4) as fast as 8 x 4.
STREAM_CORES = 4


def physical_cores(cpus=None) -> list[tuple[int, int]] | None:
    """(package, CPU) of each physical core with a hardware thread among ``cpus`` (default: the affinity mask), in
    package and CPU order; a core is represented by the lowest of its hardware threads in ``cpus``. None where the
    topology is unknown."""
    cores: dict[str, tuple[int, int]] = {}
    for cpu in sorted(_available_cpus() if cpus is None else cpus):
        topology = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
        try:
            with open(topology + "thread_siblings_list") as fh:
                siblings = fh.read().strip()
            with open(topology + "physical_package_id") as fh:
                package = int(fh.read())
        except (OSError, ValueError):
            return None
        cores.setdefault(siblings, (package, cpu))
    return sorted(cores.values())


def cpu_stream_groups(cores: list[tuple[int, int]]) -> tuple[tuple[int, ...], ...]:
    """The CPUs of each CPU inference stream (models/yoloe.py _CpuStreams) over ``cores`` (physical_cores): groups of
    consecutive cores of one package, all of one size (so that a prediction does not depend on the stream that makes
    it) near STREAM_CORES. A package with fewer than half that many cores gets none (its cores are left to the other
    pools); where every package has that few, one group holds all cores."""
    packages: dict[int, list[int]] = {}
    for package, cpu in cores:
        packages.setdefault(package, []).append(cpu)
    sizes = [len(cpus) // max(1, int(len(cpus) / STREAM_CORES + 0.5))
             for cpus in packages.values() if 2 * len(cpus) >= STREAM_CORES]
    if not sizes:
        return (tuple(cpu for _, cpu in cores),) if cores else ()
    size = min(sizes)
    return tuple(tuple(cpus[i:i + size]) for cpus in packages.values() for i in range(0, len(cpus) - size + 1, size))


@contextmanager
def worker_environment(threads: int):
    if threads < 1:
        raise ValueError("threads per worker must be >= 1")
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OV3D_CPU_WORKERS")
    previous = {k: os.environ.get(k) for k in keys}
    try:
        os.environ.update({k: str(threads) for k in keys})
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def framework_threads(cpu_threads: int, device: str) -> int:
    """Shared PyTorch/OpenCV count for fixed CPU budgets and GPU-assisted inference.

    With YOLOE on a GPU, PyTorch and OpenCV only run small CPU-side steps (letterboxing, tensor
    copies). Sizing them like the C++ pool oversubscribes the CPUs while the C++ stages run
    concurrently.
    ``device`` is a torch device string ("cpu", "cpu:0", "cuda", "cuda:1", ...).
    """
    return cpu_threads if str(device).partition(":")[0] == "cpu" else min(cpu_threads, 4)


class InferenceThreads(NamedTuple):
    cpp: int
    torch: int
    opencv: int
    # The CPUs of each CPU inference stream (cpu_stream_groups; empty: YOLOE runs on the calling thread with ``torch``
    # threads).
    streams: tuple[tuple[int, ...], ...] = ()


def inference_threads(requested: int, devices: list[str], *, mode: str = "uncached") -> list[InferenceThreads]:
    """Resolve per-process thread counts before spawning the active inference workers."""
    workers = len(devices)
    budget = requested or max(1, cpu_workers() // workers)
    automatic = requested == 0 and "OV3D_CPU_WORKERS" not in os.environ
    if automatic and mode == "uncached" and all(
            device.partition(":")[0] == "cpu" for device in devices):
        cores = physical_cores()
        if cores is not None and len(cores) >= workers:
            # YOLOE runs in concurrent streams pinned to groups of physical cores (cpu_stream_groups), each worker
            # on its own share of the cores (consecutive ones: a socket each for two workers on two sockets).
            share = len(cores) // workers
            result = []
            for i in range(workers):
                streams = cpu_stream_groups(cores[i * share:(i + 1) * share])
                threads = sum(map(len, streams))
                # The C++ pool keeps half the cores' count (CPU scene runs with 4 x 8 streams: 4, 8 or 32 C++
                # threads were 1-12% slower than 16).
                result.append(InferenceThreads(max(1, budget // 2), threads, max(1, min(4, budget // 8)), streams))
            return result
        # CPU benchmarks favored 16/48/4 on 32 physical cores with SMT.
        # Give the model forward pass more threads and cap it at the worker's share of logical CPUs.
        logical = max(1, len(_available_cpus()) // workers)
        counts = InferenceThreads(max(1, budget // 2), min(logical, 3 * budget // 2),
                                  max(1, min(4, budget // 8)))
        return [counts] * workers

    result = []
    for device in devices:
        if automatic and mode == "cached-replay" and device.partition(":")[0] == "cpu":
            threads = min(8, budget)
            result.append(InferenceThreads(threads, threads, max(1, threads // 2)))
        else:
            framework = framework_threads(budget, device)
            result.append(InferenceThreads(budget, framework, framework))
    return result


_CPU_STREAMS: tuple[tuple[int, ...], ...] = ()


def configure_worker(threads: int, *, torch_threads: int | None = None,
                     streams: tuple[tuple[int, ...], ...] | None = None) -> None:
    """Set OpenCV's and PyTorch's thread counts on the calling thread; ``streams`` (InferenceThreads.streams) sets the
    CPU inference streams of the YOLOE models this process loads afterwards (cpu_streams)."""
    import cv2
    cv2.setNumThreads(threads)
    if torch_threads:
        import torch
        # Callers using the original boolean flag request the same count for both frameworks.
        torch.set_num_threads(threads if torch_threads is True else torch_threads)
    if streams is not None:
        global _CPU_STREAMS
        _CPU_STREAMS = tuple(tuple(int(cpu) for cpu in group) for group in streams)


def cpu_streams() -> tuple[tuple[int, ...], ...]:
    """The CPUs of each CPU inference stream set by configure_worker (empty: none)."""
    return _CPU_STREAMS


def bounded_results(pool, fn, items, max_pending: int):
    items = iter(items)
    pending = set()

    def submit_one():
        try:
            item = next(items)
        except StopIteration:
            return
        pending.add(pool.submit(fn, item))

    try:
        for _ in range(max_pending):
            submit_one()
        while pending:
            ready, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                yield future.result()
                submit_one()
    finally:
        for future in pending:
            future.cancel()
