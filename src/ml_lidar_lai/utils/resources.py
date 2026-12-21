"""Process-level RAM / CPU monitoring utilities."""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Iterator

import psutil

_log = logging.getLogger(__name__)


def current_rss_gb() -> float:
    """Resident set size of *this* process and all children, in GB."""
    proc = psutil.Process(os.getpid())
    rss = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.Error:
            pass
    return rss / (1024**3)


def system_load_summary() -> str:
    vm = psutil.virtual_memory()
    return (
        f"RSS={current_rss_gb():.2f} GB | "
        f"sys_used={vm.used / 1024**3:.1f}/{vm.total / 1024**3:.1f} GB | "
        f"cpu={psutil.cpu_percent():.0f}%"
    )


@contextmanager
def stage_timer(stage_name: str) -> Iterator[None]:
    """Context manager that logs runtime + delta-RSS for a pipeline stage."""
    rss0 = current_rss_gb()
    t0 = time.perf_counter()
    _log.info("[%s] start | %s", stage_name, system_load_summary())
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        rss1 = current_rss_gb()
        _log.info(
            "[%s] done in %.1fs | RSS %.2f -> %.2f GB (Δ %+0.2f) | %s",
            stage_name, dt, rss0, rss1, rss1 - rss0, system_load_summary(),
        )


def cap_thread_pools(max_threads: int) -> None:
    """Limit common thread-pool libraries (BLAS, OMP, etc.) to ``max_threads``."""
    val = str(max(1, int(max_threads)))
    for env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(env_var, val)
