"""Shared per-stand parallel-execution helpers for the CLI scripts.

All sample-producing stages (make_samples, augment_*, voxelize) follow the
same pattern: one task per stand, run in a pool of worker processes, with
a resume-aware writer underneath. This module collects the boilerplate.

CPU budget:
    The machine has 40 usable cores. Worker processes inherit env vars from
    the parent at ``spawn`` time, so we set ``OMP_NUM_THREADS`` etc. in the
    parent before creating the pool. Setting them inside the worker is
    too late — by then OpenBLAS / MKL have already sized their thread pool
    from ``cpu_count()``. We also pass an ``initializer`` for any libraries
    that read these vars lazily.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Sequence

from tqdm import tqdm

from ..utils.logging_utils import get_logger

_log = get_logger(__name__)

# Hard ceiling for parallel CPU usage across all worker processes. Keep in
# sync with the CPU budget (docs/DESIGN.md §10).
TOTAL_CPU_BUDGET = 40

# Env vars that control thread pools in libraries we use (numpy/BLAS/numexpr,
# zarr's blosc, OpenMP-based code).
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLOSC_NTHREADS",
)


def resolve_num_workers(cfg_value: Any, n_tasks: int, *, max_workers: int | None = None) -> int:
    """Translate a config value (int or 'auto') into a process count.

    ``'auto'`` picks ``min(n_tasks, TOTAL_CPU_BUDGET // 2, 16)``. RAM-heavy
    stages can pass ``max_workers`` to clamp harder. The result is then
    additionally clamped to ``TOTAL_CPU_BUDGET`` so we never exceed the CPU
    budget even with explicit config overrides.
    """
    cpus = min(os.cpu_count() or 1, TOTAL_CPU_BUDGET)
    if isinstance(cfg_value, str) and cfg_value.lower() == "auto":
        n = max(1, min(n_tasks, cpus // 2, 16))
    else:
        n = int(cfg_value)
        if n <= 0:
            raise ValueError(f"num_workers must be 'auto' or a positive int, got {cfg_value!r}")
        n = max(1, min(n, n_tasks))
    if max_workers is not None:
        n = min(n, max(1, int(max_workers)))
    n = min(n, TOTAL_CPU_BUDGET)
    return n


def _cap_worker_threads() -> None:
    """Pin BLAS / blosc / numexpr to 1 thread (worker-side, lazy libs)."""
    for var in _THREAD_ENV_VARS:
        os.environ[var] = "1"
    # Some libs honor an explicit set call, not just the env var.
    try:
        import numexpr  # type: ignore
        numexpr.set_num_threads(1)
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits  # type: ignore
        threadpool_limits(1)
    except Exception:
        pass


def _push_thread_caps_into_env() -> dict[str, str | None]:
    """Set the thread-cap env vars in the current process and return the
    previous values so we can restore them after the pool is shut down.

    Children created via ``spawn`` inherit the parent env at fork/spawn time,
    so this is what actually limits OpenBLAS in the children (their
    ``initializer`` runs after numpy import and so is too late on its own).
    """
    prev: dict[str, str | None] = {}
    for var in _THREAD_ENV_VARS:
        prev[var] = os.environ.get(var)
        os.environ[var] = "1"
    return prev


def _pop_thread_caps_from_env(prev: dict[str, str | None]) -> None:
    for var, val in prev.items():
        if val is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = val


def _wrapped(fn: Callable[..., Any], task: Any) -> tuple[Any, Any, str]:
    """Run ``fn(task)`` inside a worker, returning ``(task_id, result, err)``."""
    try:
        result = fn(task)
        return getattr(task, "task_id", task), result, ""
    except Exception as e:  # noqa: BLE001
        return getattr(task, "task_id", task), None, f"{type(e).__name__}: {e}"


def run_per_stand(
    fn: Callable[[Any], Any],
    tasks: Sequence[Any],
    *,
    num_workers: int,
    desc: str,
    label_for: Callable[[Any], str] | None = None,
) -> tuple[list[Any], list[tuple[str, str]]]:
    """Apply ``fn`` to each task; return ``(results, failures)``.

    * Serial path when ``num_workers == 1`` (easier to debug, no pickling).
    * Otherwise a ``spawn``-context ``ProcessPoolExecutor`` whose children
      inherit single-thread env vars set in the parent. One bad task is
      logged into ``failures`` instead of poisoning the pool.
    """
    label_for = label_for or (lambda t: str(getattr(t, "task_id", t)))
    results: list[Any] = []
    failures: list[tuple[str, str]] = []

    if num_workers <= 1:
        # Cap threads in-process too so a serial run also stays within budget.
        _cap_worker_threads()
        for t in tqdm(tasks, desc=desc):
            try:
                results.append(fn(t))
            except Exception as e:  # noqa: BLE001
                failures.append((label_for(t), f"{type(e).__name__}: {e}"))
                _log.exception("%s failed for %s", desc, label_for(t))
        return results, failures

    import multiprocessing as mp
    prev_env = _push_thread_caps_into_env()
    try:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=ctx,
            initializer=_cap_worker_threads,
        ) as pool:
            futs = {pool.submit(_wrapped, fn, t): t for t in tasks}
            with tqdm(total=len(futs), desc=desc) as pbar:
                for fut in as_completed(futs):
                    t = futs[fut]
                    try:
                        _tid, result, err = fut.result()
                    except Exception as e:  # noqa: BLE001
                        failures.append((label_for(t), repr(e)))
                        _log.exception("%s worker crashed for %s", desc, label_for(t))
                    else:
                        if err:
                            failures.append((label_for(t), err))
                            _log.error("%s failed for %s: %s", desc, label_for(t), err)
                        elif result is not None:
                            results.append(result)
                    pbar.update(1)
    finally:
        _pop_thread_caps_from_env(prev_env)
    return results, failures
