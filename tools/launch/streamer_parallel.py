"""Ordered work on the offline Linux trainer. No live policy or game handles."""
from contextlib import contextmanager
import multiprocessing as mp
import os
import threading

WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
_function=None


def _invoke(job):
    return _function(job)


@contextmanager
def worker_pool(function,workers):
    """Reuse forked workers when only job arguments change between updates."""
    global _function
    if 'fork' not in mp.get_all_start_methods() or workers<2 or threading.active_count()!=1 or mp.current_process().daemon:
        yield lambda jobs: map(function,jobs)
        return
    if _function is not None:
        raise RuntimeError('Nested rollout pool')
    _function=function
    try:
        with mp.get_context('fork').Pool(workers) as pool:
            yield lambda jobs: pool.imap(_invoke,jobs,chunksize=1)
    finally:
        _function=None


def parallel(function,jobs,workers=WORKERS):
    """Inherit read-only model weights by copy-on-write, send only job IDs.

    Run only from the serial coordinator, after native rollout threads exit.
    The launcher configures Torch and BLAS for a single thread per process.
    """
    jobs=list(jobs)
    with worker_pool(function,min(len(jobs),workers)) as run:
        yield from run(jobs)
