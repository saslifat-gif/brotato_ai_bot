"""Ordered work on the offline Linux trainer. No live policy or game handles."""
import multiprocessing as mp
import os
import threading

WORKERS=len(os.sched_getaffinity(0))
_function=None


def _invoke(job):
    return _function(job)


def parallel(function,jobs,workers=WORKERS):
    """Inherit read-only model weights by copy-on-write, send only job IDs.

    Run only from the serial coordinator, after native rollout threads exit.
    The launcher configures Torch and BLAS for a single thread per process.
    """
    global _function
    jobs=list(jobs)
    count=min(len(jobs),workers)
    if count<2 or threading.active_count()!=1 or mp.current_process().daemon:
        yield from map(function,jobs)
        return
    _function=function
    try:
        with mp.get_context('fork').Pool(count) as pool:
            yield from pool.imap(_invoke,jobs,chunksize=1)
    finally:
        _function=None
