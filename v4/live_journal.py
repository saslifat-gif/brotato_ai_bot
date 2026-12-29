"""Ordered, bounded diagnostic writes outside the movement thread."""

from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _write(path: Path, text: str, replace: bool):
    start = time.perf_counter_ns()
    if replace:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf8")
        tmp.replace(path)
    else:
        with path.open("a", encoding="utf8") as log:
            log.write(text)
    return (time.perf_counter_ns() - start) // 1000


class LiveJournal:
    """One producer and one writer per match, no dropped records.

    Freeze each small record at submission. The worker owns only text,
    never the next game state. If storage falls behind by a full buffer,
    wait for the oldest write and propagate its errors. Finish all writes
    before handing the match to the save verifier.
    """

    def __init__(self, capacity=64):
        if capacity < 1:
            raise ValueError("Expected a positive diagnostic buffer capacity")
        self.capacity = capacity
        self.pending = deque()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="match-journal")
        self.metrics = dict(writes=0, peak_pending=0, capacity_waits=0, slow_writes=0,
                            max_write_us=0, slowest_file=None)

    def _finish_one(self):
        path, pending = self.pending.popleft()
        elapsed = pending.result()
        self.metrics["writes"] += 1
        if elapsed > 16666:
            self.metrics["slow_writes"] += 1
        if elapsed > self.metrics["max_write_us"]:
            self.metrics.update(max_write_us=elapsed, slowest_file=path.name)

    def _submit(self, path, text, replace):
        while self.pending and self.pending[0][1].done():
            self._finish_one()
        if len(self.pending) >= self.capacity:
            self.metrics["capacity_waits"] += 1
            self._finish_one()
        self.pending.append((path, self.worker.submit(_write, path, text, replace)))
        self.metrics["peak_pending"] = max(self.metrics["peak_pending"], len(self.pending))

    def append(self, path, record):
        self._submit(path, json.dumps(record, default=str) + "\n", False)

    def status(self, path, record):
        self.replace(path, json.dumps(record, default=str))

    def replace(self, path, text):
        self._submit(path, text, True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.worker.shutdown(wait=True)
        while self.pending:
            self._finish_one()
