# SPDX-License-Identifier: Apache-2.0
"""
Thread pool with affinity routing.

Tasks submitted with the same ``affinity_key`` always execute on the same
worker thread.  Within each worker, tasks execute sequentially in FIFO order.

This is used for GPU-bound request handlers (STORE / RETRIEVE) so that all
operations for a given vLLM instance land on one thread, eliminating the need
for per-instance locks on the shared temporary GPU buffer.
"""

# Standard
from concurrent.futures import Future
import os
import queue
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

# Sentinel object to signal worker shutdown
_SHUTDOWN = object()

# Benchmark instrumentation: set LMCACHE_AFFINITY_TIMING=1 to log, per handler,
# how long tasks waited in the queue and how long they ran.
_TIMING = os.environ.get("LMCACHE_AFFINITY_TIMING") == "1"
_TIMING_INTERVAL_S = float(os.environ.get("LMCACHE_AFFINITY_TIMING_INTERVAL", "10"))


class _TaskTimes:
    """Queue wait and run time per handler name, logged and reset each interval."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: dict[str, tuple[list[float], list[float]]] = {}
        self._last_report = time.monotonic()

    def add(self, name: str, wait_s: float, run_s: float) -> None:
        """Record one task, and log every interval."""
        with self._lock:
            waits, runs = self._samples.setdefault(name, ([], []))
            waits.append(wait_s)
            runs.append(run_s)
            now = time.monotonic()
            if now - self._last_report < _TIMING_INTERVAL_S:
                return
            samples, self._samples = self._samples, {}
            self._last_report = now
        for name, (waits, runs) in sorted(samples.items()):
            logger.info(
                "AFFINITY_TIMING %s n=%d wait_ms p50=%.2f p90=%.2f p99=%.2f "
                "max=%.2f run_ms p50=%.2f p90=%.2f p99=%.2f max=%.2f",
                name,
                len(waits),
                *_percentiles_ms(waits),
                *_percentiles_ms(runs),
            )


def _percentiles_ms(values: list[float]) -> tuple[float, float, float, float]:
    ordered = sorted(values)
    last = len(ordered) - 1
    return tuple(  # type: ignore[return-value]
        ordered[min(last, int(q * len(ordered)))] * 1000 for q in (0.5, 0.9, 0.99)
    ) + (ordered[last] * 1000,)


_task_times = _TaskTimes() if _TIMING else None


class AffinityThreadPool:
    """Thread pool that routes tasks to workers by affinity key.

    Not thread-safe: the request transport must serialize calls to ``submit()``.
    ZMQ submits from its main loop, while gRPC protects submission with a lock.

    Args:
        max_workers: Number of worker threads.
        thread_name_prefix: Prefix for worker thread names.
    """

    def __init__(
        self,
        max_workers: int,
        thread_name_prefix: str = "affinity",
    ) -> None:
        self._num_workers = max_workers
        self._queues: list[queue.Queue] = [queue.Queue() for _ in range(max_workers)]
        self._threads: list[threading.Thread] = []
        # Maps an affinity_key -> the worker slot (thread index) bound to it.
        self._key_to_slot: dict[int, int] = {}
        self._next_slot = 0
        self._overflow_warned = False
        for i in range(max_workers):
            t = threading.Thread(
                target=self._worker,
                args=(self._queues[i],),
                daemon=True,
                name=f"{thread_name_prefix}-{i}",
            )
            t.start()
            self._threads.append(t)

        logger.info(
            "Created AffinityThreadPool '%s' with %d worker slots: up to %d "
            "distinct affinity keys each bind to their own thread before slots "
            "are shared. Compare this against the number of clients expected to "
            "connect to confirm routing.",
            thread_name_prefix,
            max_workers,
            max_workers,
        )

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------

    @staticmethod
    def _worker(q: queue.Queue) -> None:
        while True:
            item = q.get()
            if item is _SHUTDOWN:
                break
            future, fn, args, kwargs, queued_at = item
            if future.set_running_or_notify_cancel():
                started_at = time.monotonic()
                try:
                    result = fn(*args, **kwargs)
                    future.set_result(result)
                except BaseException as exc:
                    future.set_exception(exc)
                if _task_times is not None:
                    _task_times.add(
                        getattr(fn, "__name__", type(fn).__name__),
                        started_at - queued_at,
                        time.monotonic() - started_at,
                    )

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _slot_for_key(self, affinity_key: int) -> int:
        """Return the worker slot bound to ``affinity_key``, assigning on first use.

        Returns:
            The worker slot (an index in ``[0, _num_workers)``) for the key.
        """
        slot = self._key_to_slot.get(affinity_key)
        if slot is not None:
            return slot

        # First time we see this key -- bind it to the next free slot.
        slot = self._next_slot % self._num_workers
        is_overflow = self._next_slot >= self._num_workers
        self._key_to_slot[affinity_key] = slot
        self._next_slot += 1

        logger.info(
            "AffinityThreadPool: affinity_key=%d assigned to worker "
            "slot %d of %d (thread %s); %d distinct key(s) now bound",
            affinity_key,
            slot,
            self._num_workers,
            self._threads[slot].name,
            len(self._key_to_slot),
        )
        if is_overflow and not self._overflow_warned:
            self._overflow_warned = True
            logger.warning(
                "AffinityThreadPool: affinity_key=%d wrapped onto worker slot "
                "%d (only %d workers), so it shares a thread with an earlier "
                "key and their tasks are serialized. Increase the worker count "
                "to give each client its own thread.",
                affinity_key,
                slot,
                self._num_workers,
            )
        return slot

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(self, fn, *args, affinity_key: int = 0, **kwargs) -> Future:
        """Submit *fn* for execution on the worker bound to *affinity_key*.

        Returns a :class:`concurrent.futures.Future`.
        """
        future: Future = Future()
        slot = self._slot_for_key(affinity_key)
        self._queues[slot].put((future, fn, args, kwargs, time.monotonic()))
        return future

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the pool.

        Sends a shutdown sentinel to every worker.  If *wait* is true, blocks
        until all workers have exited.
        """
        for q in self._queues:
            q.put(_SHUTDOWN)
        if wait:
            for t in self._threads:
                t.join()
