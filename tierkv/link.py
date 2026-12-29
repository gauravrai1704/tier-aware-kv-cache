"""The T2 -> T1 link: one worker thread that owns the copy stream for every request.

Several requests share one PCIe link. Their prefetches and demand misses compete, and
on a CUDA stream a copy can't be reordered once issued. The worker keeps the jobs in a
host-side queue and issues them in order of urgency:

  DEMAND    a request is blocked on this page now (a miss, or a prefetch it needs early)
  PREFETCH  predicted for a later layer; ``deadline`` is the layer-clock tick it's needed by

and keeps at most ``window_bytes`` issued but unfinished on the copy stream. That bound is
what lets a demand miss overtake queued prefetches: without it, a miss waits for every
prefetch issued before it (head-of-line blocking). ``policy="fifo"`` issues in arrival
order and is the baseline.

A prefetch whose deadline has passed is dropped if nobody has pinned its page.

Rule 5 of the protocol (stream order) is here: each copy waits for the compute work
enqueued before it was requested, so a page is never loaded from T2 before its
write-through has landed.

On a machine without a GPU the worker copies synchronously in its own thread (which
does run in parallel with compute, since torch releases the GIL). ``cpu_link_GBps``
optionally paces those copies to a link bandwidth. It's an emulation for developing the
scheduler on CPU, never a result.
"""

from __future__ import annotations

import heapq
import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

DEMAND, PREFETCH = 0, 1


@dataclass(eq=False)
class Job:
    pool: object                      # SlotPool
    u: int                            # virtual page id
    slot: int
    fence: object                     # pool.Fence
    resolve: Callable[[int], Optional[int]]   # virtual page -> T2 page index (None once freed)
    t2k: torch.Tensor                 # T2 page views of this layer
    t2v: torch.Tensor
    nbytes: int
    prio: int = PREFETCH
    deadline: int = 0
    after: object = None              # CUDA event: compute work this copy must follow (rule 5)
    t_submit: float = field(default_factory=time.perf_counter)
    issued: bool = False
    ver: int = 0                      # bumped when a newer queue entry replaces the old one


class LinkStats:
    def __init__(self):
        self.jobs = [0, 0]
        self.bytes = [0, 0]
        self.queue_s = [0.0, 0.0]     # submit -> issue, per class
        self.escalated = 0            # prefetches a reader needed before they were issued
        self.dropped = 0              # stale prefetches never issued
        self.throttle_s = 0.0         # worker waiting for the in-flight window

    def summary(self) -> dict:
        n = [max(j, 1) for j in self.jobs]
        return {"demand_jobs": self.jobs[DEMAND], "prefetch_jobs": self.jobs[PREFETCH],
                "demand_MB": self.bytes[DEMAND] / 2**20, "prefetch_MB": self.bytes[PREFETCH] / 2**20,
                "demand_queue_us": self.queue_s[DEMAND] / n[DEMAND] * 1e6,
                "prefetch_queue_us": self.queue_s[PREFETCH] / n[PREFETCH] * 1e6,
                "escalated": self.escalated, "dropped": self.dropped,
                "throttle_ms": self.throttle_s * 1e3}


class Link:
    def __init__(self, cuda: bool, policy: str = "priority", window_bytes: int = 4 << 20,
                 drop_stale: bool = True, stream_order: bool = True, cpu_link_GBps: float = 0.0):
        if policy not in ("priority", "fifo"):
            raise ValueError(policy)
        self.cuda, self.policy, self.window = cuda, policy, window_bytes
        self.drop_stale, self.stream_order = drop_stale, stream_order
        self.cpu_bw = cpu_link_GBps * 1e9
        self.stream = torch.cuda.Stream() if cuda else None
        self.now = 0                                  # layer clock, advanced by the engine
        self.stats = LinkStats()
        self._q: list = []
        self._seq = itertools.count()
        self._cv = threading.Condition()
        self._inflight: list = []                     # (event, bytes), oldest first
        self._inflight_bytes = 0
        self._closed = False
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="tierkv-link", daemon=True)
        self._thread.start()

    # -- compute-thread side ------------------------------------------------------------------
    def _key(self, job: Job):
        if self.policy == "fifo":
            return (0, 0, next(self._seq))
        return (job.prio, job.deadline, next(self._seq))

    def submit(self, job: Job):
        self._raise()
        job.fence.job = job
        with self._cv:
            heapq.heappush(self._q, (*self._key(job), job.ver, job))
            self._cv.notify()

    def escalate(self, job: Job):
        """A reader needs this page now: make its copy a demand copy."""
        self._raise()
        with self._cv:
            if job.issued or job.prio == DEMAND:
                return
            job.prio = DEMAND
            self.stats.escalated += 1
            if self.policy == "priority":         # re-queue ahead; the old entry is then skipped
                job.ver += 1
                heapq.heappush(self._q, (*self._key(job), job.ver, job))
                self._cv.notify()

    def advance(self, tick: int):
        self.now = tick

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify()
        self._thread.join()
        if self.cuda:
            self.stream.synchronize()
        self._raise()

    def _raise(self):
        if self._error is not None:
            raise RuntimeError("link worker failed") from self._error

    # -- worker -----------------------------------------------------------------------------------
    def _run(self):
        try:
            while True:
                with self._cv:
                    while not self._q and not self._closed:
                        self._cv.wait()
                    if not self._q:
                        return
                    *_, ver, job = heapq.heappop(self._q)
                    if job.issued or ver != job.ver:
                        continue
                    if self.drop_stale and job.prio == PREFETCH and job.deadline < self.now \
                            and job.pool.cancel(job.u, job.slot, job.fence):
                        self.stats.dropped += 1
                        continue
                    job.issued = True
                self._issue(job)
        except BaseException as e:                     # never leave a reader waiting forever
            self._error = e
            with self._cv:
                for *_, job in self._q:
                    job.fence.host.set()
            raise

    def _throttle(self, nbytes: int):
        t0 = time.perf_counter()
        while self._inflight and self._inflight_bytes + nbytes > self.window:
            ev, b = self._inflight.pop(0)
            ev.synchronize()
            self._inflight_bytes -= b
        while self._inflight and self._inflight[0][0].query():
            self._inflight_bytes -= self._inflight.pop(0)[1]
        self.stats.throttle_s += time.perf_counter() - t0

    def _issue(self, job: Job):
        st, pool, s = self.stats, job.pool, job.slot
        st.jobs[job.prio] += 1
        st.bytes[job.prio] += job.nbytes
        st.queue_s[job.prio] += time.perf_counter() - job.t_submit
        src = job.resolve(job.u)
        if self.cuda:
            self._throttle(job.nbytes)
            with torch.cuda.stream(self.stream):
                if job.after is not None and self.stream_order:
                    self.stream.wait_event(job.after)
                if src is not None:
                    pool.t1_k[s].copy_(job.t2k[src], non_blocking=True)
                    pool.t1_v[s].copy_(job.t2v[src], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.stream)
            job.fence.ev = ev
            self._inflight.append((ev, job.nbytes))
            self._inflight_bytes += job.nbytes
        else:
            if src is not None:
                pool.t1_k[s].copy_(job.t2k[src])
                pool.t1_v[s].copy_(job.t2v[src])
            if self.cpu_bw:
                time.sleep(job.nbytes / self.cpu_bw)
        pool.complete(s, job.u, src is not None)     # logged and published before any reader is released
        job.fence.host.set()
