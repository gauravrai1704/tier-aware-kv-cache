"""Shared T1 slot pool: the tiering protocol of verification/TieredKV.tla for many requests.

One pool per layer holds the T1 slots of every running request. A page is named by a
*virtual* page id that is never reused (see engine.T2Store), so a late copy for a freed
page can never be mistaken for a newer page with the same physical T2 row (ABA).

Slot states, as in the model:

    FREE -> FILLING -(copy done)-> READY -(evict, grace)-> RETIRING -(last reader done)-> FREE

The five protocol rules and where they live:

  1. publish after the load   a slot being loaded is FILLING; readers wait on its fence
  2. pin with the lookup      ``lookup_pin`` finds and pins under one lock acquisition
  3. wait on the load event   ``Fence.wait`` before the slot is read
  4. grace period             an evicted slot is RETIRING until the compute work that read
                              it last has finished (``last_use`` event); only then FREE
  5. stream order             the copy stream waits for compute work enqueued before the
                              copy was requested (link.py)

``Bugs`` turns each rule off, as the model's switches do, so tests can show the runtime
checks catch what the model predicts.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch

FREE, FILLING, READY, RETIRING = 0, 1, 2, 3


@dataclass
class Bugs:
    publish_early: bool = False     # rule 1 off: a slot is READY before its copy has run
    toctou: bool = False            # rule 2 off: look up, then pin in a separate step
    no_wait: bool = False           # rule 3 off: read without waiting for the copy
    eager_reuse: bool = False       # rule 4 off: an evicted slot is FREE at once
    no_stream_order: bool = False   # rule 5 off: copies do not wait for earlier compute work


class Fence:
    """Completion of one T2 -> T1 copy.

    ``host`` is set by the link worker once the copy has been issued (CUDA) or has finished
    (CPU, where the worker copies synchronously). ``ev`` is the CUDA event recorded after it.
    """

    __slots__ = ("host", "ev", "job")

    def __init__(self):
        self.host = threading.Event()
        self.ev = None
        self.job = None                # the link job, so a waiter can raise its priority

    def done(self) -> bool:
        return self.host.is_set() and (self.ev is None or self.ev.query())

    def wait(self, link=None):
        if not self.host.is_set():
            if link is not None and self.job is not None:
                link.escalate(self.job)
            self.host.wait()
        if self.ev is not None:
            torch.cuda.current_stream().wait_event(self.ev)


class SlotPool:
    def __init__(self, layer: int, n_slots: int, page_shape: Tuple[int, ...], dtype, device: str,
                 bugs: Optional[Bugs] = None, tracer=None):
        self.layer, self.n = layer, n_slots
        self.cuda = device.startswith("cuda")
        self.t1_k = torch.zeros((n_slots, *page_shape), dtype=dtype, device=device)
        self.t1_v = torch.zeros_like(self.t1_k)
        self.state = np.full(n_slots, FREE, np.int8)
        self.owner = np.full(n_slots, -1, np.int64)
        self.pins = np.zeros(n_slots, np.int32)
        self.locked = np.zeros(n_slots, bool)          # tail pages: written in place, never evicted
        self.doomed = np.zeros(n_slots, bool)          # page freed while its copy was in flight
        self.last_tick = np.zeros(n_slots, np.int64)
        self.fence: List[Optional[Fence]] = [None] * n_slots
        self.last_use: List[Optional[object]] = [None] * n_slots
        self.table: Dict[int, int] = {}                # virtual page -> slot
        self.free: List[int] = list(range(n_slots))[::-1]
        self.retiring: List[int] = []
        self.tick = 0
        self.lock = threading.Lock()
        self.bugs = bugs or Bugs()
        self.evictions = 0
        self.tr = tracer                               # trace.Tracer: protocol steps for TLC (PoolTrace.tla)

    def _log(self, op: str, u: int = -1, s: int = -1, x: int = 0):
        if self.tr is not None:
            self.tr(self.layer, op, int(u), int(s), int(x))

    # -- helpers (lock held) --------------------------------------------------------------
    def _reap(self):
        keep = []
        for s in self.retiring:
            ev = self.last_use[s]
            if ev is None or ev.query():
                self._release(s)
            else:
                keep.append(s)
        self.retiring = keep

    def _release(self, s: int, log: bool = True):
        if log:                                        # x: the grace period (last reader) has passed
            ev = self.last_use[s]
            self._log("Release", -1, s, int(ev is None or ev.query()))
        self.state[s], self.owner[s], self.pins[s] = FREE, -1, 0
        self.locked[s] = self.doomed[s] = False
        self.fence[s] = self.last_use[s] = None
        self.free.append(s)

    def _retire(self, s: int):
        self._log("Retire", -1, s)
        if self.bugs.eager_reuse:
            self._release(s)
        else:
            self.state[s] = RETIRING
            self.retiring.append(s)

    def _victim(self, protected: Set[int]) -> Optional[int]:
        ok = (self.state == READY) & (self.pins == 0) & ~self.locked
        cand = np.flatnonzero(ok)
        if len(cand) == 0:
            return None
        if protected:
            keep = np.fromiter((self.owner[s] not in protected for s in cand), bool, len(cand))
            cand = cand[keep]
            if len(cand) == 0:
                return None
        return int(cand[np.argmin(self.last_tick[cand])])

    def _take(self, protected: Set[int]) -> Optional[int]:
        self._reap()
        if not self.free:
            v = self._victim(protected)
            if v is None:
                return None
            del self.table[int(self.owner[v])]
            self._log("Evict", self.owner[v], v)
            self.evictions += 1
            self._retire(v)
            self._reap()
            if not self.free:
                return None
        return self.free.pop()

    def _fence_for(self, s: int) -> Optional[Fence]:
        """The fence a reader must wait on. On CUDA a READY slot's copy may be issued but not
        finished, so its fence still counts; on CPU READY means the copy is done."""
        if self.state[s] == READY and (not self.cuda or self.bugs.publish_early):
            return None
        return self.fence[s]

    # -- protocol ---------------------------------------------------------------------------
    def lookup_pin(self, pages: Iterable[int]) -> List[Tuple[int, Optional[Fence]]]:
        """Find each page's slot and pin it (rule 2). Returns (slot or -1, load fence) per page."""
        out = []
        with self.lock:
            for u in pages:
                s = self.table.get(u, -1)
                if s >= 0 and self.state[s] in (FILLING, READY):
                    if not self.bugs.toctou:
                        self.pins[s] += 1
                        self._log("LookupPin", u, s)
                    else:
                        self._log("Lookup", u, s)
                    out.append((s, self._fence_for(s)))
                else:
                    out.append((-1, None))
        return out

    def pin_late(self, slots: Iterable[int]):
        """Only with Bugs.toctou: the pin that rule 2 would have taken with the lookup."""
        with self.lock:
            for s in slots:
                if s >= 0:
                    self.pins[s] += 1
                    self._log("Pin", -1, s)

    def reserve(self, u: int, protected: Set[int], pin: bool) -> Tuple[int, Optional[Fence]]:
        """Claim a slot for page ``u`` and publish it as FILLING (rule 1). The caller has the
        link load it. Returns (-1, None) when every slot is pinned, locked or loading."""
        with self.lock:
            if u in self.table:                      # someone else is already loading it
                s = self.table[u]
                if pin:
                    self.pins[s] += 1
                self._log("ReserveHit", u, s, int(pin))
                return s, self._fence_for(s)
            s = self._take(protected)
            if s is None:
                return -1, None
            f = Fence()
            self.state[s] = READY if self.bugs.publish_early else FILLING
            self.owner[s], self.fence[s] = u, f
            self.pins[s] = 1 if pin else 0
            self.table[u] = s
            self._log("Reserve", u, s, int(pin))
            self.tick += 1
            self.last_tick[s] = self.tick
            return s, f

    def complete(self, s: int, u: int = -1, wrote: bool = True):
        """The link worker issued (CUDA) or finished (CPU) the copy of page ``u`` into slot ``s``."""
        with self.lock:
            self._log("Complete", u, s, int(wrote))
            if self.state[s] == FILLING:
                self.state[s] = READY
            if self.doomed[s] and self.pins[s] == 0:
                self._retire(s)

    def cancel(self, u: int, s: int, fence: Fence) -> bool:
        """Withdraw a prefetch that was never issued, unless a reader has pinned it."""
        with self.lock:
            if self.fence[s] is not fence or self.pins[s] > 0:
                return False
            if self.table.get(u) == s:
                del self.table[u]
            self._log("Cancel", u, s)
            self._release(s, log=False)
            fence.host.set()
            return True

    def unpin(self, slots: Iterable[int], use_event=None):
        """Readers are done with these slots; ``use_event`` follows their last read (rule 4)."""
        with self.lock:
            self.tick += 1
            for s in slots:
                if s < 0:
                    continue
                self.pins[s] = max(self.pins[s] - 1, 0)
                self._log("Unpin", -1, s)
                self.last_tick[s] = self.tick
                if use_event is not None:
                    self.last_use[s] = use_event
                if self.doomed[s] and self.pins[s] == 0 and self.state[s] == READY:
                    self._retire(s)

    def alloc_tail(self, u: int, protected: Set[int]) -> int:
        """A slot for a page that compute writes in place (the block being written)."""
        with self.lock:
            s = self._take(protected)
            if s is None:
                raise RuntimeError(f"layer {self.layer}: no T1 slot for a tail page; raise t1 capacity")
            self.state[s], self.owner[s], self.locked[s] = READY, u, True
            self.table[u] = s
            self._log("AllocTail", u, s)
            self.tick += 1
            self.last_tick[s] = self.tick
            return s

    def unlock(self, u: int):
        with self.lock:
            s = self.table.get(u)
            if s is not None:
                self.locked[s] = False
                self._log("Unlock", u, s)

    def drop(self, u: int):
        """The page is freed (its request finished). Its slot is retired once nobody reads it."""
        with self.lock:
            s = self.table.pop(u, None)
            if s is None:
                return
            self._log("Drop", u, s)
            self.locked[s] = False
            if self.state[s] == FILLING or self.pins[s] > 0:
                self.doomed[s] = True
            else:
                self._retire(s)

    def slot_of(self, u: int) -> int:
        return self.table.get(u, -1)

    # -- checks (tests and --check runs) -----------------------------------------------------
    def check_consistent(self):
        """The model's TableConsistent invariant plus the slot accounting."""
        with self.lock:
            for u, s in self.table.items():
                assert self.owner[s] == u, f"table points page {u} at slot {s} owned by {self.owner[s]}"
                assert self.state[s] in (FILLING, READY), f"published slot {s} in state {self.state[s]}"
            n_free = int((self.state == FREE).sum())
            assert n_free == len(self.free), "free list out of step with slot states"
            assert sorted(self.retiring) == sorted(np.flatnonzero(self.state == RETIRING).tolist())
