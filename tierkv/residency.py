"""Residency policies: which KV blocks stay in the fast tier (T1).

The unit is a *page*: one block of one KV head (or of all heads, with block
paging). Page id ``u = block * G + group``. Every policy answers three
questions for one layer's T1 pool:

* ``initial(layer, nb, G, seed)``: after prefill, which prompt pages to load
  into T1 first (the phase-boundary restore of the ICDCIT design)
* ``admit(layer, page)``: after a page had to be fetched from T2, should it
  be cached in T1 (and evict something), or only streamed for this step?
* ``victim(layer, resident, protected)``: which resident page to evict

``observe`` receives, once per decode step and layer, the attention mass the
kernel actually put on the pages it read, and which of them were T1 misses.

Policies
--------
``lru``  recency (the baseline of vLLM-style offloading)
``aol``  the ICDCIT PACT-KV policy: AOL = EMA(stall / (accesses x MLP)) with
         the paper's per-tier latencies (1 us / 80 us), AOL-gated promotion
         (theta = 0.4 and above the minimum resident AOL), lowest-AOL demotion
``pac``  PACT-style (Hadian et al., ASPLOS'26) transplanted to KV blocks: the
         step's measured slow-tier cost is attributed to the missed blocks in
         proportion to their attention mass and accumulated (PAC). Promotion is
         by high PAC, and demotion is eager LRU.
``apf``  APF v2: keep what the predictor expects to be attended next; evict the
         block with the lowest temporal (EMA) attention outside the prediction.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


class Residency:
    name = "base"

    def __init__(self, n_layers: int):
        self.L = n_layers
        self.step = 0
        self.last_use: List[Dict[int, int]] = [dict() for _ in range(n_layers)]
        self.resident_of = lambda layer: []                     # set by the runtime

    def initial(self, layer: int, nb: int, G: int, seed: Optional[np.ndarray] = None) -> List[int]:
        """Prompt pages in the order they should be loaded into T1 (default: most recent first)."""
        return [b * G + gi for b in range(nb - 1, -1, -1) for gi in range(G)]

    def admit(self, layer: int, block: int) -> bool:
        return True

    def victim(self, layer: int, resident: Sequence[int], protected: set) -> Optional[int]:
        cands = [b for b in resident if b not in protected]
        if not cands:
            return None
        lu = self.last_use[layer]
        return min(cands, key=lambda b: (lu.get(b, -1), b))

    def observe(self, layer: int, blocks: np.ndarray, mass: np.ndarray, missed: np.ndarray,
                miss_cost: float):
        """blocks = page ids [n], mass [n], missed [n] bool, miss_cost = this step's slow-tier cost (bytes)."""
        lu = self.last_use[layer]
        for b in blocks.tolist():
            lu[b] = self.step

    def end_step(self):
        self.step += 1


class LRU(Residency):
    name = "lru"


class AOL(Residency):
    """The ICDCIT PACT-KV policy (Sec. 3.1 of the camera-ready), with its published constants."""
    name = "aol"
    T1_US, T2_US, ALPHA, THETA = 1.0, 80.0, 0.8, 0.4

    def __init__(self, n_layers: int):
        super().__init__(n_layers)
        self.aol: List[Dict[int, float]] = [defaultdict(float) for _ in range(n_layers)]
        self.count: List[Dict[int, int]] = [defaultdict(int) for _ in range(n_layers)]

    def observe(self, layer, blocks, mass, missed, miss_cost):
        super().observe(layer, blocks, mass, missed, miss_cost)
        a, c = self.aol[layer], self.count[layer]
        for b, m in zip(blocks.tolist(), missed.tolist()):
            c[b] += 1
            raw = (self.T2_US if m else self.T1_US) / self.T2_US          # normalised to [0, 1], MLP = 1
            a[b] = self.ALPHA * a[b] + (1 - self.ALPHA) * raw

    def admit(self, layer, block):
        a = self.aol[layer]
        if a[block] < self.THETA:
            return False
        resident_min = min((a[b] for b in self.resident_of(layer)), default=0.0)
        return a[block] > resident_min

    def victim(self, layer, resident, protected):
        cands = [b for b in resident if b not in protected]
        if not cands:
            return None
        a = self.aol[layer]
        return min(cands, key=lambda b: (a[b], self.last_use[layer].get(b, -1)))

class PAC(Residency):
    """PACT's criticality-first policy (ASPLOS'26) mapped onto KV blocks.

    PACT attributes the measured slow-tier stall S of a sampling window to the
    sampled slow-tier pages in proportion to their access share, and accumulates
    it (alpha = 1, no cooling). Here a window is one decode step of one layer,
    S is the cost of that step's T2 fetches, and a block's "access share" is the
    attention mass it received. Promotion: a fetched block is cached when its
    PAC is in the top ``promote_quantile`` of PAC values seen (PACT promotes the
    top 1-5% bin). Demotion: LRU (PACT's eager demotion uses the kernel LRU).
    """
    name = "pac"

    def __init__(self, n_layers: int, promote_quantile: float = 0.95):
        super().__init__(n_layers)
        self.pac: List[Dict[int, float]] = [defaultdict(float) for _ in range(n_layers)]
        self.q = promote_quantile

    def observe(self, layer, blocks, mass, missed, miss_cost):
        super().observe(layer, blocks, mass, missed, miss_cost)
        if not missed.any() or miss_cost <= 0:
            return
        share = mass * missed
        tot = share.sum()
        if tot <= 0:
            share, tot = missed.astype(np.float64), float(missed.sum())
        p = self.pac[layer]
        for b, s in zip(blocks.tolist(), (miss_cost * share / tot).tolist()):
            if s:
                p[b] += s

    def admit(self, layer, block):
        p = self.pac[layer]
        if len(p) < 4:
            return True
        return p[block] >= np.quantile(np.fromiter(p.values(), float), self.q)


class APFResidency(Residency):
    """Residency driven by APF v2's prediction (set by the runtime before each layer runs).

    Keep the pages predicted for the next step; among the rest, evict the one
    with the lowest predicted score (temporal EMA, plus speculation in exact
    mode), breaking ties by recency.
    """
    name = "apf"

    def __init__(self, n_layers: int):
        super().__init__(n_layers)
        self.predicted: List[set] = [set() for _ in range(n_layers)]
        self.score: List[Optional[np.ndarray]] = [None] * n_layers

    def initial(self, layer, nb, G, seed=None):
        if seed is None:
            return super().initial(layer, nb, G)
        hpu = seed.shape[0] // G
        s = seed[:, :nb].reshape(G, hpu, nb).sum(1)             # [G, nb]
        pages = [b * G + gi for b in range(nb - 1, -1, -1) for gi in range(G)]
        return sorted(pages, key=lambda u: -s[u % G, u // G])  # highest prefill attention first

    def victim(self, layer, resident, protected):
        cands = [u for u in resident if u not in protected and u not in self.predicted[layer]]
        if not cands:
            cands = [u for u in resident if u not in protected]
        if not cands:
            return None
        sc = self.score[layer]
        lu = self.last_use[layer]
        return min(cands, key=lambda u: (sc[u] if sc is not None and u < len(sc) else 0.0, lu.get(u, -1)))


RESIDENCY = {"lru": LRU, "aol": AOL, "pac": PAC, "apf": APFResidency}
