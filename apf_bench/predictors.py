"""KV-block predictors, all replayed on the same real-attention traces.

A predictor gives a score for every (layer, kv-head, block) at decode step ``t``.
The evaluator keeps the top-``k`` blocks resident. Predictors differ in *when*
their information becomes available, which sets how much time there is to hide
a PCIe transfer:

=============  ==============================================================
horizon        meaning
=============  ==============================================================
``oracle``     knows step t's true attention (upper bound, not realisable)
``d steps``    uses only attention observed up to step t-d: a transfer can
               start d decode steps (d x TPOT) ahead
``1 layer``    available while layer l-1 runs: one layer of compute to hide
               the transfer (InfiniGen-style)
``same-step``  needs layer l's own query: selection happens at the last moment
               and only works if the selected blocks can be read without
               waiting (Quest keeps all KV on the GPU)
=============  ==============================================================
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

import numpy as np


def _recency_prior(nb: int, B: int, sink: int = 1) -> np.ndarray:
    """StreamingLLM: attention sinks first, then the most recent blocks."""
    s = np.full(B, -np.inf, np.float32)
    s[:nb] = np.arange(nb, dtype=np.float32) / max(nb, 1)
    s[:min(sink, nb)] = 2.0
    return s


class Predictor:
    name = "base"
    horizon = "d steps"
    kind = "mass"          # "mass": scores are attention mass (summable); else ranked

    def reset(self, trace: dict):
        self.tr = trace
        self.L, self.H, self.B = trace["mass"].shape[1:]

    def scores(self, t: int, d: int) -> np.ndarray:   # -> [L, H, B]
        raise NotImplementedError

    def _fallback(self, t: int) -> np.ndarray:
        nb = int(self.tr["nblocks"][t])
        return np.broadcast_to(_recency_prior(nb, self.B), (self.L, self.H, self.B)).copy()


class Oracle(Predictor):
    name, horizon = "oracle", "oracle"

    def scores(self, t, d):
        return self.tr["mass"][t]


class SinkWindow(Predictor):
    """StreamingLLM (Xiao et al., ICLR 2024): sinks plus a recent window."""
    name, kind = "sink_window", "rank"

    def scores(self, t, d):
        return self._fallback(t)


class PrevStep(Predictor):
    """Reuse the attention observed d steps ago."""
    name = "prev_step"

    def scores(self, t, d):
        return self.tr["mass"][t - d] if t - d >= 0 else self._fallback(t)


class EMA(Predictor):
    name = "ema"

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.name = f"ema_{alpha:g}"

    def reset(self, trace):
        super().reset(trace)
        m = trace["mass"]
        self.ema = np.zeros_like(m)
        acc = np.zeros_like(m[0])
        for s in range(len(m)):
            acc = self.alpha * m[s] + (1 - self.alpha) * acc if s else m[s].copy()
            self.ema[s] = acc

    def scores(self, t, d):
        return self.ema[t - d] if t - d >= 0 else self._fallback(t)


class H2O(Predictor):
    """Heavy-Hitter Oracle (Zhang et al., NeurIPS 2023): cumulative attention.

    Note: the trace holds decode attention only, so prefill attention is not part of
    the accumulator (the original H2O also accumulates prefill).
    """
    name = "h2o_cumulative"

    def reset(self, trace):
        super().reset(trace)
        self.cum = np.cumsum(trace["mass"], axis=0)

    def scores(self, t, d):
        return self.cum[t - d] if t - d >= 0 else self._fallback(t)


class Quest(Predictor):
    """Quest (Tang et al., ICML 2024): query-aware min/max-key upper bound."""
    name, horizon, kind = "quest", "same-step", "rank"

    def scores(self, t, d):
        return self.tr["quest"][t]


class CrossLayer(Predictor):
    """InfiniGen-style: layer l predicted from layer l-1's attention input.

    Layer 0 has no previous layer and falls back to the previous step's attention.
    """
    name, horizon = "xlayer_speculation", "1 layer"

    def scores(self, t, d):
        s = self.tr["xlayer"][t].copy()
        s[0] = self.tr["mass"][t - 1][0] if t >= 1 else self._fallback(t)[0]
        return s


class LegacyAPF(Predictor):
    """The APF from the ICDCIT paper (policies/speculative_prefetcher.py), unchanged.

    It keeps one score per block, so it is fed the block mass averaged over all
    layers and heads and its prediction is broadcast back to every (layer, head).
    The prediction made after observing step s is used for step s + d.
    """
    name, kind = "legacy_apf", "rank"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def reset(self, trace):
        super().reset(trace)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if root not in sys.path:
            sys.path.insert(0, root)
        from policies.speculative_prefetcher import AttentionPatternForecaster

        np.random.seed(self.seed)
        self.apf = AttentionPatternForecaster(request_id=0, block_ids=list(range(self.B)))
        m = trace["mass"].mean(axis=(1, 2))                  # [T, B]
        self.pred = np.stack([self.apf.observe(m[s]).predicted_attention for s in range(len(m))])

    def scores(self, t, d):
        if t - d < 0:
            return self._fallback(t)
        return np.broadcast_to(self.pred[t - d], (self.L, self.H, self.B)).copy()


def default_predictors():
    return [Oracle(), SinkWindow(), PrevStep(), EMA(0.5), H2O(), LegacyAPF(), CrossLayer(), Quest()]


PREDICTORS: Dict[str, type] = {p.name: type(p) for p in default_predictors()}
