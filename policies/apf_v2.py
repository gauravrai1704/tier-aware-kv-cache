"""APF v2: Attention Pattern Forecasting with speculation and seeded history.

Design goals come from failure modes measured with APF-Bench (``apf_bench/``)
on real-model attention:

1. *History-only predictors get stuck.* A predictor that sees only the attention
   over blocks it kept never observes a dropped block again. APF v2 always
   spends part of its budget on a source that scores **every** block.
2. *Cold start.* Before the first decode step there is no history. APF v2 seeds
   its temporal estimate from the attention of the last prompt tokens. Prefill
   is dense, so this costs nothing extra (cf. SnapKV's observation window).
3. *Speculation must not need the KV it is trying to fetch.* Layer ``l``'s query
   is approximated from layer ``l-1``'s attention input passed through layer
   ``l``'s ``W_q`` (cf. InfiniGen). It is scored against a **key sketch**: ``r``
   of the ``D`` key channels per KV head, kept resident for every block
   (``r/D`` of the key memory). Channels are chosen at prefill in **RoPE pairs**
   ``(c, c + D/2)``, because RoPE rotates them together, ranked by
   E|q_c|·E|k_c| over the prompt's last queries. With ``sketch_channels=None``
   the full keys are used, which is the upper bound of this design.

Selection per (layer, KV head), for a budget of ``k`` blocks:
    forced:  attention-sink blocks and the block currently being written
    "quota"  (default) ceil(spec_share * free) slots by speculation, the rest
             by the temporal EMA (prefill-seeded), in disjoint slots.
    "max"    rank by max(speculated mass, EMA of observed mass). Ablation: the
             observed mass is renormalised over the kept blocks only, so it is
             inflated and crowds out speculation (measured on the dev set).
Either way a block that one source misses can still be picked up by the other.

The module only depends on numpy and torch and does not know about any serving
framework. ``apf_bench/sparse_eval.py`` drives it on a Hugging Face model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch


@dataclass
class APFv2Config:
    sketch_channels: Optional[int] = 16   # None = full keys (upper bound)
    combine: str = "quota"                # "quota": split slots; "max": rank by max(spec, temporal)
    spec_share: float = 0.5               # quota mode: share of the free budget given to speculation
    ema_alpha: float = 0.5
    sink_blocks: int = 1
    keep_recent: int = 1
    block_size: int = 16


def block_mass(probs: torch.Tensor, n_kv: int, group: int, bs: int, nb: int) -> torch.Tensor:
    """Token attention [Hq, N] -> per-KV-head block mass [Hkv, nb]."""
    hq, n = probs.shape
    p = torch.nn.functional.pad(probs, (0, nb * bs - n)).view(hq, nb, bs).sum(-1)
    return p.view(n_kv, group, nb).mean(1)


class APFv2:
    def __init__(self, cfg: APFv2Config, n_layers: int, n_kv: int,
                 seed: Optional[np.ndarray] = None,
                 key_abs_mean: Optional[Dict[int, np.ndarray]] = None,
                 query_abs_mean: Optional[Dict[int, np.ndarray]] = None):
        """
        seed          [L, Hkv, B] block mass of the last prompt queries (or None)
        key_abs_mean  layer -> [Hkv, D] mean |K| over the prompt, used to pick
                      the sketch channels (needed when sketch_channels is set)
        query_abs_mean layer -> [Hkv, D] mean |Q| of the last prompt queries
                      (averaged over each KV head's query group); optional
        """
        self.cfg, self.L, self.H = cfg, n_layers, n_kv
        self.ema: Optional[np.ndarray] = None if seed is None else seed.astype(np.float32).copy()
        self._cur: Optional[np.ndarray] = None
        self.channels: Dict[int, torch.Tensor] = {}
        if cfg.sketch_channels is not None:
            if not key_abs_mean:
                raise ValueError("sketch_channels needs key_abs_mean from prefill")
            for layer, kam in key_abs_mean.items():
                imp = kam * query_abs_mean[layer] if query_abs_mean and layer in query_abs_mean else kam
                self.channels[layer] = torch.from_numpy(rope_pair_channels(imp, cfg.sketch_channels))

    def sketch_bytes_fraction(self, head_dim: int) -> float:
        """Resident sketch size relative to the full KV cache (K and V)."""
        r = self.cfg.sketch_channels or head_dim
        return r / (2 * head_dim)

    # -- per-step bookkeeping ----------------------------------------------------
    def observe(self, layer: int, mass: np.ndarray):
        """Attention mass the (sparse) kernel actually computed, [Hkv, nb]."""
        if self._cur is None:
            b = mass.shape[-1] if self.ema is None else max(self.ema.shape[-1], mass.shape[-1])
            self._cur = np.zeros((self.L, self.H, b), np.float32)
        if mass.shape[-1] > self._cur.shape[-1]:
            self._cur = _grow(self._cur, mass.shape[-1])
        self._cur[layer, :, :mass.shape[-1]] = mass

    def end_step(self):
        if self._cur is None:
            return
        if self.ema is None:
            self.ema = self._cur
        else:
            b = max(self.ema.shape[-1], self._cur.shape[-1])
            a = self.cfg.ema_alpha
            self.ema = a * _grow(self._cur, b) + (1 - a) * _grow(self.ema, b)
        self._cur = None

    # -- scores ------------------------------------------------------------------
    def temporal(self, layer: int, nb: int) -> np.ndarray:
        out = np.zeros((self.H, nb), np.float32)
        if self.ema is not None:
            n = min(nb, self.ema.shape[-1])
            out[:, :n] = self.ema[layer, :, :n]
        return out

    @torch.no_grad()
    def speculate(self, layer: int, q_pred: torch.Tensor, keys: torch.Tensor, group: int,
                  scaling: float) -> np.ndarray:
        """q_pred [Hq, D] (layer l's query predicted one layer early), keys [Hkv, N, D]."""
        n_kv, n, d = keys.shape
        nb = math.ceil(n / self.cfg.block_size)
        if self.cfg.sketch_channels is None or layer not in self.channels:
            kr = keys.repeat_interleave(group, 0)
            logits = torch.einsum("hnd,hd->hn", kr, q_pred) * scaling
        else:
            idx = self.channels[layer]                                     # [Hkv, r]
            ks = torch.gather(keys, 2, idx[:, None, :].expand(n_kv, n, idx.shape[-1]))
            qs = torch.gather(q_pred.view(n_kv, group, d), 2,
                              idx[:, None, :].expand(n_kv, group, idx.shape[-1]))
            logits = torch.einsum("hnr,hgr->hgn", ks, qs).reshape(n_kv * group, n) * scaling
        probs = torch.softmax(logits, -1)
        return block_mass(probs, n_kv, group, self.cfg.block_size, nb).numpy()

    @torch.no_grad()
    def speculate_sketch(self, layer: int, q_pred: torch.Tensor, sketch: torch.Tensor, n_tokens: int,
                         group: int, scaling: float, as_tensor: bool = False):
        """Score a resident sketch [Hkv, >=N, r] (channels ``self.channels[layer]``) with q_pred [Hq, D].
        ``as_tensor``: return the block mass on the sketch's device (no host transfer)."""
        n_kv, _, r = sketch.shape
        d = q_pred.shape[-1]
        idx = self.channels[layer].to(q_pred.device)
        qs = torch.gather(q_pred.view(n_kv, group, d), 2, idx[:, None, :].expand(n_kv, group, r))
        logits = torch.einsum("hnr,hgr->hgn", sketch[:, :n_tokens].float(), qs.float())
        probs = torch.softmax(logits.reshape(n_kv * group, n_tokens) * scaling, -1)
        nb = math.ceil(n_tokens / self.cfg.block_size)
        if as_tensor:
            return block_mass(probs, n_kv, group, self.cfg.block_size, nb)
        return block_mass(probs.cpu(), n_kv, group, self.cfg.block_size, nb).numpy()

    # -- selection -----------------------------------------------------------------
    def select(self, spec: Optional[np.ndarray], temporal: np.ndarray, nb: int, k: int) -> np.ndarray:
        """Keep-mask [Hkv, nb] with k blocks per head (fewer only if nb < k)."""
        cfg = self.cfg
        k = max(1, min(nb, k))
        keep = np.zeros((self.H, nb), bool)
        forced = list(range(min(cfg.sink_blocks, nb))) + list(range(max(0, nb - cfg.keep_recent), nb))
        keep[:, forced[:k]] = True
        free = k - int(keep[0].sum())
        if free <= 0:
            return keep
        if cfg.combine == "max":
            score = temporal if spec is None else np.maximum(spec, temporal)
            for h in range(self.H):
                _take(keep[h], score[h], free)
            return keep
        n_spec = math.ceil(cfg.spec_share * free) if spec is not None else 0
        for h in range(self.H):
            chosen = keep[h]
            if n_spec:
                _take(chosen, spec[h], n_spec)
            # temporal fills the rest; ties (unobserved blocks) are broken by speculation
            tie = spec[h] * 1e-6 if spec is not None else 0.0
            _take(chosen, temporal[h] + tie, k - int(chosen.sum()))
        return keep


def rope_pair_channels(importance: np.ndarray, r: int) -> np.ndarray:
    """Pick r channels per head as r/2 rotate-half RoPE pairs (c, c + D/2). [H, D] -> [H, r]"""
    h, d = importance.shape
    half = d // 2
    n_pairs = max(1, min(half, r // 2))
    pair_imp = importance[:, :half] + importance[:, half:]
    top = np.argsort(-pair_imp, -1, kind="stable")[:, :n_pairs]
    return np.sort(np.concatenate([top, top + half], -1), -1)


def _take(chosen: np.ndarray, score: np.ndarray, n: int):
    if n <= 0:
        return
    s = np.where(chosen, -np.inf, np.nan_to_num(score, nan=-1e30))
    idx = np.argsort(-s, kind="stable")[:n]
    chosen[idx[np.isfinite(s[idx])]] = True


def _grow(x: np.ndarray, b: int) -> np.ndarray:
    if x.shape[-1] >= b:
        return x
    out = np.zeros(x.shape[:-1] + (b,), x.dtype)
    out[..., :x.shape[-1]] = x
    return out
