"""Published sparse-attention / KV-offloading selectors, re-implemented on the tierkv data plane.

Every method runs inside the same runtime, with the same attention budget
(``ceil(budget * n_blocks)`` blocks per (layer, KV head), plus the sink block
and the current block), the same T1 pool and the same byte accounting. Only
the selection rule, the metadata kept in T1, and (for ShadowKV) what crosses
the link differ. Each class lists where it departs from the original.

* **Quest** (Tang et al., ICML'24): per page, per-channel min/max of keys.
  Score = upper bound of q.k over the page box, per query head; top-k pages.
  Uses the current query, so nothing can be prefetched: every non-resident
  selected page is a demand fetch.
* **ArkVale** (Chen et al., NeurIPS'24): page digests (bounding cuboid),
  pages evicted to host memory and recalled when their estimated importance
  ranks in the top-k. Estimator ``cuboid-max`` (= Quest's bound) or
  ``cuboid-mean`` (q . box centre). Original page size is 32; run it with
  ``--block-size 32`` for fidelity.
* **InfiniGen** (Lee et al., OSDI'24): layer l's attention is speculated
  during layer l-1 from layer l-1's input, with a *skewed partial* query/key:
  queries and keys are rotated by the SVD basis of the queries, and the
  ``partial_ratio`` channels with the largest query magnitude are kept. The
  partial key cache lives in T1, and the selected KV is prefetched from host
  memory. Departures: the skew is fitted online on the prompt's own queries
  (not offline on a calibration set); selection is top-k blocks at the shared
  budget (the original uses a score threshold, with tokens as the unit).
* **ShadowKV** (Sun et al., ICML'25): pre-RoPE keys are stored as a low-rank
  factorisation in T1 and **only values** are offloaded. Chunk landmarks (mean
  post-RoPE key over ``chunk`` tokens) pick the top-k chunks with the current
  query. Outlier chunks (lowest key-to-landmark cosine) and the local window
  stay resident. Selected keys are rebuilt from the factors and re-rotated.
  Departures: chunk scores are summed to our 16-token pages; the outlier count
  is a share of chunks (``outlier_ratio``), not a fixed 48.

Constants marked "paper" come from the papers' default settings, and should be
checked against the official code before the journal submission.
"""

from __future__ import annotations

import math
import sys
from typing import Dict, List, Optional

import numpy as np
import torch

from policies.apf_v2 import block_mass


def _topk(score: np.ndarray, k: int) -> np.ndarray:
    sel = np.zeros(score.shape, bool)
    k = min(k, score.shape[-1])
    np.put_along_axis(sel, np.argsort(-score, -1, kind="stable")[:, :k], True, -1)
    return sel


class Selector:
    name = "base"
    predictive = False          # can select from a speculated query one layer early (=> prefetchable)
    value_only = False          # ShadowKV: prompt keys rebuilt in T1, only values move

    def __init__(self, rt, **kw):
        self.rt = rt
        self.L, self.n_kv, self.d, self.g = rt.L, rt.n_kv, rt.d, rt.g
        self.bs, self.dev = rt.cfg.block_size, rt.cfg.t1_device
        self.max_tok = rt.max_blocks * self.bs

    def prefill(self, layer, q: torch.Tensor, k: torch.Tensor, k_pre: Optional[torch.Tensor]):
        """q [Hq, n, D], k [Hkv, n, D] (post-RoPE), k_pre [n, Hkv*D] (pre-RoPE) or None."""

    def append(self, layer, k: torch.Tensor, pos: int):
        """k [Hkv, D] post-RoPE key of the new token at position ``pos``."""

    def select(self, layer, q: torch.Tensor, nb: int, k: int, scaling: float) -> np.ndarray:
        raise NotImplementedError

    def metadata_bytes(self) -> int:
        return 0

    def _elt(self):
        return torch.finfo(self.rt.dtype).bits // 8


class Quest(Selector):
    name = "quest"

    def __init__(self, rt, estimator: str = "cuboid-max", **kw):
        super().__init__(rt)
        self.est = estimator
        self.kmin = [None] * self.L
        self.kmax = [None] * self.L
        self.n = [0] * self.L

    def prefill(self, layer, q, k, k_pre):
        n_kv, n, d = k.shape
        nb = math.ceil(n / self.bs)
        pad = nb * self.bs - n
        kp = torch.nn.functional.pad(k.float(), (0, 0, 0, pad)).view(n_kv, nb, self.bs, d)
        valid = (torch.arange(nb * self.bs, device=k.device) < n).view(nb, self.bs)[None, :, :, None]
        mn = torch.full((n_kv, self.rt.max_blocks, d), float("inf"), device=self.dev)
        mx = torch.full((n_kv, self.rt.max_blocks, d), float("-inf"), device=self.dev)
        mn[:, :nb] = kp.masked_fill(~valid, float("inf")).amin(2).to(self.dev)
        mx[:, :nb] = kp.masked_fill(~valid, float("-inf")).amax(2).to(self.dev)
        self.kmin[layer], self.kmax[layer], self.n[layer] = mn, mx, n

    def append(self, layer, k, pos):
        b = pos // self.bs
        kf = k.float().to(self.dev)
        self.kmin[layer][:, b] = torch.minimum(self.kmin[layer][:, b], kf)
        self.kmax[layer][:, b] = torch.maximum(self.kmax[layer][:, b], kf)
        self.n[layer] = pos + 1

    def select(self, layer, q, nb, k, scaling):
        mn, mx = self.kmin[layer][:, :nb], self.kmax[layer][:, :nb]           # [Hkv, nb, D]
        qh = q.float().view(self.n_kv, self.g, 1, self.d)
        if self.est == "cuboid-mean":
            s = (qh * ((mn + mx) / 2)[:, None]).sum(-1)
        else:
            s = torch.maximum(qh * mn[:, None], qh * mx[:, None]).sum(-1)    # [Hkv, g, nb]
        s = s.amax(1)                                                         # GQA: max over query heads
        return _topk(s.cpu().numpy(), k)

    def metadata_bytes(self):
        return 2 * self.L * self.n_kv * math.ceil(self.n[0] / self.bs) * self.d * self._elt()


class ArkVale(Quest):
    name = "arkvale"


class InfiniGen(Selector):
    name = "infinigen"
    predictive = True

    def __init__(self, rt, partial_ratio: float = 0.3, **kw):                # paper: partial weight ratio 0.3
        super().__init__(rt)
        self.r = max(1, math.ceil(partial_ratio * self.d))
        self.rot: List[Optional[torch.Tensor]] = [None] * self.L             # [Hkv, D, r]
        self.pk: List[Optional[torch.Tensor]] = [None] * self.L              # [Hkv, max_tok, r]
        self.n = [0] * self.L

    def prefill(self, layer, q, k, k_pre):
        n_kv, n, d = k.shape
        qs = q.float().view(n_kv, self.g, n, d)
        idx = torch.linspace(0, n - 1, min(n, 512), device=q.device).long()     # sample of prompt queries
        rots = []
        for h in range(n_kv):
            m = qs[h][:, idx].reshape(-1, d)
            _, _, vh = torch.linalg.svd(m, full_matrices=False)               # skew: Q' = Q V
            V = vh.T                                                         # [D, D]
            mag = (m @ V).abs().sum(0)
            ch = torch.argsort(mag, descending=True)[:self.r]
            rots.append(V[:, ch])
        R = torch.stack(rots).to(self.dev)                                   # [Hkv, D, r]
        pk = torch.zeros((n_kv, self.max_tok, self.r), dtype=self.rt.dtype, device=self.dev)
        pk[:, :n] = torch.einsum("hnd,hdr->hnr", k.float().to(self.dev), R).to(self.rt.dtype)
        self.rot[layer], self.pk[layer], self.n[layer] = R, pk, n

    def append(self, layer, k, pos):
        self.pk[layer][:, pos] = torch.einsum("hd,hdr->hr", k.float().to(self.dev), self.rot[layer]).to(self.rt.dtype)
        self.n[layer] = pos + 1

    def select(self, layer, q, nb, k, scaling):
        n = self.n[layer]
        qh = q.float().view(self.n_kv, self.g, self.d).to(self.dev)
        qp = torch.einsum("hgd,hdr->hgr", qh, self.rot[layer])
        logits = torch.einsum("hgr,hnr->hgn", qp, self.pk[layer][:, :n].float()) * scaling
        probs = torch.softmax(logits.reshape(self.n_kv * self.g, n), -1)
        mass = block_mass(probs.cpu(), self.n_kv, self.g, self.bs, nb).numpy()
        return _topk(mass, k)

    def metadata_bytes(self):
        return self.L * self.n_kv * self.n[0] * self.r * self._elt()


class ShadowKV(Selector):
    name = "shadowkv"
    value_only = True

    def __init__(self, rt, rank_ratio: float = 160 / 1024, chunk: int = 8,     # paper: rank 160 at Hkv*D=1024, chunk 8
                 outlier_ratio: float = 48 / 16384, **kw):                     # paper: 48 outlier chunks at 128K
        super().__init__(rt)
        self.rank = max(1, math.ceil(rank_ratio * self.n_kv * self.d))
        self.chunk = chunk
        self.outlier_ratio = outlier_ratio
        self.A = [None] * self.L          # [n_prompt, rank]
        self.B = [None] * self.L          # [rank, Hkv*D]
        self.land = [None] * self.L       # [Hkv, n_chunks, D]
        self.outliers: List[Optional[np.ndarray]] = [None] * self.L    # bool [Hkv, nb_prompt]
        self.n_prompt = 0
        self.full_prompt_blocks = 0

    def prefill(self, layer, q, k, k_pre):
        if k_pre is None:
            raise RuntimeError("ShadowKV needs pre-RoPE keys (k_proj hook)")
        n_kv, n, d = k.shape
        U, S, Vh = torch.linalg.svd(k_pre.float(), full_matrices=False)
        r = min(self.rank, S.shape[0])
        self.A[layer] = (U[:, :r] * S[:r]).to(self.dev)
        self.B[layer] = Vh[:r].to(self.dev)
        nc = n // self.chunk
        kc = k[:, :nc * self.chunk].float().view(n_kv, nc, self.chunk, d)
        land = kc.mean(2)
        self.land[layer] = land.to(self.dev)
        cos = torch.nn.functional.cosine_similarity(kc, land[:, :, None], dim=-1).amin(-1)   # [Hkv, nc]
        n_out = max(1, math.ceil(self.outlier_ratio * nc))
        nbp = math.ceil(n / self.bs)
        out = np.zeros((n_kv, nbp), bool)
        worst = torch.argsort(cos, -1)[:, :n_out].cpu().numpy()
        np.put_along_axis(out, worst * self.chunk // self.bs, True, -1)
        self.outliers[layer] = out
        self.n_prompt = n
        self.full_prompt_blocks = n // self.bs

    def lowrank_block(self, b: int) -> bool:
        return b < self.full_prompt_blocks

    def select(self, layer, q, nb, k, scaling):
        land = self.land[layer]
        nc = land.shape[1]
        logits = torch.einsum("hgd,hcd->hgc", q.float().view(self.n_kv, self.g, self.d).to(self.dev), land) * scaling
        probs = torch.softmax(logits, -1).mean(1).cpu().numpy()                # [Hkv, nc]
        blk = (np.arange(nc) * self.chunk) // self.bs
        score = np.zeros((self.n_kv, nb))
        np.add.at(score, (slice(None), blk), probs)
        pb = self.full_prompt_blocks
        sel = np.zeros((self.n_kv, nb), bool)
        sel[:, :pb] = _topk(score[:, :pb], k)
        o = self.outliers[layer]
        sel[:, :o.shape[1]] |= o
        sel[:, pb:] = True                                                    # local window: generated tokens
        return sel

    @torch.no_grad()
    def rebuild_keys(self, layer: int, blocks: np.ndarray, heads: np.ndarray, hpu: int) -> torch.Tensor:
        """Post-RoPE keys of pages (block b, heads [h0, h0+hpu)) -> [m, hpu, bs, D]."""
        m, bs, d = len(blocks), self.bs, self.d
        tok = torch.from_numpy(blocks).to(self.dev)[:, None] * bs + torch.arange(bs, device=self.dev)[None]
        kp = (self.A[layer][tok.reshape(-1)] @ self.B[layer]).view(m, bs, self.n_kv, d)
        hsel = torch.from_numpy(heads).to(self.dev)[:, None] + torch.arange(hpu, device=self.dev)[None]   # [m, hpu]
        kp = kp.gather(2, hsel[:, None, :, None].expand(m, bs, hpu, d)).permute(0, 2, 1, 3)               # [m, hpu, bs, D]
        cos, sin = self.rt.rotary(kp, tok.reshape(1, -1))                      # [1, m*bs, D]
        cos = cos.view(m, 1, bs, d).to(kp.dtype)
        sin = sin.view(m, 1, bs, d).to(kp.dtype)
        rope = sys.modules[type(self.rt.attn[layer]).__module__]
        out = kp * cos + rope.rotate_half(kp) * sin
        return out.to(self.rt.dtype)

    def metadata_bytes(self):
        e = self._elt()
        n = self.n_prompt
        a = self.L * n * self.rank * e
        b = self.L * self.rank * self.n_kv * self.d * e
        land = self.L * self.n_kv * (n // self.chunk) * self.d * e
        return a + b + land


BASELINES = {"quest": Quest, "arkvale": ArkVale, "infinigen": InfiniGen, "shadowkv": ShadowKV}


def metadata_fraction(selector: str, residency: str, d: int, n_kv: int, block_size: int, sketch: int) -> float:
    """T1 metadata as a share of the full KV cache (for equal-memory comparisons)."""
    f = 0.0
    if selector in ("apf_v2", "apf_v2v"):
        f = sketch / (2 * d)
    elif selector in ("quest", "arkvale"):
        f = 1.0 / block_size
    elif selector == "infinigen":
        f = math.ceil(0.3 * d) / (2 * d)
    elif selector == "shadowkv":
        f = math.ceil(160 / 1024 * n_kv * d) / (2 * n_kv * d) + 1.0 / (2 * 8)
    if residency == "apf" and selector not in ("apf_v2", "apf_v2v"):
        f += sketch / (2 * d)
    return f
