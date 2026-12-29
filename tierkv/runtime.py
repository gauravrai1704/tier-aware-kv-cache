"""tierkv runtime: a real two-tier paged KV cache for Hugging Face decoder models.

Data plane
----------
* Per layer, the KV cache is split into **pages**. A page is ``block_size``
  tokens of one KV head (``page="head"``, the default) or of all KV heads
  (``page="block"``, kept as an ablation). **T2** holds every page in a pinned
  host buffer and is the backing store, kept current by write-through. **T1**
  is a fixed pool on the accelerator with room for ``t1_blocks`` blocks'
  worth of pages (the same bytes in both paging modes). It is the only KV the
  accelerator holds, so its size is the VRAM budget.
* The pages being written (the tail block) are always in T1.
* Decode attention for layer ``l`` reads the pages it needs from T1. Missing
  pages are copied T2 -> T1 in one batched copy through pinned staging (a
  synchronous miss, i.e. a stall). The residency policy then decides whether to
  cache them, evicting something else.
* Prefetch: while layer ``l`` runs, the pages predicted for layer ``l+1`` are
  copied on a separate CUDA stream. A page whose copy has not finished when it
  is needed counts as *late*, and the compute stream waits for it.

Why head paging: each KV head selects its own blocks. With block paging, the
union over heads is moved and held, which grows with the number of KV heads.
With head paging, the traffic is exactly what was selected.

Modes
-----
``exact``   attention over all pages; output identical to an ordinary cache.
``sparse``  each (layer, KV head) attends to ``ceil(budget * n_blocks)``
            blocks (plus the sink and the current block) chosen by a selector:
            ``apf_v2``, ``ema`` (history only), the published baselines
            ``infinigen``, ``quest``, ``arkvale``, ``shadowkv`` (tierkv/baselines.py),
            or ``oracle`` (diagnostic: it reads every key, so a real system
            could not run it).

On a machine without a GPU both tiers are CPU memory. Correctness and all
transfer and hit counters are real; times are not representative of PCIe.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from transformers.cache_utils import Cache, CacheLayerMixin  # noqa: E402

from policies.apf_v2 import APFv2, APFv2Config, block_mass  # noqa: E402
from tierkv.baselines import BASELINES  # noqa: E402
from tierkv.residency import RESIDENCY, APFResidency  # noqa: E402

_ACTIVE: Optional["TieredKV"] = None
# apf_v2:  select from the query predicted one layer early (prefetchable)
# apf_v2v: predict-then-verify. Prefetch from the prediction, then re-select with the real query
#          against the resident key sketch (compute only, no transfer); mispredicted pages are demand misses.
APF_SELECTORS = ("apf_v2", "apf_v2v")
SEED_WINDOW = 16


@dataclass
class TierConfig:
    t1_blocks: int                         # T1 capacity per layer, in blocks (all heads) of pages
    mode: str = "exact"                    # exact | sparse
    budget: float = 0.05                   # sparse: share of blocks each (layer, KV head) attends
    selector: str = "apf_v2"               # sparse: apf_v2 | apf_v2v | ema | oracle | infinigen | quest | arkvale | shadowkv
    residency: str = "lru"                 # lru | aol | pac | apf
    page: str = "head"                     # head | block
    sketch_channels: int = 32              # APF v2 key sketch channels per head
    prefetch: bool = True                  # issue predicted copies one layer early
    block_size: int = 16
    t1_device: str = "cuda" if torch.cuda.is_available() else "cpu"
    t2_device: str = "cpu"

    def label(self) -> str:
        if self.mode == "exact":
            return f"exact/{self.residency}/{self.page}"
        return f"sparse{self.budget:g}/{self.selector}/{self.residency}/{self.page}"


@dataclass
class Stats:
    steps: int = 0
    needed: int = 0            # page reads by decode attention
    hits: int = 0              # ... served from T1 (resident or prefetched)
    misses: int = 0            # ... fetched synchronously from T2 (stall)
    late_prefetch: int = 0     # prefetched, but the copy had not finished (CUDA only)
    prefetch_issued: int = 0
    prefetch_used: int = 0
    prefetch_wasted: int = 0   # evicted before first use
    h2d_bytes: int = 0         # T2 -> T1 during decode (misses + prefetch)
    miss_bytes: int = 0        # ... of which synchronous
    fill_bytes: int = 0        # T2 -> T1 at the prefill -> decode boundary
    d2h_bytes: int = 0         # write-through of new KV to T2
    ttft_s: float = 0.0
    decode_s: float = 0.0
    oracle_reads: int = 0      # diagnostic reads a real system could not make

    def summary(self) -> dict:
        tok = max(self.steps, 1)
        return {
            "hit_rate": self.hits / max(self.needed, 1),
            "misses_per_token": self.misses / tok,
            "pages_read_per_token": self.needed / tok,
            "h2d_MB_per_token": self.h2d_bytes / tok / 2**20,
            "stall_MB_per_token": self.miss_bytes / tok / 2**20,
            "fill_MB": self.fill_bytes / 2**20,
            "prefetch_issued": self.prefetch_issued,
            "prefetch_precision": self.prefetch_used / max(self.prefetch_issued, 1),
            "prefetch_wasted": self.prefetch_wasted,
            "late_prefetch": self.late_prefetch,
            "ttft_ms": self.ttft_s * 1e3,
            "tpot_ms": self.decode_s / tok * 1e3,
            "oracle_reads": self.oracle_reads,
        }


class LayerPool:
    """Pages of one layer. Page id u = block * G + group; a group holds ``hpu`` KV heads."""

    def __init__(self, cfg: TierConfig, n_kv: int, G: int, d: int, dtype, max_blocks: int, pin: bool):
        bs, hpu = cfg.block_size, n_kv // G
        self.t2_k = torch.zeros((max_blocks, n_kv, bs, d), dtype=dtype, device=cfg.t2_device, pin_memory=pin)
        self.t2_v = torch.zeros_like(self.t2_k, pin_memory=pin) if pin else torch.zeros_like(self.t2_k)
        # page view of T2: [max_blocks * G, hpu, bs, d]
        self.t2_kp = self.t2_k.view(max_blocks * G, hpu, bs, d)
        self.t2_vp = self.t2_v.view(max_blocks * G, hpu, bs, d)
        slots = cfg.t1_blocks * G
        self.t1_k = torch.zeros((slots, hpu, bs, d), dtype=dtype, device=cfg.t1_device)
        self.t1_v = torch.zeros_like(self.t1_k)
        self.slot_of: Dict[int, int] = {}
        self.free: List[int] = list(range(slots))
        self.length = 0
        self.inflight: Dict[int, object] = {}       # page -> cuda event
        self.prefetched: Set[int] = set()           # prefetched, not yet used
        self.sketch: Optional[torch.Tensor] = None  # [Hkv, max_tokens, r] in T1
        self.seed: Optional[np.ndarray] = None      # [Hkv, nb] prefill attention

    @property
    def n_blocks(self) -> int:
        return math.ceil(self.length / self.t2_k.shape[2])


class TieredLayer(CacheLayerMixin):
    """transformers cache layer whose storage is the tiered pool of one layer."""

    is_compileable = False
    is_sliding = False
    is_croppable = False
    supports_early_init = False

    def __init__(self, rt: "TieredKV", layer: int):
        super().__init__()
        self.rt, self.layer = rt, layer
        self.is_initialized = True

    def lazy_initialization(self, key_states, value_states):
        pass

    def update(self, key_states, value_states, *args, **kwargs):
        if key_states.shape[2] > 1:
            self.rt.write_prompt(self.layer, key_states, value_states)
        else:
            self.rt.append(self.layer, key_states, value_states)
        return key_states, value_states

    def get_mask_sizes(self, query_length: int):
        return self.rt.pools[self.layer].length + query_length, 0

    def get_seq_length(self) -> int:
        return self.rt.pools[self.layer].length

    def get_max_length(self) -> int:
        return -1

    def reset(self):
        pass


class TieredKV:
    def __init__(self, model, cfg: TierConfig, max_tokens: int):
        self.model, self.cfg = model, cfg
        mc = model.config
        self.attn = sorted([m for m in model.modules() if hasattr(m, "q_proj") and hasattr(m, "layer_idx")],
                           key=lambda m: m.layer_idx)
        self.L, self.n_kv = mc.num_hidden_layers, mc.num_key_value_heads
        self.d = self.attn[0].head_dim
        self.g = self.attn[0].num_key_value_groups
        self.G = self.n_kv if cfg.page == "head" else 1          # page groups per block
        self.hpu = self.n_kv // self.G                           # KV heads per page
        self.dtype = next(model.parameters()).dtype
        self.max_blocks = math.ceil(max_tokens / cfg.block_size) + 1
        if cfg.t1_blocks < 2:
            raise ValueError("t1_blocks must be >= 2 (tail + one more)")
        self.cuda = cfg.t1_device.startswith("cuda")
        pin = self.cuda and cfg.t2_device == "cpu"
        self.pools = [LayerPool(cfg, self.n_kv, self.G, self.d, self.dtype, self.max_blocks, pin)
                      for _ in range(self.L)]
        self.policy = RESIDENCY[cfg.residency](self.L)
        self.policy.resident_of = lambda layer: list(self.pools[layer].slot_of)
        self.apf: Optional[APFv2] = None
        self.inputs: Dict[int, tuple] = {}
        self.pending_sel: Dict[int, np.ndarray] = {}
        self.stats = Stats()
        self.stream = torch.cuda.Stream() if self.cuda else None
        shp = (self.max_blocks * self.G, self.hpu, cfg.block_size, self.d)
        self.staging_k = torch.empty(shp, dtype=self.dtype, device=cfg.t2_device, pin_memory=pin)
        self.staging_v = torch.empty(shp, dtype=self.dtype, device=cfg.t2_device, pin_memory=pin)
        self.elt = torch.finfo(self.dtype).bits // 8
        self.page_bytes = 2 * self.hpu * cfg.block_size * self.d * self.elt
        self.block_bytes = self.page_bytes * self.G
        self.uses_sketch = (cfg.mode == "sparse" and cfg.selector in APF_SELECTORS) or cfg.residency == "apf"
        self._hooks = [m.register_forward_pre_hook(self._pre_hook, with_kwargs=True) for m in self.attn]
        inner = getattr(model, "model", model)
        self.rotary = getattr(inner, "rotary_emb", None)
        self.base = BASELINES[cfg.selector](self) if cfg.mode == "sparse" and cfg.selector in BASELINES else None
        self._kpre: Dict[int, torch.Tensor] = {}
        if self.base is not None and self.base.value_only:
            for m in self.attn:
                self._hooks.append(m.k_proj.register_forward_hook(self._kproj_hook(m.layer_idx)))
        self._kabs: Dict[int, np.ndarray] = {}
        self._qabs: Dict[int, np.ndarray] = {}

    def _kproj_hook(self, layer):
        def hook(mod, inp, out):
            if _ACTIVE is self and out.shape[1] > 1:            # prefill only
                self._kpre[layer] = out[0].detach()
        return hook

    def _force(self, sel: np.ndarray, nb: int) -> np.ndarray:
        """Every selector gets the sink block and the block being written."""
        out = np.zeros((self.n_kv, nb), bool)
        w = min(nb, sel.shape[-1])
        out[:, :w] = sel[:, :w]
        out[:, 0] = True
        out[:, nb - 1] = True
        return out

    # -- lifecycle ------------------------------------------------------------------
    def close(self):
        for h in self._hooks:
            h.remove()

    def make_cache(self):
        return Cache(layers=[TieredLayer(self, l) for l in range(self.L)])

    def memory_report(self) -> dict:
        t1_kv = self.L * self.cfg.t1_blocks * self.block_bytes
        n_tok = self.pools[0].length
        sketch = self.L * self.n_kv * n_tok * self.cfg.sketch_channels * self.elt if self.uses_sketch else 0
        if self.base is not None:
            sketch += self.base.metadata_bytes()
        full = self.L * self.pools[0].n_blocks * self.block_bytes
        return {"t1_kv_MB": t1_kv / 2**20, "meta_MB": sketch / 2**20, "full_kv_MB": full / 2**20}

    def _tail_pages(self, layer: int) -> Set[int]:
        b = self.pools[layer].length // self.cfg.block_size
        return {b * self.G + gi for gi in range(self.G)}

    # -- writes ---------------------------------------------------------------------------
    @torch.no_grad()
    def write_prompt(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        p, bs = self.pools[layer], self.cfg.block_size
        n = k.shape[2]
        nb = math.ceil(n / bs)
        if nb > self.max_blocks:
            raise ValueError("prompt longer than max_tokens")

        def bv(x):                                       # [Hkv, N, D] -> [nb, Hkv, bs, D]
            x = torch.nn.functional.pad(x, (0, 0, 0, nb * bs - n))
            return x.view(self.n_kv, nb, bs, self.d).transpose(0, 1)

        p.t2_k[:nb].copy_(bv(k[0]))
        p.t2_v[:nb].copy_(bv(v[0]))
        p.length = n
        self.stats.d2h_bytes += nb * self.block_bytes

    @torch.no_grad()
    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        p, bs, G, hpu = self.pools[layer], self.cfg.block_size, self.G, self.hpu
        b, off = divmod(p.length, bs)
        if b >= self.max_blocks:
            raise ValueError("sequence longer than max_tokens")
        for gi in range(G):
            u = b * G + gi
            if u not in p.slot_of:
                slot = self._alloc(layer, protected=self._tail_pages(layer))
                if slot is None:
                    raise RuntimeError("no T1 slot for the tail page")
                p.slot_of[u] = slot
                if off:                                     # partially written page: load it
                    p.t1_k[slot].copy_(p.t2_kp[u])
                    p.t1_v[slot].copy_(p.t2_vp[u])
                    self.stats.h2d_bytes += self.page_bytes
            slot = p.slot_of[u]
            p.t1_k[slot, :, off].copy_(k[0, gi * hpu:(gi + 1) * hpu, 0])
            p.t1_v[slot, :, off].copy_(v[0, gi * hpu:(gi + 1) * hpu, 0])
        p.t2_k[b, :, off].copy_(k[0, :, 0], non_blocking=True)        # write-through
        p.t2_v[b, :, off].copy_(v[0, :, 0], non_blocking=True)
        self.stats.d2h_bytes += self.block_bytes // bs
        if p.sketch is not None:
            ch = self.apf.channels[layer].to(k.device)
            p.sketch[:, p.length] = torch.gather(k[0, :, 0], 1, ch).to(p.sketch.device, p.sketch.dtype)
        if self.base is not None:
            self.base.append(layer, k[0, :, 0], p.length)
        p.length += 1

    # -- T1 slot management ---------------------------------------------------------------
    def _alloc(self, layer: int, protected: Set[int]) -> Optional[int]:
        p = self.pools[layer]
        if p.free:
            return p.free.pop()
        victim = self.policy.victim(layer, list(p.slot_of), protected | self._tail_pages(layer))
        if victim is None:
            return None
        slot = p.slot_of.pop(victim)
        p.inflight.pop(victim, None)
        if victim in p.prefetched:
            p.prefetched.discard(victim)
            self.stats.prefetch_wasted += 1
        return slot

    def _copy_in(self, layer: int, u: int, slot: int, async_: bool):
        p = self.pools[layer]
        if async_ and self.cuda:
            self.stream.wait_stream(torch.cuda.current_stream())     # write-through and slot reuse first
            with torch.cuda.stream(self.stream):
                p.t1_k[slot].copy_(p.t2_kp[u], non_blocking=True)
                p.t1_v[slot].copy_(p.t2_vp[u], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.stream)
            p.inflight[u] = ev
        else:
            p.t1_k[slot].copy_(p.t2_kp[u], non_blocking=True)
            p.t1_v[slot].copy_(p.t2_vp[u], non_blocking=True)

    def _pages_of(self, sel: np.ndarray) -> np.ndarray:
        """Per-head block selection [Hkv, nb] -> page ids (sorted)."""
        grp = sel.reshape(self.G, self.hpu, -1).any(1)            # [G, nb]
        gi, b = np.nonzero(grp)
        return np.sort(b * self.G + gi)

    def _page_score(self, score: np.ndarray) -> np.ndarray:
        """Per-head block scores [Hkv, nb] -> per page [nb * G] (indexed by page id)."""
        s = score.reshape(self.G, self.hpu, -1).sum(1)            # [G, nb]
        return s.T.reshape(-1)

    # -- prefill-time statistics (sketch channels, seed) ---------------------------------
    @torch.no_grad()
    def prefill_stats(self, module, query, key, scaling):
        layer, g = module.layer_idx, module.num_key_value_groups
        k = key[0].float()
        n_kv, n, _ = k.shape
        w = min(SEED_WINDOW, query.shape[2])
        q = query[0, :, -w:, :].float()
        logits = torch.einsum("hnd,hwd->hwn", k.repeat_interleave(g, 0), q) * scaling
        causal = torch.arange(n, device=k.device)[None, :] > (n - w + torch.arange(w, device=k.device))[:, None]
        probs = torch.softmax(logits.masked_fill(causal[None], float("-inf")), -1).mean(1)
        nb = math.ceil(n / self.cfg.block_size)
        self.pools[layer].seed = block_mass(probs.cpu(), n_kv, g, self.cfg.block_size, nb).numpy()
        self._kabs[layer] = k.abs().mean(1).cpu().numpy()
        self._qabs[layer] = q.abs().mean(1).view(n_kv, g, -1).mean(1).cpu().numpy()
        if self.base is not None:
            self.base.prefill(layer, query[0], key[0], self._kpre.pop(layer, None))

    def after_prefill(self):
        """Build APF v2 state and the key sketch; load T1 (phase-boundary restore)."""
        cfg, G = self.cfg, self.G
        need_apf = (cfg.mode == "sparse" and cfg.selector in APF_SELECTORS + ("ema",)) or cfg.residency == "apf"
        if need_apf:
            seed = np.zeros((self.L, self.n_kv, self.max_blocks), np.float32)
            for l, p in enumerate(self.pools):
                seed[l, :, :p.seed.shape[-1]] = p.seed
            acfg = APFv2Config(sketch_channels=cfg.sketch_channels if self.uses_sketch else None,
                               block_size=cfg.block_size)
            self.apf = APFv2(acfg, self.L, self.n_kv, seed=seed,
                             key_abs_mean=self._kabs if self.uses_sketch else None,
                             query_abs_mean=self._qabs if self.uses_sketch else None)
            if self.uses_sketch:
                for l, p in enumerate(self.pools):
                    ch = self.apf.channels[l]
                    k_all = p.t2_k[:p.n_blocks].transpose(0, 1).reshape(self.n_kv, -1, self.d)[:, :p.length]
                    p.sketch = torch.zeros((self.n_kv, self.max_blocks * cfg.block_size, ch.shape[-1]),
                                           dtype=self.dtype, device=cfg.t1_device)
                    p.sketch[:, :p.length] = torch.gather(
                        k_all, 2, ch[:, None, :].expand(-1, p.length, -1)).to(cfg.t1_device)
        for l, p in enumerate(self.pools):
            nb = p.n_blocks
            order = self.policy.initial(l, nb, G, p.seed)
            if p.length % cfg.block_size:                      # a partial last block must be in T1
                last = nb - 1
                order = [last * G + gi for gi in range(G)] + order
            cap = cfg.t1_blocks * G - G                        # keep room for the next tail block
            seen: Set[int] = set()
            for u in order:
                if u in seen or u // G >= nb or len(p.slot_of) >= cap:
                    continue
                seen.add(u)
                slot = p.free.pop()
                p.slot_of[u] = slot
                if self._value_only(u):
                    p.t1_v[slot].copy_(p.t2_vp[u])
                    p.t1_k[slot].copy_(self.base.rebuild_keys(l, np.array([u // G]), np.array([(u % G) * self.hpu]),
                                                              self.hpu)[0])
                    self.stats.fill_bytes += self.page_bytes // 2
                else:
                    self._copy_in(l, u, slot, async_=False)
                    self.stats.fill_bytes += self.page_bytes

    def _value_only(self, u: int) -> bool:
        return self.base is not None and self.base.value_only and self.base.lowrank_block(u // self.G)

    # -- prediction / prefetch -------------------------------------------------------------
    def _pre_hook(self, module, args, kwargs):
        if _ACTIVE is self:
            self.inputs[module.layer_idx] = (kwargs.get("hidden_states", args[0] if args else None),
                                             kwargs.get("position_embeddings"))

    @torch.no_grad()
    def _predicted_query(self, target: int, src: int) -> Optional[torch.Tensor]:
        inp = self.inputs.get(src)
        if inp is None or inp[1] is None:
            return None
        h, (cos, sin) = inp
        mod = self.attn[target]
        rope = sys.modules[type(mod).__module__].apply_rotary_pos_emb
        q = mod.q_proj(h).view(1, 1, -1, mod.head_dim).transpose(1, 2)
        q, _ = rope(q, q, cos, sin)
        return q[0, :, 0, :].float()

    @torch.no_grad()
    def plan(self, layer: int, src: Optional[int]):
        """Predict layer ``layer``'s pages from layer ``src``'s input and prefetch them."""
        cfg, p, G = self.cfg, self.pools[layer], self.G
        n_tok = p.length + 1                         # the current token is appended when the layer runs
        nb = math.ceil(n_tok / cfg.block_size)
        if self.base is not None:                    # published baselines
            if not self.base.predictive or src is None:
                return                               # selects with the real query: demand fetches only
            qp = self._predicted_query(layer, src)
            if qp is None:
                return
            k = max(1, min(nb, math.ceil(cfg.budget * nb)))
            sel = self._force(self.base.select(layer, qp, nb, k, self.attn[layer].scaling), nb)
            self.pending_sel[layer] = sel
            self._prefetch(layer, set(self._pages_of(sel).tolist()), None)
            return
        if self.apf is None:
            return
        spec = None
        use_spec = cfg.selector in APF_SELECTORS if cfg.mode == "sparse" else cfg.residency == "apf"
        if use_spec and src is not None and p.sketch is not None:
            qp = self._predicted_query(layer, src)
            if qp is not None:
                spec = self.apf.speculate_sketch(layer, qp, p.sketch, p.length, self.g, self.attn[layer].scaling)
                spec = np.pad(spec, ((0, 0), (0, nb - spec.shape[-1])))
        temporal = self.apf.temporal(layer, nb)
        if cfg.mode == "sparse":
            k = max(1, min(nb, math.ceil(cfg.budget * nb)))
            sel = self.apf.select(spec, temporal, nb, k)
            self.pending_sel[layer] = sel
            pages = self._pages_of(sel)
            pscore = self._page_score(temporal)
        else:
            pscore = self._page_score(temporal if spec is None else np.maximum(spec, temporal))
            pages = np.argsort(-pscore, kind="stable")[:cfg.t1_blocks * G - G]
        predicted = set(pages.tolist())
        if isinstance(self.policy, APFResidency):
            self.policy.predicted[layer] = predicted
            self.policy.score[layer] = pscore
        self._prefetch(layer, predicted, pscore)

    def _prefetch(self, layer: int, predicted: Set[int], pscore: Optional[np.ndarray]):
        cfg, p, G = self.cfg, self.pools[layer], self.G
        if not cfg.prefetch:
            return
        tail = self._tail_pages(layer)
        full_blocks = p.n_blocks
        order = sorted(predicted, key=lambda u: -pscore[u] if u < len(pscore) else 0.0) if pscore is not None \
            else sorted(predicted)
        for u in order:
            if u in p.slot_of or u in tail or u // G >= full_blocks:
                continue
            slot = self._alloc(layer, protected=predicted)
            if slot is None:
                break
            p.slot_of[u] = slot
            self._copy_in(layer, u, slot, async_=True)
            p.prefetched.add(u)
            self.stats.prefetch_issued += 1
            self.stats.h2d_bytes += self.page_bytes

    # -- decode attention ---------------------------------------------------------------------
    @torch.no_grad()
    def decode_attention(self, module, query: torch.Tensor, scaling: float) -> torch.Tensor:
        cfg, layer, g, G, hpu = self.cfg, module.layer_idx, module.num_key_value_groups, self.G, self.hpu
        st, bs = self.stats, cfg.block_size
        if layer + 1 < self.L:
            self.plan(layer + 1, layer)              # overlaps with this layer's compute on the GPU
        p = self.pools[layer]
        n, nb = p.length, p.n_blocks
        q = query[0, :, 0, :]

        if cfg.mode == "exact":
            sel = np.ones((self.n_kv, nb), bool)
        else:
            k = max(1, min(nb, math.ceil(cfg.budget * nb)))
            if cfg.selector == "oracle":
                sel = self._oracle_selection(layer, q, scaling, nb)
            else:
                sel = self.pending_sel.pop(layer, None)
                if cfg.selector == "apf_v2v" and p.sketch is not None:           # verify with the real query
                    spec = self.apf.speculate_sketch(layer, q.float(), p.sketch, n, g, scaling)
                    spec = np.pad(spec, ((0, 0), (0, nb - spec.shape[-1])))
                    sel = self.apf.select(spec, self.apf.temporal(layer, nb), nb, k)
                elif sel is None and self.base is not None:   # demand selection with the real query
                    sel = self.base.select(layer, q, nb, k, scaling)
                elif sel is None:                     # no plan yet: temporal only
                    sel = self.apf.select(None, self.apf.temporal(layer, nb), nb, k)
            sel = self._force(sel, nb)

        # pages per group, laid out [G, kmax]
        grp = sel.reshape(G, hpu, nb).any(1)                                    # [G, nb]
        counts = grp.sum(1)
        kmax = int(counts.max())
        gi_idx, b_idx = np.nonzero(grp)
        pos = np.concatenate([np.arange(c) for c in counts])
        pages = b_idx * G + gi_idx
        needed = set(pages.tolist())
        missed = np.array([u not in p.slot_of for u in pages.tolist()], bool)

        K = torch.zeros((G, kmax, hpu, bs, self.d), dtype=self.dtype, device=cfg.t1_device)
        V = torch.zeros_like(K)
        hit = np.flatnonzero(~missed)
        if len(hit):
            for u in pages[hit].tolist():
                ev = p.inflight.pop(u, None)
                if ev is not None:
                    if not ev.query():
                        st.late_prefetch += 1
                    torch.cuda.current_stream().wait_event(ev)
                if u in p.prefetched:
                    p.prefetched.discard(u)
                    st.prefetch_used += 1
            slots = torch.tensor([p.slot_of[u] for u in pages[hit].tolist()], device=cfg.t1_device)
            gi_t = torch.from_numpy(gi_idx[hit]).to(cfg.t1_device)
            ps_t = torch.from_numpy(pos[hit]).to(cfg.t1_device)
            K[gi_t, ps_t] = p.t1_k[slots]
            V[gi_t, ps_t] = p.t1_v[slots]
            st.hits += len(hit)
        miss = np.flatnonzero(missed)
        if len(miss):                         # one batched synchronous copy through pinned staging
            m = len(miss)
            mp = pages[miss]
            vo = np.array([self._value_only(u) for u in mp.tolist()], bool)        # ShadowKV: values only
            stv = self.staging_v[:m]
            torch.index_select(p.t2_vp, 0, torch.from_numpy(mp), out=stv)
            fv = stv.to(cfg.t1_device) if self.cuda else stv.clone()            # a stall: synchronous
            fk = torch.empty_like(fv)
            kx = np.flatnonzero(~vo)
            if len(kx):
                stk = self.staging_k[:len(kx)]
                torch.index_select(p.t2_kp, 0, torch.from_numpy(mp[kx]), out=stk)
                fk[torch.from_numpy(kx).to(fk.device)] = stk.to(cfg.t1_device) if self.cuda else stk.clone()
            vx = np.flatnonzero(vo)
            if len(vx):
                fk[torch.from_numpy(vx).to(fk.device)] = self.base.rebuild_keys(
                    layer, mp[vx] // G, (mp[vx] % G) * hpu, hpu)
            gi_t = torch.from_numpy(gi_idx[miss]).to(cfg.t1_device)
            ps_t = torch.from_numpy(pos[miss]).to(cfg.t1_device)
            K[gi_t, ps_t] = fk
            V[gi_t, ps_t] = fv
            moved = (m - len(vx)) * self.page_bytes + len(vx) * (self.page_bytes // 2)
            st.misses += m
            st.h2d_bytes += moved
            st.miss_bytes += moved
            for j, u in enumerate(pages[miss].tolist()):
                if self.policy.admit(layer, u):
                    slot = self._alloc(layer, protected=needed)
                    if slot is not None:
                        p.slot_of[u] = slot
                        p.t1_k[slot].copy_(fk[j])
                        p.t1_v[slot].copy_(fv[j])
        st.needed += len(pages)

        # per-head layout [Hkv, kmax*bs, D] and validity
        Kh = K.permute(0, 2, 1, 3, 4).reshape(self.n_kv, kmax * bs, self.d).float()
        Vh = V.permute(0, 2, 1, 3, 4).reshape(self.n_kv, kmax * bs, self.d).float()
        blk = np.zeros((G, kmax), np.int64)
        blk[gi_idx, pos] = b_idx
        slot_ok = np.zeros((G, kmax), bool)
        slot_ok[gi_idx, pos] = True
        head_blk = np.repeat(blk, hpu, axis=0)                                  # [Hkv, kmax]
        head_ok = np.repeat(slot_ok, hpu, axis=0) & np.take_along_axis(sel, head_blk, 1)
        tok = head_blk[:, :, None] * bs + np.arange(bs)[None, None]
        valid = torch.from_numpy((head_ok[:, :, None] & (tok < n)).reshape(self.n_kv, -1)).to(Kh.device)

        logits = torch.einsum("hnd,hd->hn", Kh.repeat_interleave(g, 0), q.float()) * scaling
        logits = logits.masked_fill(~valid.repeat_interleave(g, 0), float("-inf"))
        probs = torch.softmax(logits, -1)
        out = torch.einsum("hn,hnd->hd", probs, Vh.repeat_interleave(g, 0))

        # bookkeeping: observed attention per (head, block) and per page
        hm = probs.view(self.n_kv, g, kmax, bs).sum(-1).mean(1).cpu().numpy()  # [Hkv, kmax]
        page_mass = hm.reshape(G, hpu, kmax).sum(1)[gi_idx, pos]
        self.policy.observe(layer, pages, page_mass, missed, float(missed.sum() * self.page_bytes))
        if self.apf is not None:
            full = np.zeros((self.n_kv, nb), np.float32)
            np.put_along_axis(full, head_blk, np.where(head_ok, hm, 0.0), 1)
            self.apf.observe(layer, full)
        return out.to(query.dtype)[None, None]

    @torch.no_grad()
    def _oracle_selection(self, layer, q, scaling, nb) -> np.ndarray:
        """Diagnostic: true top-k from all keys (not realisable; reads not counted as traffic)."""
        p, cfg = self.pools[layer], self.cfg
        K = p.t2_k[:nb].transpose(0, 1).reshape(self.n_kv, -1, self.d)[:, :p.length].to(q.device).float()
        probs = torch.softmax(torch.einsum("hnd,hd->hn", K.repeat_interleave(self.g, 0), q.float()) * scaling, -1)
        mass = block_mass(probs.cpu(), self.n_kv, self.g, cfg.block_size, nb).numpy()
        self.stats.oracle_reads += nb
        k = max(1, min(nb, math.ceil(cfg.budget * nb)))
        sel = np.zeros((self.n_kv, nb), bool)
        np.put_along_axis(sel, np.argsort(-mass, -1)[:, :k], True, -1)
        sel[:, 0] = True
        return sel

    def end_step(self):
        self.stats.steps += 1
        self.policy.end_step()
        if self.apf is not None:
            self.apf.end_step()
            self.plan(0, None)                          # layer 0 of the next step: temporal only


# ---------------------------------------------------------------------------------------------
def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    rt = _ACTIVE
    scaling = scaling if scaling is not None else module.scaling
    if rt is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout=dropout, scaling=scaling, **kwargs)
    if getattr(rt, "phase", None) == "prefill":                # multi-request engine, chunked prefill
        return rt.prefill_attention(module, query, key, value, scaling), None
    if query.shape[2] > 1:
        rt.prefill_stats(module, query, key, scaling)
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout=dropout, scaling=scaling, **kwargs)
    return rt.decode_attention(module, query, scaling), None


def register():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register("tierkv", _attention)
    AttentionMaskInterface.register("tierkv", sdpa_mask)


def _sync(dev: str):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def generate_tiered(model, input_ids: torch.Tensor, cfg: TierConfig, max_new: int, stop=None) -> tuple:
    """Greedy decoding through the tiered cache. Returns (token ids, stats dict, memory dict)."""
    global _ACTIVE
    rt = TieredKV(model, cfg, max_tokens=input_ids.shape[1] + max_new + 1)
    cache = rt.make_cache()
    eos = model.config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    _ACTIVE = rt
    try:
        _sync(cfg.t1_device)
        t0 = time.perf_counter()
        out = model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
        rt.after_prefill()
        if rt.apf is not None:
            rt.plan(0, None)
        _sync(cfg.t1_device)
        rt.stats.ttft_s = time.perf_counter() - t0
        nxt = out.logits[:, -1:].argmax(-1)
        gen = [nxt.item()]
        t0 = time.perf_counter()
        for _ in range(max_new):
            if nxt.item() in eos or (stop is not None and stop(gen)):
                break
            out = model(input_ids=nxt, cache=cache, use_cache=True)
            rt.end_step()
            nxt = out.logits[:, -1:].argmax(-1)
            gen.append(nxt.item())
        _sync(cfg.t1_device)
        rt.stats.decode_s = time.perf_counter() - t0
    finally:
        _ACTIVE = None
        rt.close()
    if gen and gen[-1] in eos:
        gen = gen[:-1]
    return gen, rt.stats.summary(), rt.memory_report()
