"""Multi-request tiered KV engine: continuous batching over one shared T1 pool per layer.

Where ``runtime.TieredKV`` serves one request, the engine serves many at once, so
requests compete for T1 slots and for the T2 -> T1 link:

* ``T2Store``   host-memory backing store shared by all requests. Blocks have virtual
                ids that are never reused, mapped to physical rows. Full prompt blocks
                with the same token prefix are stored once (refcounted), so requests
                with a shared prefix also share T1 slots and copies.
* ``SlotPool``  per layer, the verified protocol (pool.py).
* ``Link``      one worker thread issues every copy, demand misses first (link.py).

Decode step, per layer, for the whole batch:
  1. plan the next layer: predict each request's pages and queue their prefetch;
  2. select this layer's pages, then look up and pin all of them, for every request,
     before any request may evict (rule 2 across requests: no same-step theft);
  3. reserve slots for the misses and queue demand copies (or read T2 directly when
     every slot is pinned: a bypass);
  4. wait on the load fences (rule 3), gather, attend;
  5. unpin, recording the event after the last read (rule 4's grace period).

Host synchronization: decode moves data to the host once per layer for the whole batch
(the plan and verify scores of every request, ``_scores``) and twice per step (sampled
tokens; attention masses for APF's history, kept on the device until then). Attention for
the batch is one padded kernel. ``host_syncs_per_token`` reports it.

``check=True`` compares every page read against T2, which is the model's NoStaleRead
invariant checked at run time, plus the pool's consistency invariant after each layer.

Modes and selectors as in the single-request runtime: ``exact``, or ``sparse`` with
``apf_v2``, ``apf_v2v`` or ``ema``. The published baselines still run only in
``runtime.TieredKV``.
"""

from __future__ import annotations

import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set

import numpy as np
import torch

from policies.apf_v2 import APFv2, APFv2Config, block_mass
from tierkv import runtime as _rt
from tierkv.link import DEMAND, PREFETCH, Job, Link
from tierkv.pool import Bugs, SlotPool
from tierkv.trace import Tracer
from tierkv.runtime import APF_SELECTORS, SEED_WINDOW

from transformers.cache_utils import Cache, CacheLayerMixin


@dataclass
class EngineConfig:
    t1_pages: int                      # T1 slots per layer, shared by all running requests
    mode: str = "exact"                # exact | sparse
    budget: float = 0.05
    selector: str = "apf_v2"           # apf_v2 | apf_v2v | ema
    page: str = "head"                 # head | block
    block_size: int = 16
    sketch_channels: int = 32
    prefetch: bool = True
    max_batch: int = 8
    link_policy: str = "priority"      # priority | fifo
    window_kb: int = 4096              # issued-but-unfinished copy bytes on the link
    drop_stale: bool = True
    prefix_sharing: bool = True
    prefill_chunk: int = 512           # prompt tokens per prefill forward, interleaved with decode (0: whole prompt)
    prefix_reuse: bool = True          # with prefix_sharing: load shared prefix KV from T2 instead of recomputing
    check: bool = False
    trace_layers: tuple = ()           # log these layers' protocol steps for TLC (tierkv/trace.py)
    bugs: Bugs = field(default_factory=Bugs)
    cpu_link_GBps: float = 0.0         # CPU only: pace copies (development emulation)
    t1_device: str = "cuda" if torch.cuda.is_available() else "cpu"
    t2_device: str = "cpu"


@dataclass
class Request:
    rid: object
    input_ids: torch.Tensor            # [1, n]
    max_new: int                       # tokens to generate, the first included
    arrival: int = 0                   # decode step at which it may be admitted
    stop: Optional[Callable[[List[int]], bool]] = None
    # filled by the engine
    gen: List[int] = field(default_factory=list)
    blocks: List[int] = field(default_factory=list)          # virtual block ids
    new_blocks: Set[int] = field(default_factory=set)        # prompt blocks this request writes
    length: List[int] = field(default_factory=list)          # tokens stored, per layer
    apf: Optional[APFv2] = None
    sketch: Dict[int, torch.Tensor] = field(default_factory=dict)
    seed: Dict[int, np.ndarray] = field(default_factory=dict)
    kabs: Dict[int, np.ndarray] = field(default_factory=dict)
    qabs: Dict[int, np.ndarray] = field(default_factory=dict)
    pending_sel: Dict[int, np.ndarray] = field(default_factory=dict)
    prefetched: Dict[int, Set[int]] = field(default_factory=dict)
    pf_pos: int = 0                                          # prompt tokens whose KV is in the prefill buffer
    pf_k: List[torch.Tensor] = field(default_factory=list)   # per layer [Hkv, n, D]: prefill working buffer
    pf_v: List[torch.Tensor] = field(default_factory=list)
    pending_reg: List[tuple] = field(default_factory=list)   # (prefix hash, block) registered once written
    obs: Dict[int, torch.Tensor] = field(default_factory=dict)  # this step's attention mass per layer (device)
    st: Dict[str, float] = field(default_factory=lambda: dict(
        steps=0, needed=0, hits=0, misses=0, bypass=0, late=0, wait_s=0.0,
        pf_issued=0, pf_used=0, pf_wasted=0, shared_blocks=0, reused_tokens=0, prefill_chunks=0, t_admit=0.0, t_first=0.0, t_done=0.0))
    done: bool = False


class T2Store:
    def __init__(self, L, rows, n_kv, G, hpu, bs, d, dtype, device, pin):
        self.G = G
        self.k = [torch.zeros((rows, n_kv, bs, d), dtype=dtype, device=device, pin_memory=pin) for _ in range(L)]
        self.v = [torch.zeros_like(t, pin_memory=pin) if pin else torch.zeros_like(t) for t in self.k]
        self.kp = [t.view(rows * G, hpu, bs, d) for t in self.k]
        self.vp = [t.view(rows * G, hpu, bs, d) for t in self.v]
        self.row_of: Dict[int, int] = {}
        self.free_rows = list(range(rows))[::-1]
        self.ref: Dict[int, int] = {}
        self.prefix: Dict[int, int] = {}       # prefix hash -> virtual block
        self.hash_of: Dict[int, int] = {}
        self.next_vb = 0

    def new_block(self) -> int:
        if not self.free_rows:
            raise RuntimeError("T2 store full")
        vb, self.next_vb = self.next_vb, self.next_vb + 1
        self.row_of[vb] = self.free_rows.pop()
        self.ref[vb] = 1
        return vb

    def share(self, h: int) -> Optional[int]:
        vb = self.prefix.get(h)
        if vb is not None:
            self.ref[vb] += 1
        return vb

    def register(self, h: int, vb: int):
        self.prefix[h], self.hash_of[vb] = vb, h

    def release(self, vb: int) -> bool:
        self.ref[vb] -= 1
        if self.ref[vb]:
            return False
        del self.ref[vb]
        h = self.hash_of.pop(vb, None)
        if h is not None:
            self.prefix.pop(h, None)
        self.free_rows.append(self.row_of.pop(vb))
        return True

    def resolve(self, u: int) -> Optional[int]:
        row = self.row_of.get(u // self.G)
        return None if row is None else row * self.G + u % self.G


class _Layer(CacheLayerMixin):
    is_compileable = is_sliding = is_croppable = supports_early_init = False

    def __init__(self, eng: "Engine", layer: int):
        super().__init__()
        self.eng, self.layer = eng, layer
        self.is_initialized = True

    def lazy_initialization(self, key_states, value_states):
        pass

    def update(self, key_states, value_states, *args, **kwargs):
        if self.eng.phase == "prefill":
            return self.eng.prefill_update(self.layer, key_states, value_states)
        else:
            for b, r in enumerate(self.eng.batch):
                self.eng.append(r, self.layer, key_states[b, :, 0], value_states[b, :, 0])
        return key_states, value_states

    def get_mask_sizes(self, query_length: int):
        return self.get_seq_length() + query_length, 0

    def get_seq_length(self) -> int:
        b = self.eng.batch
        return b[0].length[self.layer] if len(b) == 1 and b[0].length else 0

    def get_max_length(self) -> int:
        return -1

    def reset(self):
        pass


class Engine:
    def __init__(self, model, cfg: EngineConfig):
        self.model, self.cfg = model, cfg
        mc = model.config
        self.attn = sorted([m for m in model.modules() if hasattr(m, "q_proj") and hasattr(m, "layer_idx")],
                           key=lambda m: m.layer_idx)
        self.L, self.n_kv = mc.num_hidden_layers, mc.num_key_value_heads
        self.d, self.g = self.attn[0].head_dim, self.attn[0].num_key_value_groups
        self.G = self.n_kv if cfg.page == "head" else 1
        self.hpu = self.n_kv // self.G
        self.dtype = next(model.parameters()).dtype
        self.cuda = cfg.t1_device.startswith("cuda")
        if cfg.t1_pages < (cfg.max_batch + 1) * self.G:
            raise ValueError(f"t1_pages must be >= (max_batch + 1) * {self.G} (a tail page per request and head)")
        bs = cfg.block_size
        self.tracer = Tracer(cfg.trace_layers) if cfg.trace_layers else None
        self.pools = [SlotPool(l, cfg.t1_pages, (self.hpu, bs, self.d), self.dtype, cfg.t1_device, cfg.bugs,
                               self.tracer if l in cfg.trace_layers else None)
                      for l in range(self.L)]
        self.link = Link(self.cuda, cfg.link_policy, cfg.window_kb << 10, cfg.drop_stale,
                         stream_order=not cfg.bugs.no_stream_order, cpu_link_GBps=cfg.cpu_link_GBps)
        self.elt = torch.finfo(self.dtype).bits // 8
        self.page_bytes = 2 * self.hpu * bs * self.d * self.elt
        self.store: Optional[T2Store] = None
        self.batch: List[Request] = []
        self.inputs: Dict[int, tuple] = {}
        self.step = 0
        self.phase = "decode"
        self.peak_prefill_MB = 0.0
        self.uses_sketch = cfg.mode == "sparse" and cfg.selector in APF_SELECTORS
        self._hooks = [m.register_forward_pre_hook(self._pre_hook, with_kwargs=True) for m in self.attn]
        self.cache = Cache(layers=[_Layer(self, l) for l in range(self.L)])
        self.checks = 0
        self.host_syncs = 0

    def close(self):
        for h in self._hooks:
            h.remove()
        self.link.close()

    def _pre_hook(self, module, args, kwargs):
        if _rt._ACTIVE is self:
            self.inputs[module.layer_idx] = (kwargs.get("hidden_states", args[0] if args else None),
                                             kwargs.get("position_embeddings"))

    def _after_event(self):
        """An event behind the compute work enqueued so far (rule 5 for copies queued now)."""
        if not self.cuda:
            return None
        ev = torch.cuda.Event()
        ev.record()
        return ev

    # -- writes -----------------------------------------------------------------------------
    @torch.no_grad()
    def write_prompt(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """The finished prompt's K, V [1, Hkv, n, D] go to T2 (blocks this request owns)."""
        r, bs = self.batch[0], self.cfg.block_size
        n = k.shape[2]
        nb = math.ceil(n / bs)

        def bv(x):
            x = torch.nn.functional.pad(x, (0, 0, 0, nb * bs - n))
            return x.view(self.n_kv, nb, bs, self.d).transpose(0, 1)

        kb, vb_ = bv(k[0]), bv(v[0])
        rows = [self.store.row_of[vb] for vb in r.blocks]
        for b, vb in enumerate(r.blocks):
            if vb in r.new_blocks:
                self.store.k[layer][rows[b]].copy_(kb[b])
                self.store.v[layer][rows[b]].copy_(vb_[b])
        r.length[layer] = n

    @torch.no_grad()
    def append(self, r: Request, layer: int, k: torch.Tensor, v: torch.Tensor):
        """One new token's K, V [Hkv, D]: into its tail page in T1 and through to T2."""
        bs, G, hpu, pool = self.cfg.block_size, self.G, self.hpu, self.pools[layer]
        b, off = divmod(r.length[layer], bs)
        if off == 0:
            if layer == 0:
                r.blocks.append(self.store.new_block())
            if b > 0:
                for gi in range(G):
                    pool.unlock(r.blocks[b - 1] * G + gi)
            for gi in range(G):
                pool.alloc_tail(r.blocks[b] * G + gi, set())
        vb = r.blocks[b]
        for gi in range(G):
            s = pool.slot_of(vb * G + gi)
            if pool.tr is not None:
                pool.tr(layer, "Write", vb * G + gi, s)
            pool.t1_k[s, :, off].copy_(k[gi * hpu:(gi + 1) * hpu])
            pool.t1_v[s, :, off].copy_(v[gi * hpu:(gi + 1) * hpu])
        row = self.store.row_of[vb]
        self.store.k[layer][row, :, off].copy_(k, non_blocking=True)          # write-through
        self.store.v[layer][row, :, off].copy_(v, non_blocking=True)
        if layer in r.sketch:
            ch = r.apf.channels[layer].to(k.device)
            r.sketch[layer][:, r.length[layer]] = torch.gather(k, 1, ch).to(r.sketch[layer].dtype)
        r.length[layer] += 1

    # -- prefill ----------------------------------------------------------------------------
    @torch.no_grad()
    def prefill_stats(self, module, query, key, scaling):
        r, layer, g = self.batch[0], module.layer_idx, module.num_key_value_groups
        k = key[0].float()
        n_kv, n, _ = k.shape
        w = min(SEED_WINDOW, query.shape[2])
        q = query[0, :, -w:, :].float()
        logits = torch.einsum("hnd,hwd->hwn", k.repeat_interleave(g, 0), q) * scaling
        causal = torch.arange(n, device=k.device)[None, :] > (n - w + torch.arange(w, device=k.device))[:, None]
        probs = torch.softmax(logits.masked_fill(causal[None], float("-inf")), -1).mean(1)
        nb = math.ceil(n / self.cfg.block_size)
        r.seed[layer] = block_mass(probs.cpu(), n_kv, g, self.cfg.block_size, nb).numpy()
        r.kabs[layer] = k.abs().mean(1).cpu().numpy()
        r.qabs[layer] = q.abs().mean(1).view(n_kv, g, -1).mean(1).cpu().numpy()

    def _map_prompt(self, r: Request):
        """Virtual blocks for the prompt: shared full blocks where the prefix matches."""
        ids, bs = r.input_ids[0].tolist(), self.cfg.block_size
        n = len(ids)
        for b in range(math.ceil(n / bs)):
            end = (b + 1) * bs
            vb = None
            if end <= n and self.cfg.prefix_sharing:
                h = hash(tuple(ids[:end]))
                vb = self.store.share(h)
                if vb is None:
                    vb = self.store.new_block()
                    r.new_blocks.add(vb)
                    r.pending_reg.append((h, vb))        # shareable once its KV is in T2
                else:
                    r.st["shared_blocks"] += 1
            if vb is None:
                vb = self.store.new_block()
                r.new_blocks.add(vb)
            r.blocks.append(vb)

    def _start_prefill(self, r: Request):
        """Map the prompt's blocks; with prefix reuse, load the shared prefix's KV from T2."""
        r.length = [0] * self.L
        self._map_prompt(r)
        n = r.input_ids.shape[1]
        dev = self.cfg.t1_device
        r.pf_k = [torch.empty((self.n_kv, n, self.d), dtype=self.dtype, device=dev) for _ in range(self.L)]
        r.pf_v = [torch.empty_like(t) for t in r.pf_k]
        self.peak_prefill_MB = max(self.peak_prefill_MB, 2 * self.L * self.n_kv * n * self.d * self.elt / 2**20)
        start = 0
        if self.cfg.prefix_sharing and self.cfg.prefix_reuse:
            bs = self.cfg.block_size
            lead = 0
            for vb in r.blocks:
                if vb in r.new_blocks:
                    break
                lead += 1
            start = min(lead * bs, n - 1)                # the last token is always computed (its logits)
            if start:
                rows = torch.tensor([self.store.row_of[vb] for vb in r.blocks[:lead]])
                for l in range(self.L):
                    kk = self.store.k[l][rows].transpose(0, 1).reshape(self.n_kv, -1, self.d)[:, :start]
                    vv = self.store.v[l][rows].transpose(0, 1).reshape(self.n_kv, -1, self.d)[:, :start]
                    r.pf_k[l][:, :start].copy_(kk)
                    r.pf_v[l][:, :start].copy_(vv)
                r.st["reused_tokens"] = start
        r.pf_pos = start

    @torch.no_grad()
    def _prefill_chunk(self, r: Request) -> Optional[int]:
        """Run the next prompt chunk. Returns the first generated token after the last chunk."""
        n = r.input_ids.shape[1]
        c = self.cfg.prefill_chunk or n
        s, e = r.pf_pos, min(n, r.pf_pos + c)
        self.batch, self.phase = [r], "prefill"
        r.length = [s] * self.L
        try:
            dev = self.model.device
            out = self.model(input_ids=r.input_ids[:, s:e].to(dev), cache=self.cache, use_cache=True,
                             position_ids=torch.arange(s, e, device=dev)[None], logits_to_keep=1,
                             attention_mask={"full_attention": None})
        finally:
            self.phase = "decode"
        r.pf_pos = e
        r.st["prefill_chunks"] += 1
        if e < n:
            return None
        for l in range(self.L):                       # the whole prompt to T2 in one transfer per layer
            self.write_prompt(l, r.pf_k[l][None], r.pf_v[l][None])
        for h, vb in r.pending_reg:
            self.store.register(h, vb)
        r.pending_reg = []
        r.pf_k, r.pf_v = [], []
        self._after_prefill(r)
        return int(out.logits[0, -1].argmax())

    @torch.no_grad()
    def prefill_update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        """A prompt chunk's K, V [1, Hkv, c, D] into the buffer; returns all K, V so far."""
        r = self.batch[0]
        s = r.length[layer]
        e = s + k.shape[2]
        r.pf_k[layer][:, s:e] = k[0]
        r.pf_v[layer][:, s:e] = v[0]
        r.length[layer] = e
        return r.pf_k[layer][None, :, :e], r.pf_v[layer][None, :, :e]

    @torch.no_grad()
    def prefill_attention(self, module, query, key, value, scaling):
        """Causal attention of a chunk (queries at positions s..e-1) over keys 0..e-1."""
        r, g = self.batch[0], module.num_key_value_groups
        c, e = query.shape[2], key.shape[2]
        s = e - c
        mask = torch.arange(e, device=query.device)[None, :] <= (s + torch.arange(c, device=query.device))[:, None]
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key.repeat_interleave(g, 1), value.repeat_interleave(g, 1), attn_mask=mask, scale=scaling)
        if e == r.input_ids.shape[1] and self.cfg.mode == "sparse":
            self.prefill_stats(module, query, key, scaling)
        return out.transpose(1, 2).contiguous()

    def _after_prefill(self, r: Request):
        cfg, G, bs = self.cfg, self.G, self.cfg.block_size
        n = r.length[0]
        nb = math.ceil(n / bs)
        if cfg.mode == "sparse":
            seed = np.zeros((self.L, self.n_kv, nb), np.float32)
            for l in range(self.L):
                seed[l] = r.seed[l]
            acfg = APFv2Config(sketch_channels=cfg.sketch_channels if self.uses_sketch else None, block_size=bs)
            r.apf = APFv2(acfg, self.L, self.n_kv, seed=seed,
                          key_abs_mean=r.kabs if self.uses_sketch else None,
                          query_abs_mean=r.qabs if self.uses_sketch else None)
            if self.uses_sketch:
                cap = n + r.max_new + 1
                for l in range(self.L):
                    rows = torch.tensor([self.store.row_of[vb] for vb in r.blocks])
                    k_all = self.store.k[l][rows].transpose(0, 1).reshape(self.n_kv, -1, self.d)[:, :n]
                    ch = r.apf.channels[l]
                    sk = torch.zeros((self.n_kv, cap, ch.shape[-1]), dtype=self.dtype, device=cfg.t1_device)
                    sk[:, :n] = torch.gather(k_all, 2, ch[:, None, :].expand(-1, n, -1)).to(cfg.t1_device)
                    r.sketch[l] = sk
        # a partial last block becomes the tail: load it into T1 now (synchronous, before decode)
        if n % bs:
            vb = r.blocks[-1]
            for l, pool in enumerate(self.pools):
                for gi in range(G):
                    u = vb * G + gi
                    s = pool.alloc_tail(u, set())
                    src = self.store.resolve(u)
                    pool.t1_k[s].copy_(self.store.kp[l][src])
                    pool.t1_v[s].copy_(self.store.vp[l][src])
        # first decode layer: queue its prefetch now
        self._plan(r, 0, None, None, deadline=self._tick(0))

    # -- planning and prefetch --------------------------------------------------------------
    def _tick(self, layer: int) -> int:
        return self.step * self.L + layer

    def _pages_of(self, r: Request, sel: np.ndarray) -> List[int]:
        grp = sel.reshape(self.G, self.hpu, -1).any(1)
        gi, b = np.nonzero(grp)
        order = np.lexsort((gi, b))
        nb = len(r.blocks)                       # a block the next token opens is not allocated yet
        return [r.blocks[int(b[i])] * self.G + int(gi[i]) for i in order if b[i] < nb]

    def _force(self, sel: np.ndarray, nb: int) -> np.ndarray:
        out = np.zeros((self.n_kv, nb), bool)
        w = min(nb, sel.shape[-1])
        out[:, :w] = sel[:, :w]
        out[:, 0] = True
        out[:, nb - 1] = True
        return out

    @torch.no_grad()
    def _predicted_queries(self, target: int, src: int) -> Optional[torch.Tensor]:
        inp = self.inputs.get(src)
        if inp is None or inp[1] is None:
            return None
        h, (cos, sin) = inp
        mod = self.attn[target]
        rope = sys.modules[type(mod).__module__].apply_rotary_pos_emb
        q = mod.q_proj(h).view(h.shape[0], 1, -1, mod.head_dim).transpose(1, 2)
        q, _ = rope(q, q, cos, sin)
        return q[:, :, 0, :].float()                                      # [B, H, D]

    def _plan(self, r: Request, layer: int, spec: Optional[np.ndarray], after, deadline: int):
        """Choose ``r``'s pages for ``layer`` before it runs, and queue their prefetch.
        ``spec``: block scores of the predicted query (from ``_scores``), or None."""
        cfg = self.cfg
        n_tok = r.length[layer] + 1
        nb = math.ceil(n_tok / cfg.block_size)
        if cfg.mode == "exact":
            pages = self._pages_of(r, np.ones((self.n_kv, nb), bool))
        else:
            if spec is not None:
                spec = np.pad(spec, ((0, 0), (0, nb - spec.shape[-1])))
            k = max(1, min(nb, math.ceil(cfg.budget * nb)))
            sel = r.apf.select(spec, r.apf.temporal(layer, nb), nb, k)
            r.pending_sel[layer] = sel
            pages = self._pages_of(r, self._force(sel, nb))
        if cfg.prefetch:
            self._prefetch(r, layer, pages, after, deadline)

    def _prefetch(self, r: Request, layer: int, pages: List[int], after, deadline: int):
        pool, store = self.pools[layer], self.store
        nb_full = r.length[layer] // self.cfg.block_size                 # the tail block is resident
        tail = set(r.blocks[nb_full:])
        protected = set(pages)
        mine = r.prefetched.setdefault(layer, set())
        for u in pages:
            if u // self.G in tail or pool.slot_of(u) >= 0:
                continue
            s, f, new = self._reserve(pool, u, protected, pin=False)
            if s < 0:
                break
            if new:
                self.link.submit(Job(pool, u, s, f, store.resolve, store.kp[layer], store.vp[layer],
                                     self.page_bytes, PREFETCH, deadline, after))
                mine.add(u)
                r.st["pf_issued"] += 1

    def _reserve(self, pool: SlotPool, u: int, protected: Set[int], pin: bool):
        had = pool.slot_of(u) >= 0
        s, f = pool.reserve(u, protected, pin)
        return s, f, (s >= 0 and not had)

    # -- decode -----------------------------------------------------------------------------
    def _to_host(self, t: torch.Tensor) -> torch.Tensor:
        """Every device -> host transfer in decode goes through here (each one stalls the host)."""
        self.host_syncs += 1
        return t.cpu()

    @torch.no_grad()
    def _scores(self, layer: int, reqs: List[Request], query: torch.Tensor, scaling: float) -> dict:
        """One GPU pass, one transfer: every request's plan scores for layer+1 (predicted query)
        and, for apf_v2v, verify scores for this layer (real query)."""
        jobs = []
        if self.uses_sketch:
            if layer + 1 < self.L:
                qps = self._predicted_queries(layer + 1, layer)
                if qps is not None:
                    sc = self.attn[layer + 1].scaling
                    for b, r in enumerate(reqs):
                        if layer + 1 in r.sketch:
                            jobs.append((b, "plan", r.apf.speculate_sketch(
                                layer + 1, qps[b], r.sketch[layer + 1], r.length[layer + 1], self.g, sc,
                                as_tensor=True)))
            if self.cfg.selector == "apf_v2v":
                for b, r in enumerate(reqs):
                    if layer in r.sketch:
                        jobs.append((b, "verify", r.apf.speculate_sketch(
                            layer, query[b, :, 0, :].float(), r.sketch[layer], r.length[layer], self.g, scaling,
                            as_tensor=True)))
        if not jobs:
            return {}
        flat = self._to_host(torch.cat([t.reshape(-1).float() for *_, t in jobs])).numpy()
        out, o = {}, 0
        for b, kind, t in jobs:
            out[(b, kind)] = flat[o:o + t.numel()].reshape(t.shape)
            o += t.numel()
        return out

    @torch.no_grad()
    def decode_attention(self, module, query: torch.Tensor, scaling: float) -> torch.Tensor:
        cfg, layer, G, hpu, bs = self.cfg, module.layer_idx, self.G, self.hpu, self.cfg.block_size
        pool, store = self.pools[layer], self.store
        self.link.advance(self._tick(layer))
        reqs = self.batch
        scores = self._scores(layer, reqs, query, scaling)

        # 1. plan the next layer for every request (its copies overlap this layer's compute)
        if layer + 1 < self.L:
            after = self._after_event()
            for b, r in enumerate(reqs):
                self._plan(r, layer + 1, scores.get((b, "plan")), after, self._tick(layer + 1))

        # 2. select, then look up and pin everything before anyone evicts
        plans = []
        for b, r in enumerate(reqs):
            n = r.length[layer]
            nb = math.ceil(n / bs)
            if cfg.mode == "exact":
                sel = np.ones((self.n_kv, nb), bool)
            else:
                k = max(1, min(nb, math.ceil(cfg.budget * nb)))
                sel = r.pending_sel.pop(layer, None)
                ver = scores.get((b, "verify"))
                if ver is not None:                                  # apf_v2v: re-select with the real query
                    ver = np.pad(ver, ((0, 0), (0, nb - ver.shape[-1])))
                    sel = r.apf.select(ver, r.apf.temporal(layer, nb), nb, k)
                elif sel is None:
                    sel = r.apf.select(None, r.apf.temporal(layer, nb), nb, k)
                sel = self._force(sel, nb)
            grp = sel.reshape(G, hpu, nb).any(1)
            counts = grp.sum(1)
            gi_idx, b_idx = np.nonzero(grp)
            pos = np.concatenate([np.arange(c) for c in counts])
            pages = [r.blocks[int(bb)] * G + int(gg) for gg, bb in zip(gi_idx, b_idx)]
            found = pool.lookup_pin(pages)
            plans.append(dict(r=r, n=n, nb=nb, sel=sel, gi=gi_idx, bi=b_idx, pos=pos, kmax=int(counts.max()),
                              pages=pages, slot=[s for s, _ in found], fence=[f for _, f in found],
                              found=[s for s, _ in found if s >= 0]))

        # 3. misses: reserve and queue demand copies (pinned for this reader), else bypass
        after = self._after_event()
        for pl in plans:
            r, need = pl["r"], set(pl["pages"])
            pl["bypass"] = []
            for j, u in enumerate(pl["pages"]):
                if pl["slot"][j] >= 0:
                    continue
                s, f, new = self._reserve(pool, u, need, pin=True)
                if s < 0:
                    pl["bypass"].append(j)
                    continue
                if new:
                    self.link.submit(Job(pool, u, s, f, store.resolve, store.kp[layer], store.vp[layer],
                                         self.page_bytes, DEMAND, self._tick(layer), after))
                pl["slot"][j], pl["fence"][j] = s, f
                r.st["misses"] += 1
        if cfg.bugs.toctou:                                  # the pins rule 2 takes at lookup
            for pl in plans:
                pool.pin_late(pl["found"])

        # 4. wait for every request's copies, then one batched gather and attention
        for pl in plans:
            r = pl["r"]
            t0 = time.perf_counter()
            for f in pl["fence"]:
                if f is not None and not cfg.bugs.no_wait:
                    if not f.host.is_set():
                        r.st["late"] += 1
                    f.wait(self.link)
            r.st["wait_s"] += time.perf_counter() - t0
        out = self._attend_batch(layer, query, scaling, plans)
        use_ev = self._after_event()

        # 5. unpin
        for pl in plans:
            pool.unpin(pl["slot"], use_ev)
        if cfg.check:
            pool.check_consistent()
        return out

    def _attend_batch(self, layer: int, query: torch.Tensor, scaling: float, plans: List[dict]) -> torch.Tensor:
        """Attention for the whole batch in one padded kernel. Pages are gathered from T1 in one
        indexed copy (bypass pages straight from T2); attention masses stay on the device until
        the end of the step."""
        cfg, G, hpu, bs, g, dev = self.cfg, self.G, self.hpu, self.cfg.block_size, self.g, self.cfg.t1_device
        pool, store = self.pools[layer], self.store
        B = len(plans)
        KM = max(pl["kmax"] for pl in plans)
        NB = max(pl["nb"] for pl in plans)
        K = torch.zeros((B, G, KM, hpu, bs, self.d), dtype=self.dtype, device=dev)
        V = torch.zeros_like(K)
        rb, rg, rp, rs = [], [], [], []                  # resident: batch row, group, position, slot
        yb, yg, yp, ysrc = [], [], [], []                # bypass: ... and T2 page
        valid = np.zeros((B, self.n_kv, KM * bs), bool)
        head_blk = np.zeros((B, self.n_kv, KM), np.int64)
        head_ok = np.zeros((B, self.n_kv, KM), bool)
        for b, pl in enumerate(plans):
            r, pages, slots = pl["r"], pl["pages"], np.array(pl["slot"])
            gi_idx, b_idx, pos, n, sel = pl["gi"], pl["bi"], pl["pos"], pl["n"], pl["sel"]
            byp = set(pl["bypass"])
            for j in range(len(pages)):
                if j in byp:
                    yb.append(b); yg.append(gi_idx[j]); yp.append(pos[j]); ysrc.append(store.resolve(pages[j]))
                else:
                    rb.append(b); rg.append(gi_idx[j]); rp.append(pos[j]); rs.append(slots[j])
                    if pool.tr is not None:
                        pool.tr(layer, "Read", pages[j], int(slots[j]))
            blk = np.zeros((G, KM), np.int64)
            blk[gi_idx, pos] = b_idx
            ok = np.zeros((G, KM), bool)
            ok[gi_idx, pos] = True
            hb = np.repeat(blk, hpu, axis=0)
            hok = np.repeat(ok, hpu, axis=0) & np.take_along_axis(sel, np.minimum(hb, pl["nb"] - 1), 1)
            tok = hb[:, :, None] * bs + np.arange(bs)[None, None]
            valid[b] = (hok[:, :, None] & (tok < n)).reshape(self.n_kv, -1)
            head_blk[b], head_ok[b] = hb, hok
            r.st["needed"] += len(pages)
            r.st["hits"] += len(pages) - len(byp)
            r.st["bypass"] += len(byp)
            mine = r.prefetched.get(layer, set())
            used = mine & set(pages)
            r.st["pf_used"] += len(used)
            r.st["pf_wasted"] += len(mine) - len(used)
            r.prefetched[layer] = set()
        if rs:
            idx = torch.from_numpy(np.array([rb, rg, rp], np.int64)).to(dev)
            st = torch.from_numpy(np.array(rs, np.int64)).to(dev)
            K[idx[0], idx[1], idx[2]] = pool.t1_k[st]
            V[idx[0], idx[1], idx[2]] = pool.t1_v[st]
        if ysrc:                                          # synchronous reads from T2: stalls
            idx = torch.from_numpy(np.array([yb, yg, yp], np.int64)).to(dev)
            src = torch.tensor(ysrc)
            K[idx[0], idx[1], idx[2]] = store.kp[layer][src].to(dev)
            V[idx[0], idx[1], idx[2]] = store.vp[layer][src].to(dev)
        if cfg.check:
            for b, pl in enumerate(plans):
                self._check_pages(layer, pl["pages"], K[b], V[b], pl["gi"], pl["bi"], pl["pos"], pl["n"])

        Kh = K.permute(0, 1, 3, 2, 4, 5).reshape(B, self.n_kv, KM * bs, self.d).float()
        Vh = V.permute(0, 1, 3, 2, 4, 5).reshape(B, self.n_kv, KM * bs, self.d).float()
        vt = torch.from_numpy(valid).to(dev)
        q = query[:, :, 0, :].float()                                           # [B, H, D]
        logits = torch.einsum("bhnd,bhd->bhn", Kh.repeat_interleave(g, 1), q) * scaling
        logits = logits.masked_fill(~vt.repeat_interleave(g, 1), float("-inf"))
        probs = torch.softmax(logits, -1)
        out = torch.einsum("bhn,bhnd->bhd", probs, Vh.repeat_interleave(g, 1))
        if self.cfg.mode == "sparse":                     # observed mass per (head, block), kept on device
            hm = probs.view(B, self.n_kv, g, KM, bs).sum(-1).mean(2)             # [B, Hkv, KM]
            hm = hm * torch.from_numpy(head_ok).to(dev)
            full = torch.zeros((B, self.n_kv, NB + 1), dtype=hm.dtype, device=dev)
            hb = torch.from_numpy(np.where(head_ok, head_blk, NB)).to(dev)      # unused slots -> dummy column
            full.scatter_add_(2, hb, hm)
            for b, pl in enumerate(plans):
                pl["r"].obs[layer] = full[b, :, :pl["nb"]]
        return out[:, None].to(query.dtype)

    def _check_pages(self, layer, pages, K, V, gi_idx, b_idx, pos, n):
        """NoStaleRead at run time: every page read equals its T2 copy (valid tokens only)."""
        bs = self.cfg.block_size
        if self.cuda:
            torch.cuda.synchronize()
        for j, u in enumerate(pages):
            src = self.store.resolve(u)
            valid = min(bs, n - int(b_idx[j]) * bs)
            kt, vt = self.store.kp[layer][src][:, :valid], self.store.vp[layer][src][:, :valid]
            got_k = K[gi_idx[j], pos[j]][:, :valid].to(kt.device)
            got_v = V[gi_idx[j], pos[j]][:, :valid].to(vt.device)
            if not (torch.equal(got_k, kt) and torch.equal(got_v, vt)):
                raise AssertionError(f"stale read: layer {layer} page {u}")
            self.checks += 1

    # -- request lifecycle --------------------------------------------------------------------
    def _finish(self, r: Request):
        for vb in r.blocks:
            if self.store.release(vb):
                for pool in self.pools:
                    for gi in range(self.G):
                        pool.drop(vb * self.G + gi)
        r.done = True
        r.st["t_done"] = time.perf_counter()

    def _observe(self, reqs: List[Request]):
        """This step's attention masses for every request and layer: one transfer, then APF history."""
        items = [(r, l, t) for r in reqs if r.apf is not None for l, t in r.obs.items()]
        if not items:
            return
        flat = self._to_host(torch.cat([t.reshape(-1).float() for *_, t in items])).numpy()
        o = 0
        for r, l, t in items:
            r.apf.observe(l, flat[o:o + t.numel()].reshape(t.shape))
            o += t.numel()
        for r in reqs:
            r.obs = {}

    def _finished(self, r: Request, eos: Set[int]) -> bool:
        return (len(r.gen) >= r.max_new or r.gen[-1] in eos or (r.stop is not None and r.stop(r.gen)))

    @torch.no_grad()
    def run(self, requests: List[Request], t2_blocks: Optional[int] = None) -> dict:
        bs = self.cfg.block_size
        if self.store is None:
            rows = t2_blocks or sum(math.ceil((q.input_ids.shape[1] + q.max_new + 1) / bs) + 1 for q in requests)
            pin = self.cuda and self.cfg.t2_device == "cpu"
            self.store = T2Store(self.L, rows, self.n_kv, self.G, self.hpu, bs, self.d, self.dtype,
                                 self.cfg.t2_device, pin)
        eos = self.model.config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        queue = deque(sorted(requests, key=lambda q: q.arrival))
        active: List[Request] = []
        t_start = self.t_start = time.perf_counter()
        n_tokens = 0
        _rt._ACTIVE = self
        try:
            prefilling: Optional[Request] = None
            while queue or active or prefilling:
                if prefilling is None and queue and len(active) < self.cfg.max_batch \
                        and queue[0].arrival <= self.step:
                    prefilling = queue.popleft()
                    prefilling.st["t_admit"] = time.perf_counter()
                    self._start_prefill(prefilling)
                if prefilling is not None:
                    first = self._prefill_chunk(prefilling)
                    if first is not None:
                        r, prefilling = prefilling, None
                        r.gen = [first]
                        r.st["t_first"] = time.perf_counter()
                        n_tokens += 1
                        if self._finished(r, eos):
                            self._finish(r)
                        else:
                            active.append(r)
                if not active:
                    if prefilling is None:
                        self.step += 1
                    continue
                self.batch = active
                ids = torch.tensor([[r.gen[-1]] for r in active], device=self.model.device)
                pos = torch.tensor([[r.length[0]] for r in active], device=self.model.device)
                out = self.model(input_ids=ids, position_ids=pos, cache=self.cache, use_cache=True,
                                 attention_mask={"full_attention": None}, logits_to_keep=1)
                nxt = self._to_host(out.logits[:, -1].argmax(-1)).tolist()
                self._observe(active)
                self.step += 1
                still = []
                for r, t in zip(active, nxt):
                    r.gen.append(t)
                    r.st["steps"] += 1
                    n_tokens += 1
                    if r.apf is not None:
                        r.apf.end_step()
                    if self._finished(r, eos):
                        self._finish(r)
                    else:
                        still.append(r)
                active = still
                self.batch = active
                for r in active:                     # layer 0 of the next step: temporal only
                    self._plan(r, 0, None, None, self._tick(0))
            if self.cuda:
                torch.cuda.synchronize()
        finally:
            _rt._ACTIVE = None
        wall = time.perf_counter() - t_start
        for r in requests:
            if r.gen and r.gen[-1] in eos:
                r.gen = r.gen[:-1]
        return self.summary(requests, wall, n_tokens)

    def summary(self, requests: List[Request], wall: float, n_tokens: int) -> dict:
        agg = {k: sum(r.st[k] for r in requests) for k in
               ("steps", "needed", "hits", "misses", "bypass", "late", "wait_s", "pf_issued", "pf_used",
                "pf_wasted", "shared_blocks")}
        tok = max(agg["steps"], 1)
        def pct(xs, q):
            xs = sorted(xs)
            return xs[min(len(xs) - 1, int(q * len(xs)))] * 1e3 if xs else 0.0
        ttft = [r.st["t_first"] - self.t_start for r in requests]           # includes queueing
        ttft_admit = [r.st["t_first"] - r.st["t_admit"] for r in requests]  # prefill only
        tpot = [(r.st["t_done"] - r.st["t_first"]) / r.st["steps"] for r in requests if r.st["steps"]]
        return {
            "requests": len(requests), "tokens": n_tokens, "wall_s": wall, "tok_per_s": n_tokens / wall,
            "hit_rate": (agg["needed"] - agg["misses"] - agg["bypass"]) / max(agg["needed"], 1),   # already in T1
            "demand_per_token": agg["misses"] / tok, "bypass_per_token": agg["bypass"] / tok,
            "late_per_token": agg["late"] / tok, "wait_ms_per_token": agg["wait_s"] / tok * 1e3,
            "prefetch_precision": agg["pf_used"] / max(agg["pf_issued"], 1),
            "prefetch_wasted": agg["pf_wasted"], "shared_blocks": agg["shared_blocks"],
            "ttft_ms_p50": pct(ttft, 0.5), "ttft_ms_p99": pct(ttft, 0.99),
            "prefill_ms_p50": pct(ttft_admit, 0.5),
            "tpot_ms_p50": pct(tpot, 0.5), "tpot_ms_p99": pct(tpot, 0.99),
            "evictions": sum(p.evictions for p in self.pools), "checks": self.checks,
            "host_syncs_per_token": self.host_syncs / tok,
            **{"link_" + k: v for k, v in self.link.stats.summary().items()},
        }


def serve(model, cfg: EngineConfig, requests: List[Request]) -> dict:
    eng = Engine(model, cfg)
    try:
        return eng.run(requests)
    finally:
        eng.close()
