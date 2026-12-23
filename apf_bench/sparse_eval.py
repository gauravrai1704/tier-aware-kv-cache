"""Task accuracy when decode attention is restricted to a predictor's blocks.

``evaluate.py`` measures how much attention mass a predictor keeps. This script
asks the question that matters downstream: **does the model still answer
correctly** when, at every decode step, each (layer, KV head) attends only to
the ``k = ceil(budget * n_blocks)`` blocks that the predictor selected?

Setup, per prompt:
* Prefill is dense (as in Quest, InfiniGen and ShadowKV) and runs once. Its KV
  cache is copied for every configuration.
* Decoding is greedy. Unselected blocks are masked out of the softmax, which is
  exactly what a GPU without those blocks resident could compute.
* Predictors run **online**: history-based ones only see the attention that the
  sparse model actually computed, so a block that is never selected is never
  observed. This feedback loop does not exist in an offline trace replay.

Reported: task accuracy; accuracy on the prompts the dense model solved
(retention); and agreement with the dense generation (share of positions where
the sparse model emits the same token as the dense one).

Example
-------
    python -m apf_bench.sparse_eval --workload niah_single --workload niah_multikey \
        --ctx 4096 --samples 10 --budgets 0.02 0.05 0.1 --out sparse_results.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

from apf_bench.predictors import _recency_prior
from policies.apf_v2 import APFv2, APFv2Config
from apf_bench.workloads import WORKLOADS

POLICIES = ["dense", "oracle", "sink_window", "prev_step", "prev_step_fullobs", "ema_0.5", "h2o_cumulative",
            "legacy_apf", "xlayer_speculation", "quest",
            "apf_v2", "apf_v2_r32", "apf_v2_r16", "apf_v2_r8", "apf_v2_spec_only", "apf_v2_max"]
# APF v2 variants (policies/apf_v2.py):
#   apf_v2            full keys for speculation (upper bound of the design)
#   apf_v2_r32/16/8   32 / 16 / 8 key channels per head kept resident as a sketch
#   apf_v2_spec_only  ablation: whole free budget to speculation, no temporal part
#   apf_v2_max        ablation: max(spec, temporal) ranking instead of the slot split
V2_CONFIGS = {"apf_v2": dict(sketch_channels=None), "apf_v2_r32": dict(sketch_channels=32), "apf_v2_r16": dict(sketch_channels=16),
              "apf_v2_r8": dict(sketch_channels=8), "apf_v2_spec_only": dict(sketch_channels=None, spec_share=1.0),
              "apf_v2_max": dict(sketch_channels=None, combine="max")}
HISTORY = {"prev_step", "prev_step_fullobs", "ema_0.5", "h2o_cumulative", "legacy_apf", "sink_window"}
# prev_step_fullobs is a diagnostic, not a realisable policy: its history is the *dense*
# attention of earlier steps, which a sparse system never computes. The gap between it
# and prev_step is the cost of the observation feedback loop.

_CTRL: Optional["SparseController"] = None
_PREFILL_SEED: Optional[Dict[int, np.ndarray]] = None   # layer -> [Hkv, nb] while prefill is recorded
_PREFILL_KABS: Dict[int, np.ndarray] = {}                 # layer -> [Hkv, D] mean |K| over the prompt
_PREFILL_QABS: Dict[int, np.ndarray] = {}                 # layer -> [Hkv, D] mean |Q| of the seed window
SEED_WINDOW = 16                                          # last prompt tokens whose attention seeds history
_SEED_BLOCK_SIZE = 16


def _pad(x: np.ndarray, nb: int) -> np.ndarray:
    out = np.zeros(x.shape[:-1] + (nb,), np.float32)
    n = min(nb, x.shape[-1])
    out[..., :n] = x[..., :n]
    return out


class SparseController:
    def __init__(self, policy: str, budget: float, lookahead: int, granularity: str,
                 n_layers: int, n_kv: int, block_size: int, max_blocks: int, keep_recent: int = 1,
                 seed: Optional[np.ndarray] = None, key_abs_mean: Optional[Dict[int, np.ndarray]] = None,
                 query_abs_mean: Optional[Dict[int, np.ndarray]] = None):
        self.policy, self.budget, self.d = policy, budget, lookahead
        self.gran, self.L, self.H, self.bs = granularity, n_layers, n_kv, block_size
        self.B, self.keep_recent = max_blocks, keep_recent
        self.t = 0
        self.active = False
        self.attn_inputs: Dict[int, tuple] = {}
        # observed (sparse) block mass per step: list over steps of [L, H, B]
        self.obs: List[np.ndarray] = []
        self.cur = np.zeros((n_layers, n_kv, max_blocks), np.float32)
        self.cur_true = np.zeros_like(self.cur)
        self.obs_true: List[np.ndarray] = []
        self.ema: List[np.ndarray] = []
        self.cum: List[np.ndarray] = []
        self.legacy_pred: List[np.ndarray] = []
        # Prefill attention ([L, H, B]); dense, so observing it costs nothing extra.
        # It stands in for history before the first decode step (as H2O / SnapKV do).
        self.seed = seed
        self.legacy_seed = None
        self.v2 = None
        if policy in V2_CONFIGS:
            cfg = APFv2Config(block_size=block_size, keep_recent=keep_recent, **V2_CONFIGS[policy])
            self.v2 = APFv2(cfg, n_layers, n_kv, seed=seed, key_abs_mean=key_abs_mean,
                            query_abs_mean=query_abs_mean)
        if policy == "legacy_apf":
            import os
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            sys.path.insert(0, root)
            from policies.speculative_prefetcher import AttentionPatternForecaster
            np.random.seed(0)
            self.apf = AttentionPatternForecaster(request_id=0, block_ids=list(range(max_blocks)))
            if seed is not None:
                self.legacy_seed = self.apf.observe(seed.mean(axis=(0, 1))).predicted_attention

    # -- step bookkeeping ----------------------------------------------------
    def end_step(self):
        o = self.cur.copy()
        self.obs.append(o)
        prev_ema = self.ema[-1] if self.ema else self.seed
        prev_cum = self.cum[-1] if self.cum else self.seed
        self.ema.append(o if prev_ema is None else 0.5 * o + 0.5 * prev_ema)
        self.cum.append(o if prev_cum is None else o + prev_cum)
        if self.policy == "legacy_apf":
            self.legacy_pred.append(self.apf.observe(o.mean(axis=(0, 1))).predicted_attention)
        self.obs_true.append(self.cur_true.copy())
        if self.v2 is not None:
            self.v2.end_step()
        self.cur = np.zeros_like(self.cur)
        self.cur_true = np.zeros_like(self.cur_true)
        self.t += 1

    def pre_attn_hook(self, module, args, kwargs):
        if self.active:
            self.attn_inputs[module.layer_idx] = (kwargs.get("hidden_states", args[0] if args else None),
                                                  kwargs.get("position_embeddings"))

    # -- scoring ---------------------------------------------------------------
    def _history(self, layer: int, nb: int) -> Optional[np.ndarray]:
        s = self.t - self.d
        if self.policy == "legacy_apf":
            pred = self.legacy_pred[s] if s >= 0 else self.legacy_seed
            return None if pred is None else np.broadcast_to(_pad(pred, nb), (self.H, nb))
        src = {"prev_step": self.obs, "prev_step_fullobs": self.obs_true,
               "ema_0.5": self.ema, "h2o_cumulative": self.cum}.get(self.policy)
        if src is None:
            return None
        x = src[s] if s >= 0 else self.seed
        if x is None:
            return None
        x = x.mean(axis=(0, 1), keepdims=True)[0] if self.gran == "block" else x[layer]
        return np.broadcast_to(_pad(x, nb), (self.H, nb))

    def scores(self, module, layer, q, k, scaling, g, nb, true_mass) -> Optional[np.ndarray]:
        p = self.policy
        if p == "oracle":
            return true_mass
        if p == "sink_window":
            return np.broadcast_to(_recency_prior(nb, nb), (self.H, nb))
        if p in HISTORY:
            h = self._history(layer, nb)
            return h if h is not None else np.broadcast_to(_recency_prior(nb, nb), (self.H, nb))
        if p == "quest":
            n_kv, n, d = k.shape
            pad = nb * self.bs - n
            kp = torch.cat([k, k[:, -1:, :].expand(n_kv, pad, d)], 1) if pad else k
            kb = kp.view(n_kv, nb, self.bs, d)
            kmin, kmax = kb.amin(2).repeat_interleave(g, 0), kb.amax(2).repeat_interleave(g, 0)
            ub = torch.maximum(q[:, None] * kmin, q[:, None] * kmax).sum(-1)
            return ub.view(n_kv, g, nb).amax(1).numpy()
        if self.v2 is not None:
            qp = self._predicted_query(module, layer)
            spec = self.v2.speculate(layer, qp, k, g, scaling) if qp is not None else None
            kk = max(1, min(nb, math.ceil(self.budget * nb)))
            return self.v2.select(spec, self.v2.temporal(layer, nb), nb, kk)    # bool mask
        if p == "xlayer_speculation":
            prev = self.attn_inputs.get(layer - 1)
            if layer == 0 or prev is None:          # no previous layer: reuse last step's layer-0 attention
                if self.obs:
                    return _pad(self.obs[-1][layer], nb)
                if self.seed is not None:
                    return _pad(self.seed[layer], nb)
                return np.broadcast_to(_recency_prior(nb, nb), (self.H, nb))
            qp = self._predicted_query(module, layer)
            kr = k.repeat_interleave(g, 0)
            pp = torch.softmax(torch.einsum("hnd,hd->hn", kr, qp) * scaling, -1)
            return _block_mass(pp, self.H, g, self.bs, nb).numpy()
        raise ValueError(p)

    def _predicted_query(self, module, layer) -> Optional[torch.Tensor]:
        """Layer l's query from layer l-1's attention input (one layer of lead time)."""
        prev = self.attn_inputs.get(layer - 1)
        if layer == 0 or prev is None or prev[1] is None:
            return None
        h_prev, (cos, sin) = prev
        rope = sys.modules[type(module).__module__].apply_rotary_pos_emb
        qp = module.q_proj(h_prev).view(1, 1, -1, module.head_dim).transpose(1, 2)
        qp, _ = rope(qp, qp, cos, sin)
        return qp[0, :, 0, :].float()

    def keep_mask(self, scores: np.ndarray, nb: int) -> np.ndarray:
        if isinstance(scores, np.ndarray) and scores.dtype == bool:
            return scores
        k = max(1, min(nb, math.ceil(self.budget * nb)))
        s = np.nan_to_num(np.array(scores, np.float32), nan=-1e30, neginf=-1e30, posinf=1e30)
        if self.keep_recent:
            s[:, max(0, nb - self.keep_recent):] = np.inf
        idx = np.argpartition(-s, k - 1, axis=-1)[:, :k]
        m = np.zeros((self.H, nb), bool)
        np.put_along_axis(m, idx, True, axis=-1)
        return m


def _block_mass(probs, n_kv, g, bs, nb):
    hq, n = probs.shape
    p = torch.nn.functional.pad(probs, (0, nb * bs - n)).view(hq, nb, bs).sum(-1)
    return p.view(n_kv, g, nb).mean(1)


def _sparse_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if _PREFILL_SEED is not None and query.shape[2] > 1:
        _record_prefill_seed(module, query, key, scaling if scaling is not None else module.scaling)
    c = _CTRL
    if c is None or not c.active or query.shape[2] != 1 or c.policy == "dense":
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout=dropout, scaling=scaling, **kwargs)
    scaling = scaling if scaling is not None else module.scaling
    layer, g = module.layer_idx, module.num_key_value_groups
    q = query[0, :, 0, :].float()                       # [Hq, D]
    k, v = key[0].float(), value[0].float()             # [Hkv, N, D]
    n_kv, n, _ = k.shape
    nb = math.ceil(n / c.bs)
    kr, vr = k.repeat_interleave(g, 0), v.repeat_interleave(g, 0)
    logits = torch.einsum("hnd,hd->hn", kr, q) * scaling  # [Hq, N]
    true_mass = None
    if c.policy in ("oracle", "prev_step_fullobs"):
        true_mass = _block_mass(torch.softmax(logits, -1), n_kv, g, c.bs, nb).numpy()
        c.cur_true[layer, :, :nb] = true_mass
    keep = c.keep_mask(c.scores(module, layer, q, k, scaling, g, nb, true_mass), nb)    # [Hkv, nb]
    tok_keep = torch.from_numpy(np.repeat(keep, c.bs, axis=1)[:, :n]).repeat_interleave(g, 0)
    probs = torch.softmax(logits.masked_fill(~tok_keep, float("-inf")), -1)
    out = torch.einsum("hn,hnd->hd", probs, vr)          # [Hq, D]
    c.cur[layer, :, :nb] = _block_mass(probs, n_kv, g, c.bs, nb).numpy()
    if c.v2 is not None:
        c.v2.observe(layer, c.cur[layer, :, :nb])
    return out.to(query.dtype)[None, None], None         # [1, 1, Hq, D]


@torch.no_grad()
def _record_prefill_seed(module, query, key, scaling, window: int = SEED_WINDOW):
    """Block mass of the last ``window`` prompt queries (SnapKV's observation window)."""
    g = module.num_key_value_groups
    k = key[0].float()
    n_kv, n, _ = k.shape
    w = min(window, query.shape[2])
    q = query[0, :, -w:, :].float()                                # [Hq, w, D]
    logits = torch.einsum("hnd,hwd->hwn", k.repeat_interleave(g, 0), q) * scaling
    pos = torch.arange(n)[None, :] > (n - w + torch.arange(w))[:, None]   # causal
    probs = torch.softmax(logits.masked_fill(pos[None], float("-inf")), -1).mean(1)
    nb = math.ceil(n / _SEED_BLOCK_SIZE)
    _PREFILL_SEED[module.layer_idx] = _block_mass(probs, n_kv, g, _SEED_BLOCK_SIZE, nb).numpy()
    _PREFILL_KABS[module.layer_idx] = k.abs().mean(1).numpy()
    _PREFILL_QABS[module.layer_idx] = q.abs().mean(1).view(n_kv, g, -1).mean(1).numpy()


def _register():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register("apf_sparse", _sparse_attention)
    AttentionMaskInterface.register("apf_sparse", sdpa_mask)


def _cache_of(out):
    for name in ("cache", "past_key_values"):
        c = getattr(out, name, None)
        if c is not None:
            return c
    raise RuntimeError("model output carries no KV cache")


@torch.no_grad()
def decode(model, tok, ctrl: SparseController, cache, first_tok: int, answers: List[str],
           max_new: int, stop_on_answer: bool) -> List[int]:
    global _CTRL
    eos = model.config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    gen, nxt = [first_tok], torch.tensor([[first_tok]], device=model.device)
    _CTRL = ctrl
    ctrl.active = True
    try:
        for _ in range(max_new):
            out = model(input_ids=nxt, cache=cache, use_cache=True)
            cache = _cache_of(out)
            ctrl.end_step()
            nxt = out.logits[:, -1:].argmax(-1)
            if nxt.item() in eos:
                break
            gen.append(nxt.item())
            if stop_on_answer and answers and all(a in tok.decode(gen) for a in answers):
                break
    finally:
        ctrl.active = False
        _CTRL = None
    return gen


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--workload", choices=sorted(WORKLOADS), action="append")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--granularity", choices=["head", "block"], default="head",
                    help="block: one block set for all layers/heads (history policies only)")
    ap.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--no-stop-on-answer", action="store_true")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="first sample index (to resume a run)")
    ap.add_argument("--no-prefill-seed", action="store_true",
                    help="history predictors start empty instead of from prefill attention")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    global _PREFILL_SEED, _SEED_BLOCK_SIZE
    _SEED_BLOCK_SIZE = a.block_size

    from transformers import AutoModelForCausalLM, AutoTokenizer
    _register()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                 attn_implementation="apf_sparse").to(a.device).eval()
    cfg = model.config
    attn_mods = [m for m in model.modules() if hasattr(m, "q_proj") and hasattr(m, "layer_idx")]
    policies = [p for p in a.policies if a.granularity == "head" or p in HISTORY | {"dense"}]

    rows = []
    for wl in a.workload or ["niah_single"]:
        for i in range(a.start, a.start + a.samples):
            prompt = WORKLOADS[wl](tok, a.ctx, random.Random(f"{a.seed}-{wl}-{i}"))
            ids = tok.apply_chat_template([{"role": "user", "content": prompt.text}], add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True)["input_ids"].to(a.device)
            t0 = time.time()
            _PREFILL_SEED = None if a.no_prefill_seed else {}
            try:
                with torch.no_grad():
                    out = model(input_ids=ids, use_cache=True)
                seed_by_layer, _PREFILL_SEED = _PREFILL_SEED, None
            finally:
                _PREFILL_SEED = None
            base_cache, first = _cache_of(out), int(out.logits[0, -1].argmax())
            plen, mb = ids.shape[1], math.ceil((ids.shape[1] + a.max_new + 1) / a.block_size)
            seed = None
            if seed_by_layer:
                seed = np.zeros((cfg.num_hidden_layers, cfg.num_key_value_heads, mb), np.float32)
                for layer, sm in seed_by_layer.items():
                    seed[layer, :, :sm.shape[-1]] = sm
            dense_gen = None
            for pol in policies:
                for b in ([1.0] if pol == "dense" else a.budgets):
                    ctrl = SparseController(pol, b, a.lookahead, a.granularity, cfg.num_hidden_layers,
                                            cfg.num_key_value_heads, a.block_size, mb, seed=seed,
                                            key_abs_mean=dict(_PREFILL_KABS),
                                            query_abs_mean=dict(_PREFILL_QABS))
                    hooks = [m.register_forward_pre_hook(ctrl.pre_attn_hook, with_kwargs=True) for m in attn_mods]
                    try:
                        gen = decode(model, tok, ctrl, copy.deepcopy(base_cache), first, prompt.answers,
                                     a.max_new, not a.no_stop_on_answer)
                    finally:
                        for h in hooks:
                            h.remove()
                    text = tok.decode(gen, skip_special_tokens=True)
                    if pol == "dense":
                        dense_gen = gen
                    n = min(len(gen), len(dense_gen))
                    agree = sum(x == y for x, y in zip(gen[:n], dense_gen[:n])) / max(len(dense_gen), 1)
                    rows.append({"workload": wl, "sample": i, "prompt_tokens": plen, "policy": pol, "budget": b,
                                 "correct": bool(prompt.answers) and all(x in text for x in prompt.answers),
                                 "agreement": agree, "generated": text[:200]})
            done = [r for r in rows if r["workload"] == wl and r["sample"] == i]
            print(f"{wl}#{i} ({plen} tok, {time.time() - t0:.0f}s): "
                  + " ".join(f"{r['policy']}@{r['budget']:g}={'Y' if r['correct'] else 'n'}" for r in done), flush=True)
            if a.out:                                   # save after every prompt
                with open(a.out, "w") as f:
                    json.dump({"args": vars(a), "model": a.model, "rows": rows}, f, indent=1)

    _report(rows, a)


def _report(rows, a):
    dense_ok = {(r["workload"], r["sample"]) for r in rows if r["policy"] == "dense" and r["correct"]}
    n_prompts = len({(r["workload"], r["sample"]) for r in rows})
    print(f"\n# Sparse-decode accuracy | {a.model} | ctx≈{a.ctx} | {n_prompts} prompts "
          f"| granularity={a.granularity} | lookahead={a.lookahead} | prefill seed={not a.no_prefill_seed} | dense solved {len(dense_ok)}/{n_prompts}")
    print("# cell = accuracy / retention on dense-solved | token agreement with dense\n")
    budgets = a.budgets
    print("| policy | " + " | ".join(f"budget {b:.0%}" for b in budgets) + " |")
    print("|---|" + "---|" * len(budgets))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["policy"], r["budget"])].append(r)
    for pol in POLICIES:
        cells = []
        for b in budgets:
            rs = groups.get((pol, 1.0 if pol == "dense" else b))
            if not rs:
                cells.append("-")
                continue
            acc = np.mean([r["correct"] for r in rs])
            ret = [r["correct"] for r in rs if (r["workload"], r["sample"]) in dense_ok]
            agr = np.mean([r["agreement"] for r in rs])
            cells.append(f"{acc:.2f} / {np.mean(ret) if ret else float('nan'):.2f} / {agr:.2f}")
        if any(c != "-" for c in cells):
            print(f"| {pol} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
