"""Record per-block attention during real decoding.

For every decode step t, layer l and KV head h, three arrays of shape
[T, L, H_kv, B] are stored (B = number of KV blocks of ``block_size`` tokens):

``mass``    ground truth: softmax attention mass that the real query put on each
            block, averaged over the query heads that share the KV head (GQA).
``quest``   the Quest upper bound (Tang et al., ICML 2024) per block, from
            per-block min/max keys and the *current* query (same-step selector).
``xlayer``  cross-layer speculation in the style of InfiniGen (Lee et al., OSDI
            2024): layer l's attention predicted from the attention input of
            layer l-1 passed through layer l's own W_q and RoPE. This gives a
            one-layer prefetch horizon. Full keys are used, so this is an upper
            bound on InfiniGen's partial-channel variant. Layer 0 has none
            (``xlayer_valid`` is False there).

The model runs exactly as usual: the hook only observes and then calls the stock
SDPA kernel, so the generated text is the model's real output.

Example
-------
    python -m apf_bench.trace --model Qwen/Qwen2.5-0.5B-Instruct \
        --workload niah_multikey --ctx 4096 --steps 48 --samples 4 --out traces/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from apf_bench.workloads import WORKLOADS

_ACTIVE: Optional["Recorder"] = None


class Recorder:
    def __init__(self, n_layers: int, n_kv: int, block_size: int, max_blocks: int, steps: int):
        self.bs = block_size
        shape = (steps, n_layers, n_kv, max_blocks)
        self.mass = np.zeros(shape, np.float16)
        self.quest = np.zeros(shape, np.float32)
        self.xlayer = np.zeros(shape, np.float16)
        self.nblocks = np.zeros(steps, np.int32)
        self.step = -1
        self.active = False
        self.attn_inputs: Dict[int, tuple] = {}   # layer -> (normed hidden, (cos, sin))

    # -- hooks -------------------------------------------------------------
    def pre_attn_hook(self, module, args, kwargs):
        if self.active:
            h = kwargs.get("hidden_states", args[0] if args else None)
            self.attn_inputs[module.layer_idx] = (h, kwargs.get("position_embeddings"))

    def _block_mass(self, probs: torch.Tensor, n_kv: int, g: int) -> torch.Tensor:
        """probs [Hq, N] -> per-KV-head block mass [Hkv, nb]."""
        hq, n = probs.shape
        nb = math.ceil(n / self.bs)
        p = F.pad(probs, (0, nb * self.bs - n)).view(hq, nb, self.bs).sum(-1)
        return p.view(n_kv, g, nb).mean(1)

    @torch.no_grad()
    def observe(self, module, query, key, scaling):
        t, layer = self.step, module.layer_idx
        g = module.num_key_value_groups
        q = query[0, :, 0, :].float()                      # [Hq, D]
        k = key[0].float()                                 # [Hkv, N, D]
        n_kv, n, d = k.shape
        nb = math.ceil(n / self.bs)
        kr = k.repeat_interleave(g, 0)                     # [Hq, N, D]

        probs = torch.softmax(torch.einsum("hnd,hd->hn", kr, q) * scaling, -1)
        self.mass[t, layer, :, :nb] = self._block_mass(probs, n_kv, g).numpy()
        self.nblocks[t] = nb

        # Quest: per-block channel-wise min/max keys, upper bound of q.k
        pad = nb * self.bs - n
        kp = torch.cat([k, k[:, -1:, :].expand(n_kv, pad, d)], 1) if pad else k
        kb = kp.view(n_kv, nb, self.bs, d)
        kmin = kb.amin(2).repeat_interleave(g, 0)          # [Hq, nb, D]
        kmax = kb.amax(2).repeat_interleave(g, 0)
        qq = q[:, None, :]
        ub = torch.maximum(qq * kmin, qq * kmax).sum(-1)   # [Hq, nb]
        self.quest[t, layer, :, :nb] = ub.view(n_kv, g, nb).amax(1).numpy()

        # Cross-layer speculation from layer-1's attention input
        prev = self.attn_inputs.get(layer - 1)
        if layer > 0 and prev is not None and prev[1] is not None:
            h_prev, (cos, sin) = prev
            rope = sys.modules[type(module).__module__].apply_rotary_pos_emb
            qp = module.q_proj(h_prev).view(1, 1, -1, module.head_dim).transpose(1, 2)
            qp, _ = rope(qp, qp, cos, sin)
            qp = qp[0, :, 0, :].float()
            pp = torch.softmax(torch.einsum("hnd,hd->hn", kr, qp) * scaling, -1)
            self.xlayer[t, layer, :, :nb] = self._block_mass(pp, n_kv, g).numpy()


def _trace_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    rec = _ACTIVE
    if rec is not None and rec.active and query.shape[2] == 1:
        rec.observe(module, query, key, scaling if scaling is not None else module.scaling)
    return sdpa_attention_forward(module, query, key, value, attention_mask,
                                  dropout=dropout, scaling=scaling, **kwargs)


def _register():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register("apf_trace", _trace_attention)
    AttentionMaskInterface.register("apf_trace", sdpa_mask)


def load_model(name: str, dtype: str = "float32", device: str = "cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _register()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=getattr(torch, dtype), attn_implementation="apf_trace").to(device).eval()
    return tok, model


def _cache_of(out):
    for name in ("cache", "past_key_values"):
        c = getattr(out, name, None)
        if c is not None:
            return c
    raise RuntimeError("model output carries no KV cache")


def _attn_modules(model):
    return [m for m in model.modules() if hasattr(m, "q_proj") and hasattr(m, "layer_idx")]


@torch.no_grad()
def trace_prompt(tok, model, prompt, steps: int, block_size: int = 16) -> dict:
    global _ACTIVE
    cfg = model.config
    msgs = [{"role": "user", "content": prompt.text}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = ids["input_ids"].to(model.device)
    plen = ids.shape[1]
    max_blocks = math.ceil((plen + steps) / block_size)
    rec = Recorder(cfg.num_hidden_layers, cfg.num_key_value_heads, block_size, max_blocks, steps)
    hooks = [m.register_forward_pre_hook(rec.pre_attn_hook, with_kwargs=True) for m in _attn_modules(model)]
    _ACTIVE = rec
    try:
        t0 = time.time()
        out = model(input_ids=ids, use_cache=True)
        prefill_s = time.time() - t0
        cache = _cache_of(out)
        nxt = out.logits[:, -1:].argmax(-1)
        gen = [nxt.item()]
        rec.active = True
        t0 = time.time()
        n_done = 0
        for t in range(steps):
            rec.step = t
            out = model(input_ids=nxt, cache=cache, use_cache=True)
            cache = _cache_of(out)
            nxt = out.logits[:, -1:].argmax(-1)
            n_done = t + 1
            if nxt.item() == tok.eos_token_id or nxt.item() in (cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]):
                break
            gen.append(nxt.item())
        decode_s = time.time() - t0
    finally:
        _ACTIVE = None
        for h in hooks:
            h.remove()

    text = tok.decode(gen, skip_special_tokens=True)
    correct = bool(prompt.answers) and all(a in text for a in prompt.answers)
    return {
        "mass": rec.mass[:n_done], "quest": rec.quest[:n_done], "xlayer": rec.xlayer[:n_done],
        "nblocks": rec.nblocks[:n_done],
        "meta": {
            "model": cfg._name_or_path, "workload": prompt.workload, "prompt_tokens": plen,
            "block_size": block_size, "steps": n_done, "answers": prompt.answers,
            "generated": text, "correct": correct if prompt.answers else None,
            "prefill_s": round(prefill_s, 2), "decode_s": round(decode_s, 2), **prompt.meta,
        },
    }


def save_trace(path: str, tr: dict):
    np.savez_compressed(path, mass=tr["mass"], quest=tr["quest"], xlayer=tr["xlayer"],
                        nblocks=tr["nblocks"], meta=np.array(json.dumps(tr["meta"])))


def load_trace(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {"mass": z["mass"].astype(np.float32), "quest": z["quest"],
            "xlayer": z["xlayer"].astype(np.float32), "nblocks": z["nblocks"],
            "meta": json.loads(str(z["meta"]))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--workload", choices=sorted(WORKLOADS), action="append")
    ap.add_argument("--ctx", type=int, default=4096, help="approximate haystack length in tokens")
    ap.add_argument("--steps", type=int, default=48, help="decode steps to trace")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="traces")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    tok, model = load_model(a.model, a.dtype, a.device)
    mtag = a.model.split("/")[-1]
    for wl in a.workload or ["niah_multikey"]:
        for i in range(a.samples):
            rng = random.Random(f"{a.seed}-{wl}-{i}")
            prompt = WORKLOADS[wl](tok, a.ctx, rng)
            tr = trace_prompt(tok, model, prompt, a.steps, a.block_size)
            path = os.path.join(a.out, f"{mtag}_{wl}_ctx{a.ctx}_s{a.seed}_{i}.npz")
            save_trace(path, tr)
            m = tr["meta"]
            print(f"{os.path.basename(path)}: prompt={m['prompt_tokens']} tok, steps={m['steps']}, "
                  f"correct={m['correct']}, prefill={m['prefill_s']}s decode={m['decode_s']}s | "
                  f"{m['generated'][:60]!r}", flush=True)


if __name__ == "__main__":
    main()
