"""End-to-end benchmark of the tiered KV runtime: answer accuracy + system counters.

For each prompt, the dense reference is an ordinary HF cache (everything in
T1). The tiered configurations are then run on the same prompt. Reported per
configuration:

* accuracy (all answers in the output) and agreement with the dense tokens
* T1 hit rate, synchronous misses per token, PCIe bytes per token (misses + prefetch)
* prefetch precision and wasted prefetches
* TTFT and TPOT (wall clock; only meaningful on a GPU)
* T1 memory: KV pool + key sketch, vs the full KV cache

Configurations are strings ``mode:selector:residency:t1[:page]`` where ``t1``
is the T1 pool size per layer, either in blocks (``64``) or as a share of the
prompt's blocks (``0.1``), and ``page`` is ``head`` (default) or ``block``. ``sparse`` configurations take their attention budget from
``--budget``.

Example (GPU lab machine)::

    python -m tierkv.bench --model mistralai/Mistral-7B-Instruct-v0.2 --device cuda --dtype bfloat16 \\
        --ctx 16384 --samples 20 --budget 0.05 \\
        --configs exact:-:lru:0.25 exact:-:apf:0.25 sparse:apf_v2:apf:0.1 sparse:apf_v2:lru:0.1 \\
                  sparse:apf_v2:pac:0.1 sparse:apf_v2:aol:0.1 sparse:ema:lru:0.1 sparse:oracle:lru:0.1 \\
        --out results/tierkv_mistral_16k.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from apf_bench.workloads import WORKLOADS
from tierkv.runtime import TierConfig, generate_tiered, register


def parse_config(s: str, n_prompt_blocks: int, budget: float, sketch: int, block_size: int,
                 equal_memory_head_dim: int = 0) -> TierConfig:
    """``equal_memory_head_dim`` > 0: configurations without a key sketch get the sketch's bytes
    (r / 2D of the KV) back as extra T1 blocks, so every configuration uses the same T1 memory."""
    parts = s.split(":")
    mode, selector, residency, t1 = parts[:4]
    page = parts[4] if len(parts) > 4 else "head"
    t1v = float(t1)
    t1_blocks = int(t1v) if t1v >= 1 else max(2, math.ceil(t1v * n_prompt_blocks))
    uses_sketch = (mode == "sparse" and selector == "apf_v2") or residency == "apf"
    if equal_memory_head_dim and not uses_sketch:
        t1_blocks += math.ceil(n_prompt_blocks * sketch / (2 * equal_memory_head_dim))
    return TierConfig(t1_blocks=t1_blocks, mode=mode, budget=budget,
                      selector=selector if selector != "-" else "apf_v2",
                      residency=residency, page=page, sketch_channels=sketch, block_size=block_size)


@torch.no_grad()
def dense_generate(model, ids, max_new, eos, stop):
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    _sync(ids.device)
    ttft = time.perf_counter() - t0
    nxt = out.logits[:, -1:].argmax(-1)
    gen = [nxt.item()]
    t0 = time.perf_counter()
    for _ in range(max_new):
        if gen[-1] in eos or stop(gen):
            break
        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
        gen.append(nxt.item())
    _sync(ids.device)
    tpot = (time.perf_counter() - t0) / max(len(gen) - 1, 1)
    if gen and gen[-1] in eos:
        gen = gen[:-1]
    return gen, ttft, tpot


def _peak(dev) -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if str(dev).startswith("cuda") else float("nan")


def _reset_peak(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _sync(dev):
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--workload", action="append", default=None)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--sketch", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--configs", nargs="+", default=["exact:-:lru:0.25", "exact:-:apf:0.25",
                                                     "sparse:apf_v2:apf:0.1", "sparse:apf_v2:lru:0.1",
                                                     "sparse:ema:lru:0.1", "sparse:oracle:lru:0.1"])
    ap.add_argument("--no-stop-on-answer", action="store_true")
    ap.add_argument("--equal-memory", action="store_true",
                    help="give configurations without a key sketch its memory as extra T1 KV blocks")
    ap.add_argument("--no-dense", action="store_true", help="skip the all-in-T1 reference")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    register()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                 attn_implementation="tierkv").to(a.device).eval()
    eos = model.config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    workloads = a.workload or ["niah_single", "niah_multikey"]
    rows = []
    for w in workloads:
        for i in range(a.samples):
            p = WORKLOADS[w](tok, a.ctx, random.Random(f"{a.seed}-{w}-{i}"))
            ids = tok.apply_chat_template([{"role": "user", "content": p.text}], add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True)["input_ids"].to(a.device)
            stop = (lambda g, ans=p.answers: (not a.no_stop_on_answer) and bool(ans)
                    and all(x in tok.decode(g) for x in ans))
            nb = math.ceil(ids.shape[1] / a.block_size)
            base = {"workload": w, "sample": i, "prompt_tokens": ids.shape[1], "answers": p.answers}
            ref = None
            if not a.no_dense:
                try:
                    ref, ttft, tpot = dense_generate(model, ids, a.max_new, eos, stop)
                    ref_txt = tok.decode(ref)
                    rows.append({**base, "config": "dense", "correct": all(x in ref_txt for x in p.answers),
                                 "agreement": 1.0, "ttft_ms": ttft * 1e3, "tpot_ms": tpot * 1e3,
                                 "peak_GB": _peak(a.device), "text": ref_txt})
                    print(f"[{w} #{i}] {ids.shape[1]} tok  dense: {rows[-1]['correct']}  {ref_txt[:60]!r}", flush=True)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append({**base, "config": "dense", "oom": True, "correct": False, "agreement": 0.0})
                    print(f"[{w} #{i}] {ids.shape[1]} tok  dense: OOM", flush=True)
            for c in a.configs:
                hd = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
                cfg = parse_config(c, nb, a.budget, a.sketch, a.block_size, hd if a.equal_memory else 0)
                cfg.t1_device = a.device
                _reset_peak(a.device)
                try:
                    gen, st, mem = generate_tiered(model, ids, cfg, a.max_new, stop=stop)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append({**base, "config": c, "oom": True, "correct": False, "agreement": 0.0})
                    print(f"   {c:28s} OOM", flush=True)
                    continue
                txt = tok.decode(gen)
                if ref:
                    m = min(len(gen), len(ref))
                    agree = sum(x == y for x, y in zip(gen[:m], ref[:m])) / max(len(ref), 1)
                else:
                    agree = float("nan")
                rows.append({**base, "config": c, "label": cfg.label(), "t1_blocks": cfg.t1_blocks,
                             "correct": all(x in txt for x in p.answers), "agreement": agree, **st, **mem,
                             "peak_GB": _peak(a.device), "text": txt})
                print(f"   {c:28s} ok={rows[-1]['correct']!s:5s} agree={agree:.2f} hit={st['hit_rate']:.3f} "
                      f"miss/tok={st['misses_per_token']:.1f} MB/tok={st['h2d_MB_per_token']:.2f} "
                      f"pf_prec={st['prefetch_precision']:.2f} T1={mem['t1_kv_MB'] + mem['sketch_MB']:.1f}/"
                      f"{mem['full_kv_MB']:.1f}MB", flush=True)
            if a.out:
                os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                with open(a.out, "w") as f:
                    json.dump({"args": vars(a), "rows": rows}, f, indent=1)
    report(rows)


def report(rows):
    cfgs = list(dict.fromkeys(r["config"] for r in rows))
    keys = ["hit_rate", "misses_per_token", "h2d_MB_per_token", "prefetch_precision", "ttft_ms", "tpot_ms"]
    print("\n| config | acc | agree | hit | miss/tok | PCIe MB/tok | pf prec | TTFT ms | TPOT ms | T1 MB (KV+sketch) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in cfgs:
        allr = [r for r in rows if r["config"] == c]
        rs = [r for r in allr if not r.get("oom")]
        acc = f"{sum(r['correct'] for r in allr)}/{len(allr)}" + (f" ({len(allr) - len(rs)} OOM)" if len(rs) < len(allr) else "")
        if not rs:
            print(f"| {c} | {acc} | OOM |")
            continue
        mean = lambda k: sum(r.get(k, 0.0) for r in rs) / len(rs)
        t1 = f"{mean('t1_kv_MB') + mean('sketch_MB'):.1f} / {mean('full_kv_MB'):.1f}" if c != "dense" else "all"
        vals = " | ".join(f"{mean(k):.3f}" if k not in ("ttft_ms", "tpot_ms") else f"{mean(k):.1f}" for k in keys) \
            if c != "dense" else f"1 | 0 | 0 | - | {mean('ttft_ms'):.1f} | {mean('tpot_ms'):.1f}"
        print(f"| {c} | {acc} | {mean('agreement'):.2f} | {vals} | {t1} |")


if __name__ == "__main__":
    main()
