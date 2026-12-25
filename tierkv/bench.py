"""End-to-end benchmark of the tiered KV runtime: task score + system counters.

Data
----
* ``--dataset ruler:<dir>:<task>`` reads samples made by NVIDIA RULER's own
  generator (``scripts/prepare_datasets.sh``), scored with RULER's metrics.
* ``--dataset longbench:<repo>:<data_dir>:<task>`` reads the official LongBench
  release, with its prompts, truncation and metrics.
* ``--workload niah_single`` etc. are the quick synthetic prompts from
  ``apf_bench/workloads.py`` (smoke tests only).

Systems
-------
``dense``        reference: ordinary HF cache, all KV on the GPU.
``hf_offload``   industry baseline: transformers' offloaded cache (layer-wise
                 full KV offload with one-layer-ahead prefetch), dense attention.
``mode:selector:residency:t1[:page]``  a tierkv configuration. ``t1`` is the T1 KV
                 pool per layer, in blocks (``64``) or as a share of the prompt's
                 blocks (``0.06``). Selectors: apf_v2, ema, infinigen, quest,
                 arkvale, shadowkv, oracle.

``--equal-memory``: each configuration's T1 KV pool is enlarged by the gap
between the largest selector metadata in the run (sketch, digests, low-rank
factors, ...) and its own. Every configuration then holds the same T1 bytes.

Example (GPU)::

    python -m tierkv.bench --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype bfloat16 \\
        --dataset ruler:data/ruler/Qwen2.5-3B-Instruct/8192:niah_multikey_2 --samples 25 --budget 0.05 \\
        --equal-memory --configs hf_offload sparse:apf_v2:apf:0.06 sparse:infinigen:lru:0.06 \\
        sparse:quest:lru:0.06 sparse:arkvale:lru:0.06 sparse:shadowkv:lru:0.06 --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import List

import torch

from apf_bench.workloads import WORKLOADS
from tierkv import datasets as D
from tierkv.baselines import metadata_fraction
from tierkv.runtime import TierConfig, generate_tiered, register


def parse_config(s: str, n_prompt_blocks: int, budget: float, sketch: int, block_size: int,
                 extra_fraction: float = 0.0) -> TierConfig:
    """``extra_fraction``: share of the prompt's blocks added to T1 (equal-memory padding)."""
    parts = s.split(":")
    mode, selector, residency, t1 = parts[:4]
    page = parts[4] if len(parts) > 4 else "head"
    t1v = float(t1)
    t1_blocks = int(t1v) if t1v >= 1 else max(2, math.ceil(t1v * n_prompt_blocks))
    t1_blocks += math.ceil(extra_fraction * n_prompt_blocks)
    return TierConfig(t1_blocks=t1_blocks, mode=mode, budget=budget,
                      selector=selector if selector != "-" else "apf_v2",
                      residency=residency, page=page, sketch_channels=sketch, block_size=block_size)


def config_meta_fraction(s: str, d: int, n_kv: int, block_size: int, sketch: int) -> float:
    if s in ("dense", "hf_offload"):
        return 0.0
    mode, selector, residency = s.split(":")[:3]
    return metadata_fraction(selector if mode == "sparse" else "-", residency, d, n_kv, block_size, sketch)


@torch.no_grad()
def dense_generate(model, ids, max_new, eos, stop, offload: bool = False):
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config, offloading=True) if offload else None
    _sync(ids.device)
    t0 = time.perf_counter()
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    _sync(ids.device)
    ttft = time.perf_counter() - t0
    nxt = out.logits[:, -1:].argmax(-1)
    gen = [nxt.item()]
    t0 = time.perf_counter()
    for _ in range(max_new - 1):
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


def build_samples(a, tok) -> List[D.Sample]:
    out: List[D.Sample] = []
    for spec in a.dataset or []:
        out += D.load(spec, tok, a.samples, start=a.start, max_length=a.max_length)
    for w in a.workload or []:
        for i in range(a.samples):
            p = WORKLOADS[w](tok, a.ctx, random.Random(f"{a.seed}-{w}-{i}"))
            ids = tok.apply_chat_template([{"role": "user", "content": p.text}], add_generation_prompt=True,
                                          tokenize=True, return_dict=True)["input_ids"]
            out.append(D.Sample("synthetic", w, i, list(ids), p.answers, a.max_new,
                                score=lambda t, ans=p.answers: float(all(x in t for x in ans)),
                                stop_text=lambda t, ans=p.answers: all(x in t for x in ans)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--dataset", action="append", default=None, help="ruler:<dir>:<task> | longbench:<repo>:<data>:<task>")
    ap.add_argument("--workload", action="append", default=None, help="synthetic smoke-test prompts")
    ap.add_argument("--ctx", type=int, default=4096, help="synthetic workloads only")
    ap.add_argument("--max-length", type=int, default=32000, help="LongBench truncation length (tokens)")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--sketch", type=int, default=32)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=48, help="synthetic workloads; datasets use their official lengths")
    ap.add_argument("--configs", nargs="+", default=["hf_offload", "sparse:apf_v2:apf:0.06", "sparse:infinigen:lru:0.06",
                                                     "sparse:quest:lru:0.06", "sparse:shadowkv:lru:0.06"])
    ap.add_argument("--no-stop-on-answer", action="store_true")
    ap.add_argument("--equal-memory", action="store_true")
    ap.add_argument("--no-dense", action="store_true", help="skip the all-on-GPU reference")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not a.dataset and not a.workload:
        a.workload = ["niah_single", "niah_multikey"]

    from transformers import AutoModelForCausalLM, AutoTokenizer
    register()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                 attn_implementation="tierkv").to(a.device).eval()
    mc = model.config
    hd = getattr(mc, "head_dim", None) or mc.hidden_size // mc.num_attention_heads
    fr = {c: config_meta_fraction(c, hd, mc.num_key_value_heads, a.block_size, a.sketch) for c in a.configs}
    fmax = max(fr.values()) if fr else 0.0
    eos = mc.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    samples = build_samples(a, tok)
    rows = []
    for smp in samples:
        ids = torch.tensor([smp.input_ids], device=a.device)
        stop = (lambda g, f=smp.stop_text: (not a.no_stop_on_answer) and f is not None and f(tok.decode(g)))
        nb = math.ceil(ids.shape[1] / a.block_size)
        base = {"benchmark": smp.benchmark, "task": smp.task, "sample": smp.index, "prompt_tokens": ids.shape[1],
                "answers": smp.answers}
        ref = None
        systems = (["dense"] if not a.no_dense else []) + list(a.configs)
        print(f"[{smp.benchmark}/{smp.task} #{smp.index}] {ids.shape[1]} tok", flush=True)
        for c in systems:
            if c == "hf_offload" and not str(a.device).startswith("cuda"):
                print(f"   {c:30s} skipped (needs a GPU)", flush=True)
                continue
            _reset_peak(a.device)
            try:
                if c in ("dense", "hf_offload"):
                    gen, ttft, tpot = dense_generate(model, ids, smp.max_new, eos, stop, offload=c == "hf_offload")
                    st = {"ttft_ms": ttft * 1e3, "tpot_ms": tpot * 1e3}
                    mem, label, t1b = {}, c, None
                else:
                    cfg = parse_config(c, nb, a.budget, a.sketch, a.block_size,
                                       (fmax - fr[c]) if a.equal_memory else 0.0)
                    cfg.t1_device = a.device
                    gen, st, mem = generate_tiered(model, ids, cfg, smp.max_new - 1, stop=stop)
                    label, t1b = cfg.label(), cfg.t1_blocks
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({**base, "config": c, "oom": True, "score": 0.0})
                print(f"   {c:30s} OOM", flush=True)
                continue
            txt = tok.decode(gen, skip_special_tokens=True)
            if c == "dense":
                ref = gen
            agree = (sum(x == y for x, y in zip(gen, ref)) / max(len(ref), 1)) if ref else float("nan")
            score = float(smp.score(txt))
            rows.append({**base, "config": c, "label": label, "t1_blocks": t1b, "score": score, "agreement": agree,
                         **st, **mem, "peak_GB": _peak(a.device), "text": txt})
            extra = (f"hit={st['hit_rate']:.3f} stall/tok={st['misses_per_token']:.1f} "
                     f"MB/tok={st['h2d_MB_per_token']:.2f} T1={mem['t1_kv_MB'] + mem['meta_MB']:.1f}MB"
                     if mem else f"ttft={st['ttft_ms']:.0f}ms tpot={st['tpot_ms']:.1f}ms")
            print(f"   {c:30s} score={score:.2f} agree={agree:.2f} {extra}", flush=True)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "w") as f:
                json.dump({"args": vars(a), "rows": rows}, f, indent=1)
    report(rows)


def report(rows):
    cfgs = list(dict.fromkeys(r["config"] for r in rows))
    print("\n| system | score | agree | T1 hit | stalls/tok | PCIe MB/tok | pf prec | TTFT ms | TPOT ms | T1 MB (KV+meta) / full |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in cfgs:
        allr = [r for r in rows if r["config"] == c]
        rs = [r for r in allr if not r.get("oom")]
        oom = f" ({len(allr) - len(rs)} OOM)" if len(rs) < len(allr) else ""
        score = f"{100 * sum(r['score'] for r in allr) / len(allr):.1f}{oom}"
        if not rs:
            print(f"| {c} | {score} | OOM |")
            continue
        mean = lambda k: sum(r.get(k, 0.0) for r in rs) / len(rs)
        if "hit_rate" in rs[0]:
            sysv = (f"{mean('hit_rate'):.3f} | {mean('misses_per_token'):.1f} | {mean('h2d_MB_per_token'):.3f} | "
                    f"{mean('prefetch_precision'):.2f}")
            t1 = f"{mean('t1_kv_MB') + mean('meta_MB'):.1f} / {mean('full_kv_MB'):.1f}"
        else:
            sysv, t1 = "- | - | - | -", "-"
        print(f"| {c} | {score} | {mean('agreement'):.2f} | {sysv} | {mean('ttft_ms'):.1f} | {mean('tpot_ms'):.1f} | {t1} |")


if __name__ == "__main__":
    main()
