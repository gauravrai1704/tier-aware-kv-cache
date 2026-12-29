"""Concurrency benchmark: many requests at once through the multi-request engine.

For each configuration and each concurrency level, every request is submitted at
time 0. The engine runs up to ``concurrency`` at a time (continuous batching), and all
of them share each layer's T1 pool and the T2 -> T1 link. Reported per run:

* task score (official RULER / LongBench scoring), so accuracy is measured under load;
* throughput, TTFT (from submission, so queueing is included) and TPOT, p50 and p99;
* per token: demand copies (misses), bypass reads (no slot free), late fences, the time
  readers waited for copies;
* the link: demand vs prefetch queueing delay, escalations, dropped stale prefetches;
* T1 hit rate, prefetch precision, evictions, and prompt blocks shared across requests.

Configurations are ``mode:selector:link[:noshare]``, for example ``sparse:apf_v2v:priority``,
``sparse:apf_v2:fifo``, ``exact:-:priority``. ``--t1-frac`` sizes T1 per running request as a
fraction of its pages, plus its tail page; the pool is that times the concurrency, so per
request it stays constant while requests contend for the link and for eviction.

``--repeat k`` submits each prompt k times, a popular-document workload where prefix
sharing applies. ``--cpu-link-GBps`` paces copies on a CPU-only machine; that's an
emulation for development, so results from it are labelled and never reported as measured.

    python -m tierkv.serve_bench --model Qwen/Qwen2.5-3B-Instruct \\
        --dataset ruler:data/ruler/qwen3b/8192:niah_multikey_2 --samples 8 \\
        --concurrency 1 2 4 8 16 --configs sparse:apf_v2v:priority sparse:apf_v2v:fifo
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tierkv.datasets import load  # noqa: E402
from tierkv import trace  # noqa: E402
from tierkv.engine import Engine, EngineConfig, Request  # noqa: E402
from tierkv.runtime import register  # noqa: E402

KEYS = ["score", "tok_per_s", "ttft_ms_p50", "ttft_ms_p99", "tpot_ms_p50", "tpot_ms_p99", "hit_rate",
        "demand_per_token", "bypass_per_token", "late_per_token", "wait_ms_per_token", "prefetch_precision",
        "link_demand_queue_us", "link_prefetch_queue_us", "link_escalated", "link_dropped", "evictions",
        "shared_blocks"]


def parse(c: str):
    parts = c.split(":")
    mode, sel, link = parts[0], parts[1], parts[2]
    share = not (len(parts) > 3 and parts[3] == "noshare")
    return mode, sel, link, share


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16" if torch.cuda.is_available() else "float32")
    ap.add_argument("--dataset", nargs="+", action="extend", required=True)
    ap.add_argument("--samples", type=int, default=4, help="per dataset")
    ap.add_argument("--repeat", type=int, default=1, help="submit each prompt this many times")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--configs", nargs="+", default=["sparse:apf_v2v:priority", "sparse:apf_v2v:fifo",
                                                     "sparse:apf_v2:priority"])
    ap.add_argument("--budget", type=float, default=0.05)
    ap.add_argument("--t1-frac", type=float, default=0.06)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--window-kb", type=int, default=4096)
    ap.add_argument("--prefill-chunk", type=int, default=512, help="0: whole prompt in one forward")
    ap.add_argument("--no-prefix-reuse", action="store_true")
    ap.add_argument("--max-new-cap", type=int, default=0, help="cap generation length (0: official)")
    ap.add_argument("--cpu-link-GBps", type=float, default=0.0)
    ap.add_argument("--check", action="store_true", help="compare every page read with T2 (slow)")
    ap.add_argument("--trace-check", action="store_true",
                    help="log the first and last layer's protocol steps and replay them with TLC (PoolTrace.tla)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    register()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype),
                                                 attn_implementation="tierkv").to(a.device).eval()
    mc = model.config
    samples = [s for spec in a.dataset for s in load(spec, tok, a.samples)]
    samples = [s for s in samples for _ in range(a.repeat)]
    G = mc.num_key_value_heads
    bs = a.block_size
    longest = max(len(s.input_ids) + (min(s.max_new, a.max_new_cap) if a.max_new_cap else s.max_new) for s in samples)
    per_req = math.ceil(a.t1_frac * math.ceil(longest / bs)) * G + G
    emu = f" (CPU link paced to {a.cpu_link_GBps} GB/s: emulation)" if a.cpu_link_GBps else ""
    print(f"{len(samples)} requests, longest {longest} tokens, T1 {per_req} pages per running request per layer{emu}",
          flush=True)

    rows = []
    for c in a.configs:
        mode, sel, link, share = parse(c)
        for conc in a.concurrency:
            reqs = []
            for i, s in enumerate(samples):
                mn = min(s.max_new, a.max_new_cap) if a.max_new_cap else s.max_new
                stop = (lambda g, f=s.stop_text: f is not None and f(tok.decode(g)))
                reqs.append(Request(i, torch.tensor([s.input_ids]), mn, stop=stop))
            cfg = EngineConfig(t1_pages=per_req * conc + G, mode=mode, budget=a.budget,
                               selector=sel if sel != "-" else "apf_v2", block_size=bs, max_batch=conc,
                               link_policy=link, window_kb=a.window_kb, prefix_sharing=share, check=a.check,
                               cpu_link_GBps=a.cpu_link_GBps, t1_device=a.device,
                               prefill_chunk=a.prefill_chunk, prefix_reuse=not a.no_prefix_reuse,
                               trace_layers=(0, mc.num_hidden_layers - 1) if a.trace_check else ())
            t0 = time.perf_counter()
            eng = Engine(model, cfg)
            try:
                st = eng.run(reqs)
            finally:
                eng.close()
            if a.trace_check:
                for l in cfg.trace_layers:
                    v = trace.check(eng.tracer, l, cfg.t1_pages)
                    st[f"trace_layer{l}"] = f"{v['verdict']} ({v['events']} events)"
                    print(f"   trace layer {l}: {v['verdict']} ({v['events']} events)", flush=True)
            scores = [float(s.score(tok.decode(r.gen))) for s, r in zip(samples, reqs)]
            st["score"] = 100 * sum(scores) / len(scores)
            row = {"config": c, "concurrency": conc, "t1_pages": cfg.t1_pages, "elapsed_s": time.perf_counter() - t0,
                   "emulated_link_GBps": a.cpu_link_GBps, **st,
                   "per_request": [{"task": s.task, "index": s.index, "score": sc, "tokens": len(r.gen)}
                                   for s, r, sc in zip(samples, reqs, scores)]}
            rows.append(row)
            print(f"{c:28s} c={conc:<3d} score={st['score']:5.1f} tok/s={st['tok_per_s']:7.2f} "
                  f"TPOT p50/p99={st['tpot_ms_p50']:.0f}/{st['tpot_ms_p99']:.0f}ms "
                  f"demand/tok={st['demand_per_token']:.2f} bypass/tok={st['bypass_per_token']:.2f} "
                  f"late/tok={st['late_per_token']:.2f} dq={st['link_demand_queue_us']:.0f}us "
                  f"pq={st['link_prefetch_queue_us']:.0f}us esc={st['link_escalated']} drop={st['link_dropped']}",
                  flush=True)
            if a.out:
                with open(a.out, "w") as f:
                    json.dump({"args": vars(a), "rows": rows}, f, indent=1)

    print("\n| config | conc | score | tok/s | TTFT p50/p99 ms | TPOT p50/p99 ms | T1 hit | demand/tok | "
          "bypass/tok | late/tok | wait ms/tok | demand q us | prefetch q us | escalated | dropped | shared blk |")
    print("|" + "---|" * 16)
    for r in rows:
        print(f"| {r['config']} | {r['concurrency']} | {r['score']:.1f} | {r['tok_per_s']:.2f} | "
              f"{r['ttft_ms_p50']:.0f}/{r['ttft_ms_p99']:.0f} | {r['tpot_ms_p50']:.0f}/{r['tpot_ms_p99']:.0f} | "
              f"{r['hit_rate']:.3f} | {r['demand_per_token']:.2f} | {r['bypass_per_token']:.2f} | "
              f"{r['late_per_token']:.2f} | {r['wait_ms_per_token']:.2f} | {r['link_demand_queue_us']:.0f} | "
              f"{r['link_prefetch_queue_us']:.0f} | {r['link_escalated']} | {r['link_dropped']} | {r['shared_blocks']} |")


if __name__ == "__main__":
    main()
