"""Industry-standard serving baseline: vLLM (optionally with CPU KV offloading) under concurrency.

Start a vLLM server on the GPU in another shell, then run this client. It sends
the same RULER samples tierkv uses, at several concurrency levels, and reports
throughput, TTFT, TPOT (from streaming) and the RULER score.

    # plain vLLM: all KV on the GPU (the paper's "T1-only")
    vllm serve Qwen/Qwen2.5-3B-Instruct --max-model-len 16384 --gpu-memory-utilization 0.90

    # vLLM with KV offloading to CPU memory. The flag names change between releases: check
    #   vllm serve --help | grep -i -A2 offload
    # (recent releases: --kv-offloading-size <GiB> [--kv-offloading-backend native|lmcache];
    #  older: --kv-transfer-config with LMCacheConnectorV1 or OffloadingConnector).

    python scripts/vllm_serving.py --model Qwen/Qwen2.5-3B-Instruct \\
        --ruler data/ruler/Qwen2.5-3B-Instruct/8192 --tasks niah_single_2 niah_multikey_2 vt \\
        --samples 25 --concurrency 1 2 4 8 16 --label vllm_t1only --out results/vllm_t1only.json

Record the exact server command line next to the results (``--server-cmd``).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tierkv.datasets import load_ruler  # noqa: E402


def _lines(resp):
    """SSE lines as soon as their bytes arrive (requests' iter_lines buffers whole reads)."""
    buf = b""
    for b in resp.iter_content(chunk_size=1):
        buf += b
        if b == b"\n":
            yield buf.rstrip(b"\r\n")
            buf = b""
    if buf:
        yield buf


def one_request(url, model, prompt_ids, max_tokens, tok):
    body = {"model": model, "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    t0 = time.perf_counter()
    first, times, text = None, [], []
    with requests.post(f"{url}/v1/completions", json=body, stream=True, timeout=3600) as r:
        r.raise_for_status()
        for line in _lines(r):
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            piece = json.loads(data)["choices"][0].get("text", "")
            now = time.perf_counter()
            if first is None:
                first = now
            times.append(now)
            text.append(piece)
    end = time.perf_counter()
    n_out = len(times)
    tpot = (times[-1] - first) / (n_out - 1) if n_out > 1 else float("nan")
    return {"ttft_s": (first or end) - t0, "tpot_s": tpot, "latency_s": end - t0, "out_chunks": n_out,
            "text": "".join(text)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ruler", required=True, help="data/ruler/<model>/<length>")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=25)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--label", required=True)
    ap.add_argument("--server-cmd", default="", help="the vllm serve command line, stored with the results")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    samples = [s for t in a.tasks for s in load_ruler(a.ruler, t, tok, a.samples)]
    results = {"label": a.label, "server_cmd": a.server_cmd, "model": a.model, "levels": []}
    for c in a.concurrency:
        lock, rows = threading.Lock(), []

        def work(s):
            r = one_request(a.url, a.model, s.input_ids, s.max_new, tok)
            r.update(task=s.task, index=s.index, prompt_tokens=len(s.input_ids), score=s.score(r["text"]))
            with lock:
                rows.append(r)

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as ex:
            list(ex.map(work, samples))
        wall = time.perf_counter() - t0
        out_tok = sum(len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in rows)
        lvl = {"concurrency": c, "wall_s": wall, "requests": len(rows),
               "output_tok_per_s": out_tok / wall,
               "ttft_ms_p50": 1e3 * statistics.median(r["ttft_s"] for r in rows),
               "tpot_ms_p50": 1e3 * statistics.median(r["tpot_s"] for r in rows if r["tpot_s"] == r["tpot_s"]),
               "score": 100 * sum(r["score"] for r in rows) / len(rows), "rows": rows}
        results["levels"].append(lvl)
        print(f"[{a.label}] concurrency={c:3d}  {lvl['output_tok_per_s']:.1f} tok/s  TTFT p50 {lvl['ttft_ms_p50']:.0f} ms  "
              f"TPOT p50 {lvl['tpot_ms_p50']:.1f} ms  score {lvl['score']:.1f}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
