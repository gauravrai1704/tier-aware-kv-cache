"""Replay real-attention traces through KV-block predictors.

Metric (per decode step, layer and KV head; mean and 5th percentile reported)
-----------------------------------------------------------------------------
* **mass recall**: share of the true attention mass that falls on blocks the
  predictor kept in GPU memory, with a budget of ``k = ceil(budget * n_blocks)``
  blocks. 1.0 means the step needed nothing from CPU memory (a hit in the
  paper's sense). With sparse attention, it is how much of the attention
  output is preserved.
* **top-k recall**: share of the true top-k blocks that the predictor kept.

Granularity
-----------
``head``   a separate selection for every (layer, KV head)  (Quest, ShadowKV)
``layer``  one selection per layer, shared by its heads
``block``  one selection shared by all layers and heads. This is how vLLM-style
           block tables and the ICDCIT PACT-KV design move KV.

Example
-------
    python -m apf_bench.evaluate traces/*.npz --budgets 0.05 0.1 0.2 --lookahead 1 4
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from typing import Dict, List

import numpy as np

from apf_bench.predictors import LegacyAPF, Predictor, default_predictors
from apf_bench.trace import load_trace


def _rank01(s: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(s, -1, kind="stable"), -1).astype(np.float32) / max(s.shape[-1], 1)


def select(scores: np.ndarray, nb: int, k: int, granularity: str, kind: str,
           keep_recent: int = 1) -> np.ndarray:
    """Boolean keep-mask [L, H, nb] with exactly k blocks per selection group."""
    L, H = scores.shape[:2]
    s = np.nan_to_num(scores[..., :nb].astype(np.float32), nan=-1e30, neginf=-1e30, posinf=1e30)
    if granularity != "head":
        axes = (1,) if granularity == "layer" else (0, 1)
        s = (s if kind == "mass" else _rank01(s)).sum(axis=axes, keepdims=True)
    if keep_recent:
        s[..., max(0, nb - keep_recent):] = np.inf
    idx = np.argpartition(-s, k - 1, axis=-1)[..., :k]
    mask = np.zeros(s.shape, bool)
    np.put_along_axis(mask, idx, True, axis=-1)
    return np.broadcast_to(mask, (L, H, nb))


def evaluate_trace(tr: dict, predictors: List[Predictor], budgets, lookaheads, granularities,
                   keep_recent: int = 1, warmup: int = 0) -> Dict:
    out = defaultdict(lambda: {"mass": [], "topk": []})
    m_all = tr["mass"]
    for p in predictors:
        p.reset(tr)
    for t in range(warmup, len(m_all)):
        nb = int(tr["nblocks"][t])
        m = m_all[t, :, :, :nb]
        tot = np.maximum(m.sum(-1), 1e-9)
        for budget in budgets:
            k = max(1, min(nb, math.ceil(budget * nb)))
            true_top = select(m_all[t], nb, k, "head", "mass", keep_recent=0)
            for d in lookaheads:
                for p in predictors:
                    sc = p.scores(t, d)
                    for g in granularities:
                        keep = select(sc, nb, k, g, p.kind, keep_recent)
                        key = (g, d, budget, p.name)
                        out[key]["mass"].append(((m * keep).sum(-1) / tot).ravel())
                        out[key]["topk"].append(((keep & true_top).sum(-1) / k).ravel())
    return out


def legacy_self_reported_accuracy(tr: dict, budget: float = 0.1) -> float:
    """Run the paper's own accuracy bookkeeping on real attention.

    ``record_actual_access`` is called with the true top-k blocks each step, as the
    paper's evaluation intends; ``prefetch_accuracy`` is what the paper reports.
    """
    p = LegacyAPF()
    p.reset(tr)
    apf = p.apf
    apf.prefetch_hits = apf.prefetch_total = 0
    m = tr["mass"].mean(axis=(1, 2))
    for s in range(len(m)):
        apf.observe(m[s])
        nb = int(tr["nblocks"][s])
        k = max(1, math.ceil(budget * nb))
        apf.record_actual_access(list(np.argsort(-m[s, :nb])[:k]))
    return apf.prefetch_accuracy


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--lookahead", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--granularity", nargs="+", default=["head", "block"], choices=["head", "layer", "block"])
    ap.add_argument("--keep-recent", type=int, default=1, help="blocks at the tail always resident")
    ap.add_argument("--only-correct", action="store_true", help="skip traces where the model failed the task")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)

    paths = sorted(p for pat in a.traces for p in glob.glob(pat))
    warmup = max(a.lookahead)
    agg = defaultdict(lambda: {"mass": [], "topk": []})
    used, legacy_acc = [], []
    for path in paths:
        tr = load_trace(path)
        if a.only_correct and tr["meta"].get("correct") is False:
            continue
        if len(tr["mass"]) <= warmup:
            continue
        used.append(tr["meta"])
        res = evaluate_trace(tr, default_predictors(), a.budgets, a.lookahead, a.granularity,
                             a.keep_recent, warmup)
        for k, v in res.items():
            agg[k]["mass"] += v["mass"]
            agg[k]["topk"] += v["topk"]
        legacy_acc.append(legacy_self_reported_accuracy(tr))

    wl = sorted({m["workload"] for m in used})
    print(f"# APF-Bench: {len(used)} traces | model(s): {sorted({m['model'] for m in used})} | workloads: {wl}")
    print(f"# prompt tokens: {[m['prompt_tokens'] for m in used]} | decode steps: {[m['steps'] for m in used]}")
    print(f"# task correct: {[m['correct'] for m in used]}\n")

    names = [p.name for p in default_predictors()]
    horizon = {p.name: p.horizon for p in default_predictors()}
    summary = {}
    for g in a.granularity:
        for d in a.lookahead:
            print(f"## granularity={g}, lookahead={d} step(s): mass recall, mean (p5) | top-k recall, mean")
            print("| predictor | horizon | " + " | ".join(f"budget {b:.0%}" for b in a.budgets) + " |")
            print("|---|---|" + "---|" * len(a.budgets))
            for n in names:
                cells = []
                for b in a.budgets:
                    v = agg[(g, d, b, n)]
                    ms, tk = np.concatenate(v["mass"]), np.concatenate(v["topk"])
                    summary[f"{g}|{d}|{b}|{n}"] = {"mass_mean": float(ms.mean()), "mass_p5": float(np.percentile(ms, 5)),
                                                   "topk_mean": float(tk.mean())}
                    cells.append(f"{ms.mean():.3f} ({np.percentile(ms, 5):.3f}) / {tk.mean():.3f}")
                hz = horizon[n] if horizon[n] != "d steps" else f"{d} step(s)"
                print(f"| {n} | {hz} | " + " | ".join(cells) + " |")
            print()
    print(f"Legacy APF self-reported 'prefetch accuracy' on these traces "
          f"(paper's own bookkeeping): mean {np.mean(legacy_acc):.3f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"traces": used, "summary": summary,
                       "legacy_self_reported_accuracy": legacy_acc}, f, indent=1)


if __name__ == "__main__":
    main()
