# tierkv: a real two-tier KV cache driven by APF v2

`tierkv` runs a Hugging Face decoder model with its KV cache split across two
memory tiers:

* **T1**: a fixed pool of KV blocks on the GPU. Its size is the VRAM budget.
* **T2**: all KV blocks in pinned host memory, kept current by write-through.

Every number this package reports is measured from real tensor copies on the
machine it runs on. There is no simulated latency anywhere.

```
          layer l-1 input ──► APF v2: predict layer l's query (W_q + RoPE)
                                   │   score the resident key sketch (r channels/head)
                                   │   + temporal EMA of observed attention
                                   ▼
          T2 (pinned host)  ──async copy on side stream──►  T1 slots (GPU)
                                                               │
          layer l: sparse attention over the selected blocks ◄─┘
                   (any selected block not yet in T1 = synchronous miss = stall)
```

## Files

| File | What it is |
|---|---|
| `runtime.py` | Block pools, the HF cache layer, decode attention over both tiers, the one-layer-ahead prefetcher, counters |
| `engine.py` | Multi-request engine: continuous batching over one T1 pool per layer shared by all requests, prefix-shared T2 store, run-time checks (`check=True`) |
| `pool.py` | The shared T1 slot pool: the verified tiering protocol (`../verification/`), with switches that plant each known bug |
| `serve_bench.py` | Concurrency benchmark: RULER/LongBench requests at concurrency 1-16 through the engine; score under load, throughput, TTFT/TPOT p50/p99, stalls, link queueing |
| `trace.py` | Trace checking: the engine's logged protocol steps replayed by TLC against `../verification/PoolTrace.tla` |
| `link.py` | The T2 -> T1 link: one worker thread issues every copy, demand misses ahead of prefetches, bounded in-flight window, stale prefetches dropped |
| `residency.py` | Which blocks stay in T1: `lru`, `aol` (ICDCIT PACT-KV, published constants), `pac` (PACT, ASPLOS'26, mapped to KV blocks), `apf` (APF v2 prediction) |
| `baselines.py` | InfiniGen, Quest, ArkVale, ShadowKV re-implemented on the same data plane (same budget, T1 pool and byte accounting) |
| `datasets.py` | RULER (samples from NVIDIA's own generator) and LongBench (official prompts, truncation, metrics) |
| `bench.py` | End-to-end benchmark: task score plus hit rate, stalls, PCIe bytes/token, prefetch precision, TTFT/TPOT, peak memory; `hf_offload` = transformers' offloaded cache (industry baseline) |
| `../scripts/prepare_datasets.sh` | Builds RULER (13 tasks, per model and length) and LongBench with their official code |
| `../scripts/vllm_serving.py` | Client for a running vLLM server (with or without KV offloading): throughput/TTFT/TPOT/score at concurrency 1-16 |
| `../policies/apf_v2.py` | The APF v2 predictor (also used by `apf_bench/`) |
| `../scripts/run_lab_gpu.sh` | The full GPU evaluation, one command |

## Modes

* `exact`: attention over every block. Output is **bit-identical** to an
  ordinary cache (tested for every policy and T1 size). This is the baseline
  for dense offloading. Every non-resident block crosses PCIe on every step, so
  bytes per token are set by the T1 size, not by the policy.
* `sparse`: each (layer, KV head) attends only to `ceil(budget × blocks)`
  blocks chosen by `apf_v2`, `ema` (history only) or `oracle` (a diagnostic
  that reads every key, so it is not realisable).

Config strings for `bench.py` are `mode:selector:residency:t1`. `t1` is in
blocks per layer (`64`) or a share of the prompt (`0.06`).

## Selectors

| Selector | Query used | Prefetchable | T1 metadata (share of KV) | What crosses the link |
|---|---|---|---|---|
| `apf_v2` (ours) | layer l's query predicted at layer l-1, + temporal EMA | yes | key sketch r/2D (12.5% at D=128) | K+V of selected pages |
| `apf_v2v` (ours) | predicted (for prefetch), then re-selected with the real query on the sketch | yes; only mispredictions stall | same as apf_v2 | K+V |
| `infinigen` | predicted from layer l-1 with a skewed partial query/key | yes | partial keys 0.3D/2D = 15% | K+V |
| `quest` | real query, page min/max bound | no (demand) | 2 vectors per page (1/bs) | K+V |
| `arkvale` | real query, page cuboid digest | no (demand) | 1/bs | K+V |
| `shadowkv` | real query, chunk landmarks | no (demand) | low-rank pre-RoPE K + landmarks (about 14%) | **V only** (K rebuilt) |
| `ema` | history only | yes | none | K+V |
| `oracle` | all keys (diagnostic, not realisable) | no | - | K+V |

`--equal-memory` gives every configuration the same T1 bytes (KV pool + metadata).

## Running

```bash
python -m unittest tests.test_tierkv            # correctness (CPU, ~30 s)
python -m tierkv.bench --ctx 4096 --samples 2   # CPU smoke run with Qwen2.5-0.5B
bash scripts/run_lab_gpu.sh                     # full GPU evaluation
STAGE=check bash scripts/run_lab_gpu.sh         # GPU correctness check only
```

On a CPU-only machine both tiers are host memory. Accuracy and all counters
(hits, misses, bytes) are real, but times are not representative of PCIe.

## Known limitations (honest list)

* Selection bookkeeping runs on the host (numpy). On a GPU this costs a few
  device syncs per layer. A fused GPU top-k selector is future work. TPOT
  numbers include this overhead.
* Batch size 1, greedy decoding, and prefill done in one pass. Prefill is
  dense, as in Quest, InfiniGen and ShadowKV.
* The key sketch lives in T1. With r = 32 channels it costs r / (2D) of the
  full KV: 25% at D = 64 and 12.5% at D = 128. `bench.py` reports it.
