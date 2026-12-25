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
| `residency.py` | Which blocks stay in T1: `lru`, `aol` (ICDCIT PACT-KV, published constants), `pac` (PACT, ASPLOS'26, mapped to KV blocks), `apf` (APF v2 prediction) |
| `bench.py` | End-to-end benchmark: answer accuracy plus hit rate, misses, PCIe bytes/token, prefetch precision, TTFT/TPOT, peak memory |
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
