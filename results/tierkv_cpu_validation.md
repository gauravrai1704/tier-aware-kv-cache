# tierkv: CPU validation run (correctness check, not paper numbers)

Machine: a CPU-only container. Both "tiers" are host memory, so **all times
below are meaningless for the paper**. What is valid: answer accuracy, and the
hit, miss, page and byte counters. Those come from real tensor copies and
do not depend on the hardware. GPU numbers come from `scripts/run_lab_gpu.sh`.

Setup: Qwen2.5-0.5B-Instruct (24 layers, 2 KV heads, D = 64, fp32); about 4.2K-token
needle prompts (5 `niah_single` + 5 `niah_multikey` per seed). The attention budget is
5% of blocks per (layer, KV head). T1 holds 6% of the prompt's KV blocks per layer;
`exact` runs use 25%. Block size 16, sketch r = 32. Greedy decoding stops once the
answer has been produced.

## 1. Lossless check

In `exact` mode, the tiered cache produced exactly the tokens of an ordinary HF cache:
* 4 residency policies × 3 T1 sizes on Qwen2.5-0.5B (1.1K prompt);
* 2 paging modes × 4 policies × 3 T1 sizes on a random tiny model (`tests/test_tierkv.py`).

## 2. Main run (seed 0, 10 prompts)

| config | solved | T1 hit | stalls/token | PCIe MB/token | prefetch precision | T1 MB (KV + sketch) / full KV |
|---|---|---|---|---|---|---|
| dense (all KV in T1) | 10/10 | 1 | 0 | 0 | - | 98.9 / 98.9 |
| exact, LRU, T1 = 25% (dense offloading) | 10/10 | 0.251 | 9460 | **73.9** | - | 24.8 / 98.9 |
| sparse, APF v2 select, **APF residency**, head pages | 10/10 | **1.000** | **0.0** | **0.258** | 1.00 | 30.7 / 98.9 |
| sparse, APF v2 select, LRU residency | 10/10 | 0.998 | 1.3 | 0.382 | 0.97 | 30.7 / 98.9 |
| sparse, APF v2 select, PAC residency (PACT-style) | 10/10 | 0.998 | 1.3 | 0.382 | 0.97 | 30.7 / 98.9 |
| sparse, APF v2, APF residency, **block pages** | 10/10 | 0.846 | 69.9 | 1.359 | 0.98 | 30.7 / 98.9 |
| sparse, EMA select (history only), LRU | 8/10 | 1.000 | 0.2 | 0.140 | 0.99 | 6.0 / 98.9 |
| sparse, oracle select (diagnostic), LRU | 10/10 | 0.796 | 137.0 | 1.070 | - | 6.0 / 98.9 |

## 3. Equal T1 memory (seed 1, 10 new prompts)

EMA gets the sketch's bytes back as extra T1 KV (`--equal-memory`).

| config | solved | stalls/token | PCIe MB/token | T1 MB |
|---|---|---|---|---|
| APF v2 + APF residency | 9/10 | 0.0 | 0.267 | 30.7 |
| APF v2 + LRU | 9/10 | 1.2 | 0.384 | 30.7 |
| EMA + LRU (equal memory) | 8/10 | 0.0 | 0.098 | 30.8 |

## What this shows (on this setup)

1. **The system is correct.** Exact mode is lossless, and sparse mode at a 100% budget equals dense.
2. **Dense offloading is bandwidth-bound regardless of policy**: every block is read on every step,
   so about 74 MB/token crosses the link at T1 = 25%, and LRU/AOL/PAC/APF all get the same hit rate.
   Sparse selection cuts this by roughly 290×.
3. **Head-granular paging matters**: with the same selection and the same memory, paging all KV heads
   together gives 70 stalls/token. Head pages give 0, and 5× fewer bytes.
4. **Prediction-driven residency beats stall-driven residency**: APF residency has no stalls and
   about 30% fewer bytes than LRU. PAC (stall attribution, as in PACT) behaves exactly like LRU,
   because prefetching leaves almost no stalls for it to learn from.
5. **Selection quality**: APF v2 solved 19/20 and EMA 16/20. The oracle has the best accuracy but
   cannot be prefetched, so every one of its misses is a stall (137 per token).

## Caveats

* n = 20 prompts, one small model, CPU. The accuracy difference (19 vs 16) is not statistically
  significant. The GPU runs use n ≥ 30 per cell and 3B/7B models.
* At equal memory, EMA moves fewer bytes than APF v2 (0.10 vs 0.27 MB/token), because its selection
  is more stable. Whether that wins on time depends on whether prefetch hides the transfers, which
  only the GPU can show.
* The sketch is 25% of the KV here (fp32 storage, D = 64). At D = 128 it is 12.5%.
