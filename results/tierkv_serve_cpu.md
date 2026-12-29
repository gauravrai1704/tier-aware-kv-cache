# Concurrency on CPU: engine correctness run (not the paper's numbers)

Qwen2.5-0.5B-Instruct, fp32, CPU. 10 RULER requests at 4K (niah_single_1, niah_multikey_2,
niah_multikey_3, vt, fwe; 2 each), all submitted at once. Run through the multi-request
engine at concurrency 1, 4 and 8. Sparse mode, budget 0.05. T1 is 34 pages per running
request per layer (6% of its pages plus its tail), shared by all running requests. Copies
were not paced (no link emulation).

| config | conc | score | T1 hit | demand/tok | late/tok | shared blocks | link MB (demand + prefetch) | demand q µs | prefetch q µs | TPOT p50/p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| APF v2v, priority link | 1 | 62.7 | 0.974 | 16.06 | 8.25 | 0 | 19.2 + 70.6 = 89.8 | 102 | 402 | 151/860 |
| APF v2v, priority link | 4 | 62.7 | 0.975 | 15.18 | 2.24 | 37 | 18.1 + 61.6 = 79.7 | 175 | 362 | 1436/4841 |
| APF v2v, priority link | 8 | 62.7 | 0.978 | 13.29 | 1.78 | 38 | 15.9 + 56.8 = 72.7 | 365 | 3408 | 3453/12157 |
| APF v2v, FIFO link | 1 | 62.7 | 0.974 | 16.06 | 8.26 | 0 | 89.8 | 91 | 272 | 148/174 |
| APF v2v, FIFO link | 4 | 62.7 | 0.975 | 15.18 | 2.29 | 37 | 79.7 | 208 | 456 | 1893/5481 |
| APF v2v, FIFO link | 8 | 62.7 | 0.978 | 13.29 | 1.72 | 38 | 72.7 | 338 | 434 | 3715/14169 |
| APF v2, priority link | 1 | 47.3 | 1.000 | 0.02 | 0.07 | 0 | 0.1 + 62.2 | 2887 | 526 | 133/149 |
| APF v2, priority link | 4 | 47.3 | 1.000 | 0.13 | 0.02 | 38 | 0.1 + 54.3 | 66 | 633 | 2579/5848 |
| APF v2, priority link | 8 | 47.3 | 1.000 | 0.01 | 0.01 | 38 | 0.0 + 53.7 | 2268 | 1823 | 4235/15386 |

What holds on any hardware:
- **Accuracy is unaffected by concurrency.** Each request's pages are selected from its own
  state, and the shared pool and link only change when copies happen. Scores are identical
  at 1, 4 and 8. (Ten requests are too few to compare v2v and v2 precisely.)
- **Concurrent RULER requests share prompt prefixes.** They share the chat template, the
  instructions and the opening of the haystack essay: 37–38 blocks across 10 requests. Pages
  shared in T1 are copied once, so link traffic falls by 19% from concurrency 1 to 8 for the
  same work (89.8 → 72.7 MB).
- **APF v2 never needs a demand copy, but loses accuracy**, as in the single-request runs.

What this CPU run can't show, and needs the GPU:
- **The link policy.** CPU copies take microseconds, so the link is never a bottleneck. Under
  the priority policy prefetches wait longer at concurrency 8 (3.4 ms vs 0.4 ms) because
  demand copies go first, but demand latency barely changes (365 vs 338 µs). The policy only
  matters when copies queue on a real PCIe link.
- **Throughput and absolute latency.** CPU wall-clock is noisy: the first run, priority at
  concurrency 1, includes warm-up. And CPU attention cost isn't representative.

What it found that needs engineering before the GPU run:
- **Prefill stalls decode.** TPOT p99 grows from 0.2–0.9 s at concurrency 1 to 12–15 s at
  concurrency 8. Each newly admitted request's prefill (about 12 s on this CPU) blocks every
  running request's next token. That's the known prefill/decode interference that chunked
  prefill solves in vLLM and Sarathi. On a GPU it will also dominate tail latency unless the
  engine splits prefill into chunks interleaved with decode steps.

## Chunked prefill (CPU)

Qwen2.5-0.5B, 8 RULER requests (niah_single_1, niah_multikey_2, vt, fwe; 2 each, about 4K
tokens), `sparse:apf_v2v:priority`. Whole-prompt prefill (`--prefill-chunk 0`) compared with
512-token chunks, with a decode step for the running requests between chunks.

| Prefill | c | Score | TPOT p50 (ms) | TPOT p99 (ms) | TTFT p50 (s) |
|---|---|---|---|---|---|
| whole prompt | 4 | 78.3 | 5,639 | 7,339 | 68.2 |
| 512-token chunks | 4 | 78.3 | 1,549 | 2,366 | 72.8 |
| whole prompt | 8 | 78.3 | 8,084 | 12,297 | 77.9 |
| 512-token chunks | 8 | 78.3 | 1,925 | 2,472 | 70.0 |

- **Decode latency:** chunking cuts p99 decode latency 3.1× at c=4 and 5.0× at c=8, with
  identical scores.
- **Time to first token:** within ±7% either way. Chunking does not change how much prefill
  work there is.
- **Caveat:** CPU timings. Absolute numbers are not GPU numbers; the ratio is the point.

Raw data: `tierkv_prefill_whole_cpu.json`, `tierkv_prefill_chunk512_cpu.json`.
