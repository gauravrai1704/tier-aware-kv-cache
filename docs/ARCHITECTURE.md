# PACT-KV 2.0: a verified, concurrent tiered KV cache

PACT-KV 2.0 runs LLM decoding with most of the KV cache in host memory and a small pool on
the GPU. Many requests at once share that pool and the PCIe link. The protocol that moves
pages between the two tiers is specified in TLA+, model-checked, and checked against every
run's own log.

This document describes the system as it is in `tierkv/` and `verification/`. It also lists
what has been measured and what hasn't.

## 1. Data plane

| | |
|---|---|
| **T2** | Host memory (pinned). The backing store for every request's KV, kept current by write-through. Prompt blocks with the same token prefix are stored once and refcounted (`T2Store`). Blocks have *virtual* ids that are never reused, mapped to physical rows, so a copy that arrives late for a freed block can never land under a recycled id (the ABA problem). |
| **T1** | A fixed pool of GPU slots per layer, shared by all running requests (`SlotPool`). This is the only KV the GPU holds during decode. |
| **Page** | `block_size` tokens (16) of one KV head. Each head selects its own blocks, so with head paging what crosses the link is exactly what was selected. |
| **Tail** | The block a request is writing lives in T1 (locked) and is written through to T2. |

**Decode, per layer, for the whole batch** (`Engine.decode_attention`):
1. **Score:** one GPU pass computes every request's predicted-query scores for layer l+1 and,
   for APF v2v, its real-query scores for layer l. One transfer brings them to the host.
2. **Plan:** choose each request's pages for layer l+1 and queue their prefetch. These copies
   overlap layer l's compute.
3. **Select and pin:** choose layer l's pages, then look up and pin all of them, for every
   request, before any request may evict. This closes the same-step window behind vLLM's
   prefix-block theft bug (PR #37164).
4. **Misses:** reserve a slot and queue a demand copy. When every slot is pinned, read T2
   directly instead (a bypass read).
5. **Attend:** wait on the copies' fences, gather every request's pages in one indexed copy,
   and run one padded attention kernel for the batch.
6. **Unpin:** record the event after the last read, which starts the grace period.

Attention masses stay on the GPU until the end of the step, when one transfer updates APF's
history. Per step that is one host transfer per layer plus two, whatever the batch size.

**Prefill** is chunked (`prefill_chunk`, default 512 tokens). The running requests take a
decode step between chunks, so a long prompt delays them by one chunk, not by the whole
prompt. The prompt's KV is kept in a dense working buffer during prefill and goes to T2 in
one transfer. With prefix reuse, shared prefix blocks are loaded from T2 instead of
recomputed.

## 2. Selection (sparse mode)

| Selector | Query used | Stalls |
|---|---|---|
| `apf_v2` | Layer l's query, predicted from layer l-1's input through W_q and RoPE, scored on a resident key sketch (32 RoPE-pair channels), combined with a temporal EMA | Never: it chooses among pages already prefetched |
| `apf_v2v` | As above for the prefetch, then re-selected with the real query on the same sketch (compute only) | Only mispredictions |
| baselines | InfiniGen, Quest, ArkVale, ShadowKV (single-request runtime, `tierkv/baselines.py`) | Per method |

## 3. The link (`tierkv/link.py`)

One worker thread owns the copy stream for every request. Jobs are DEMAND (a reader is
blocked) or PREFETCH (needed by a deadline on the layer clock):
- **Bounded window:** at most `window_bytes` may be issued but unfinished, so a demand copy
  can overtake queued prefetches. A copy can't be reordered once it is on a CUDA stream.
- **Escalation:** a reader that needs a queued prefetch raises it to DEMAND.
- **Stale drop:** a prefetch whose deadline has passed is dropped unless someone pinned it.
- **Stream order:** each copy waits for the compute work enqueued before it was requested.

## 4. The protocol and its verification

Five rules make page movement safe. Each can be switched off (`pool.Bugs`) to plant the bug
it prevents.

| Rule | Prevents | Real-world instance |
|---|---|---|
| 1. Publish a slot only after its load completes | reading a page before its data arrives | vLLM "ghost blocks" (PR #42359) |
| 2. Pin in the same step as the lookup | eviction between check and use | vLLM prefix-block theft (PR #37164) |
| 3. Wait on the load's completion event | reading a prefetched slot early | |
| 4. Free an evicted slot only after its last reader is done (grace period) | GPU use-after-free across streams | |
| 5. Order each load after earlier compute work | reloading T2 before the write-through lands | |

Three layers of evidence:

| Check | What it covers | Result |
|---|---|---|
| `TieredKV.tla` (TLC, exhaustive) | The protocol with both CUDA streams and shared pages | All properties hold; 2,965,564 states. Rules 1–3 each break safety alone; rules 4 and 5 cover each other, and removing both loses writes (6-step trace). |
| `LinkQueue.tla` (TLC, exhaustive, liveness) | The link scheduler's queue | Found a FIFO deadlock that testing had hit first (escalated job skipped); the fix is proven live. |
| `PoolTrace.tla` (TLC trace checking) | The engine's own logged steps, every run | Correct runs accepted (also on Qwen2.5-0.5B with RULER); a check-then-act deviation is rejected at its first step; early publish and unwaited reads violate NoStaleRead. |

Plus run-time checks (`check=True`), which compare every page read with T2, and the tests:
exact-mode outputs match reference decoding token for token across T1 sizes, batch sizes,
chunk sizes, prefix sharing and link policies.

## 5. Measured so far (CPU) and what needs a GPU

All runs so far are on CPU (Qwen2.5-0.5B, RULER at 4K): `results/tierkv_*.md`.

**Measured on CPU** (hardware-independent):
- exactness;
- scores at a given budget;
- pages and bytes moved;
- prefix sharing (19% less link traffic at concurrency 8);
- trace-check verdicts.

**Needs a GPU** (`scripts/run_lab_gpu.sh`, stage `serve`):
- throughput and TTFT/TPOT;
- whether priority link scheduling beats FIFO under contention (the question of whether
  prefetch for one request competes with another's decode);
- whether rules 4 and 5 matter in practice (a GPU stress test with them removed);
- comparison with vLLM's CPU offloading and LMCache.
