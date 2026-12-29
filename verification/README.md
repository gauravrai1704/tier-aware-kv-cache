# Verified tiering protocol

`TieredKV.tla` is a TLA+ model of how `tierkv` moves KV pages between T1 (GPU slots)
and T2 (pinned host memory). It models the host issuing work and the GPU running it
later on two CUDA streams:
- the copy stream, which carries T2 → T1 page loads;
- the compute stream, which carries attention reads, appends, write-through and
  grace markers.

Several requests share the pages, as they do with a shared prompt prefix. TLC checks
every interleaving of host steps and GPU completions.

```bash
bash verification/run_tlc.sh          # Java 11+; fetches tla2tools.jar once
```

## Properties

| Property | Meaning |
|---|---|
| `NoStaleRead` | Every attention read sees the page and version it was issued for. |
| `NoLostWrite` | No appended token is lost between T1 and T2 (no reload of an outdated T2 copy). |
| `NoClobber` | No append lands in a slot that holds another page. |
| `TableConsistent` | The page table only points at slots assigned to that page. |
| `RetiredSlotsReturn` | Liveness: every evicted slot becomes free again. |

## The protocol's five rules, and what happens without each

Each switch removes one rule. The first three remove a rule that alone protects
against its hazard, and they correspond to real bug classes.

| Rule removed | Real bug class | Result | Counterexample |
|---|---|---|---|
| none (the protocol) | | **all properties hold** | 27,209 states (2 pages, 2 slots, 2 requests); **2,965,564 states** (3 pages, 2 slots, 2 requests, queue depth 4, 2 appends per page) |
| publish only after the load completes (`BugPublishEarly`) | vLLM "ghost blocks" (PR #42359) | `NoLostWrite` violated | Fetch, Write, CopyExec: an append to a page published early is overwritten by the load still in flight |
| pin in the same step as the lookup (`BugToctou`) | vLLM prefix-block theft, a check-then-act race (PR #37164) | `NoStaleRead` violated | 9 steps: lookup, then eviction and reuse of the slot for another page, then the read is issued |
| wait on the load's completion event (`BugNoWait`) | reading a prefetched slot early | `NoStaleRead` violated | Fetch, Lookup, Issue, CompExec |
| free an evicted slot only after a grace period (`BugEagerReuse`) | use-after-free across streams | holds | the stream-order rule covers this hazard |
| order each load after earlier compute work (`BugNoStreamOrder`) | reload before write-through lands | holds | the grace period covers this hazard |
| **both of the last two** | | `NoLostWrite` violated | Fetch, CopyExec, Write, Evict, Fetch, CopyExec: the reload reads T2 before the append's write-through |

The last two rules each cover the other's hazard. Remove both and the protocol loses
writes; remove only one and it stays correct.

## The link queue (`LinkQueue.tla`)

Testing the multi-request engine (`tierkv/engine.py`) found a deadlock that `TieredKV.tla`
can't express, because that model has no scheduler queue.

- **The setup:** a reader that needs a page whose prefetch is still queued escalates the
  job to DEMAND.
- **The old code:** a queue entry counted as stale when the priority it was pushed with
  differed from the job's current priority. Under the FIFO policy, escalation changes the
  priority but pushes no new entry. The job's only entry then looked stale and was skipped,
  and the reader waited forever.
- **The fix:** entries carry a version that changes only when a new entry is pushed.

`LinkQueue.tla` models the queue and checks two properties: no reader waits on a job that is
neither issued nor queued, and, as liveness, every waiting reader is eventually served.

| Policy | Stale check | Result |
|---|---|---|
| FIFO | priority stamp (old code) | `NoOrphanWait` violated in 4 states, the deadlock seen in testing |
| FIFO | version (fixed) | holds, liveness included |
| priority | priority stamp | holds (escalation always pushes, which hid the bug) |
| priority | version | holds |

## Trace checking (`PoolTrace.tla`)

The models above are checked exhaustively on small instances. Trace checking ties them to
the running code:

1. **Log:** the slot pool logs every protocol step (`tierkv/pool.py`), and the engine logs
   every slot it reads and every tail write. Each step is logged under the lock that orders
   it, so the log is the order in which things actually happened.
2. **Specify:** `PoolTrace.tla` has one action per pool operation, with the protocol's guards.
3. **Replay:** TLC replays the log (`tierkv/trace.py`), following Cirstea, Kuppe, Merz et al.,
   *Validating Traces of Distributed Programs Against TLA+ Specifications*. A step whose guard
   fails is **rejected**; a stale read or clobbered tail violates **NoStaleRead** or
   **NoClobber**.

| Engine run (tiny model, 4 requests, T1 under pressure, layers 0 and 2) | Verdict |
|---|---|
| correct protocol, exact and sparse | accepted (1,000–1,900 events per layer) |
| `toctou`: lookup, then pin later | **rejected** at the first unpinned lookup, event 7–9, whether or not that run went on to read stale data |
| `no_wait` | **NoStaleRead violated** at event 11–15 |
| `publish_early` | **NoStaleRead violated** at event 11–15 |
| `eager_reuse` | accepted on CPU, where the last reader has always finished. Each `Release` records whether the last reader's CUDA event had finished, so on a GPU an early reuse is rejected. |

On real runs (Qwen2.5-0.5B, 4K RULER prompts, 4 concurrent requests, layers 0 and 23), every
trace is accepted: about 3,900 events per layer for sparse decoding and about 19,000 for
exact. TLC replays each in seconds. `serve_bench.py --trace-check` does this for every run,
and `tests/test_engine.py` (`TestTraceValidation`) covers the verdicts above.

## Mapping to the code

Single-request runtime, `tierkv/runtime.py`:

| Rule | Implementation |
|---|---|
| stream order | `_copy_in`: `self.stream.wait_stream(current_stream())` before every prefetch copy |
| wait on the load event | `decode_attention`: `current_stream().wait_event(ev)` for in-flight pages |
| publish after the load | in-flight pages carry their event in `inflight` and are waited on before use |
| lookup and pin together | holds because the host is single-threaded (one request) |
| grace period | **not implemented**: `_alloc` reuses an evicted slot immediately; correct only because of stream order |

Multi-request engine, `tierkv/engine.py` + `pool.py` + `link.py`: all five rules are
implemented, and each can be switched off (`pool.Bugs`, the model's switches).

| Rule | Implementation |
|---|---|
| publish after the load | `SlotPool.reserve` publishes FILLING with a `Fence`; the worker calls `complete` |
| lookup and pin together | `SlotPool.lookup_pin`. The engine also looks up and pins every request's pages before any request may evict, which closes the same-step window of vLLM PR #37164. |
| wait on the load event | `Fence.wait`, which also escalates a queued prefetch |
| grace period | `SlotPool._retire`: RETIRING until the event recorded after the last read completes |
| stream order | `Link._issue`: `copy_stream.wait_event(after)`, where `after` is recorded when the copy is requested |

`tests/test_engine.py` runs the engine with run-time checks (`check=True`: every page read
is compared with T2, the model's `NoStaleRead`):

| Planted bug | Caught on CPU |
|---|---|
| `publish_early` | yes: stale read |
| `toctou` | yes: stale read under T1 pressure |
| `no_wait` | yes: stale read |
| `eager_reuse`, `no_stream_order` | no |

The last two can't show on CPU, where compute is synchronous. The model also shows each is
safe on its own. Their pair needs the GPU stress test.

## Scope

- Finite instances: 2–3 pages, 2 slots, 2 requests, bounded queues.
- Not modelled: page contents, per-head paging, or the sparse selection itself.
- Code vs. model: every run's own protocol steps are trace-checked (`PoolTrace.tla`).
  `PoolTrace.tla` is related to `TieredKV.tla` informally, rule by rule, with no refinement
  proof. Stream order sits below the pool's level and is covered only by `TieredKV.tla`.
