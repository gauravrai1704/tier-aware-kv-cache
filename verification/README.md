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

## Mapping to `tierkv/runtime.py`

| Rule | Implementation |
|---|---|
| stream order | `_copy_in`: `self.stream.wait_stream(current_stream())` before every prefetch copy |
| wait on the load event | `decode_attention`: `current_stream().wait_event(ev)` for in-flight pages |
| publish after the load | in-flight pages carry their event in `inflight` and are waited on before use |
| lookup and pin together | holds because the host is single-threaded (one request); a multi-request runtime must pin under the same lock as the lookup |
| grace period | **not implemented**: `_alloc` reuses an evicted slot immediately |

The current runtime is therefore correct only because it follows the stream-order rule.
A runtime that drops `wait_stream`, for example to let copies overlap more compute, must
add the grace period (free the slot after a CUDA event recorded behind its last reader),
or it reproduces the lost-write trace above.

## Scope

- Finite instances: 2–3 pages, 2 slots, 2 requests, bounded queues.
- Not modelled: page contents, per-head paging, or the sparse selection itself.
- Not checked: whether the Python code matches the model (the table above is a
  manual mapping). That is the gap the multi-request runtime closes by implementing
  the model's actions directly.
