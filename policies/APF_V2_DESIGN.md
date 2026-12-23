# APF v2: design

APF v2 decides which KV blocks of each (layer, KV head) must be resident in GPU memory for the next attention computation. The rest can sit in CPU memory, or be skipped entirely under sparse attention. Code: `policies/apf_v2.py`. Evaluation: `apf_bench/sparse_eval.py`.

## Requirements (from APF-Bench measurements on real attention)

| # | Observation | Requirement |
|---|---|---|
| R1 | A predictor that learns only from the attention it computed never sees a block it dropped, so the block is lost for good (the "observation feedback loop"). | At least one signal must score **every** block, resident or not. |
| R2 | Before the first decode step there is no decode history, so history predictors fall back to sink+recency and miss mid-context facts. | Seed the history from **prefill attention**, which is dense and therefore free. |
| R3 | Selection that uses the current query (Quest) leaves no time to fetch anything from CPU memory. | The prediction must be ready **at least one layer early**. |
| R4 | A shared block set for all layers and heads keeps less attention than per-head sets. | Select per (layer, KV head). |
| R5 | Attention sinks and the block being written always carry mass. | Always keep them; they are cheap to keep. |

## Mechanism

```
prefill (dense) ──► seed EMA[l,h,b]  = block mass of the last 16 prompt queries
                └─► sketch channels  = top-r key channels per (l,h) by mean |K|

decode step t, layer l:
  q̂_l   = RoPE(W_q^l · x_{l-1})                # layer l-1's attention input: one layer early
  spec  = softmax(q̂_l[ch] · K_sketch[ch]) → block mass   # r of D channels, every block
  temp  = EMA of attention actually computed (sparse), seeded from prefill
  keep  = sink ∪ current ∪ top_k( max(spec, temp) )      # per (l, h)
  attention over keep only; observed mass → EMA
```

* **Why max and not a weighted sum?** Both terms estimate attention mass on the same scale. Taking the max lets either source rescue a block, which is the point of R1. It also has no mixing weight to tune. A fixed slot split (`combine="quota"`) is kept as an ablation.
* **Why a key sketch?** Speculation must score blocks that are not resident (R1). Full keys for every block would cost half the KV cache. `r` channels per head cost `r / (2·D)` of the KV cache (for `D = 128`: 6.3% at r = 16, 3.1% at r = 8). Channels are chosen once, at prefill, from mean |K|. This is a simpler stand-in for InfiniGen's offline weight skewing.
* **Lead time.** The speculative query for layer `l` exists as soon as layer `l-1`'s attention input does, so blocks can be fetched while layer `l-1` runs. Layer 0 has no such signal and uses the seeded EMA only. In a real system, layer 0's blocks for step `t+1` can be fetched during the later layers of step `t`.

## Relation to prior work

| | history | speculation | needs full keys on GPU | lead time |
|---|---|---|---|---|
| H2O / SnapKV | yes (prefill-seeded) | no | n/a (eviction) | n/a |
| Quest | no | current query, min/max keys | metadata only | none |
| InfiniGen | no | partial query/keys, next layer | partial keys | 1 layer |
| **APF v2** | yes, seeded, sparse-observed | next layer, key sketch | sketch only | 1 layer |

What is new is combining sparse-observed history with sketch speculation, specifically so that the feedback loop can't lose a block for good, and evaluating it by task accuracy under sparse decoding.

## Open questions (next experiments)
1. Does the result hold on 7–8B models, at 16–32K contexts, and on RULER/LongBench? This needs a GPU.
2. Should the sketch channels be chosen per head from the query/key product (as InfiniGen does), rather than from mean |K|?
3. Learned combiner: a small model on features (spec, temp, age, layer, head type). It should be added only if it beats `max` on the dev set.
4. Real transfers: pinned host KV, layer-wise async copies, and a measured stall breakdown. This is the real-system phase.
