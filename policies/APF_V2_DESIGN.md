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

## First measurements (Qwen2.5-0.5B-Instruct, CPU, needle tasks at about 4.2K tokens)

Cells are prompts answered correctly with decode attention restricted to the selected blocks. The dense model solves all of them. Prefill is dense. Design choices were made on a **dev set** (seed 1, 6 prompts) and then measured once on a **held-out set** (seed 0, 12 prompts).

**Held-out, 12 prompts** (baseline rows come from the earlier run on the same prompts):

| policy | resident besides selected blocks | 2% | 5% | 10% |
|---|---|---|---|---|
| oracle top-k | (not realisable) | 12 | 12 | 12 |
| EMA, prefill-seeded | none | 1 | 10 | 12 |
| Quest | min/max keys (12.5% of KV at D=64) | 3 | 7 | 12 |
| one-layer speculation, full keys | all keys (50% of KV) | 9 | 11 | 12 |
| **APF v2, full keys** | all keys (50%) | 8 | 11 | 12 |
| **APF v2, r = 32 sketch** | 32/64 channels (25%) | **11** | **12** | **12** |
| APF v2, r = 16 sketch | 16/64 channels (12.5%) | 1 | 7 | 11 |
| ablation: speculation only | all keys (50%) | 8 | 11 | 11 |
| ablation: max-combination | all keys (50%) | 6 | 12 | 12 |

**Key-sketch top-k recall** (real queries, dev prompts; `apf_bench/sketch_quality.py`):

| sketch | r=8 | r=16 | r=32 |
|---|---|---|---|
| top-\|K\| channels | 0.50 | 0.65 | 0.80 |
| RoPE pairs by E\|q\|·E\|k\| (used) | 0.60 | 0.71 | 0.85 |
| PCA of keys | 0.57 | 0.67 | 0.78 |
| query-weighted PCA | 0.61 | 0.70 | 0.82 |

**Reading these honestly.**
- With 12 prompts, one prompt is 8 points. Differences of 1–3 prompts between the speculative variants are within noise.
- The robust findings are these:
  1. Seeded history plus speculation together are much stronger than history alone at small budgets.
  2. Sketch quality is the bottleneck. On this model (head dim 64, 7 query heads per KV head) 16 channels are not enough, while 32 are.
- The r = 32 sketch beating full keys is unexplained. It may be noise, or the sketch may act as a regulariser on the *predicted* query. It needs more prompts before it can be claimed.
- Memory: the sketch is resident for every block. On 7–8B models (head dim 128) r = 32 costs 12.5% of the KV cache, and r = 16 costs 6.3%.

## Open questions (next experiments)
1. Does the result hold on 7–8B models, at 16–32K contexts, and on RULER/LongBench? This needs a GPU.
2. Better sketches at small r: InfiniGen-style offline skewing of W_q/W_k, or a separate channel set per query group. Static per-KV-head channels must serve all 7 query heads of a group on this model.
3. Learned combiner: a small model on features (spec, temp, age, layer, head type). It should be added only if it beats `max` on the dev set.
4. Real transfers: pinned host KV, layer-wise async copies, and a measured stall breakdown. This is the real-system phase.
