# APF-Bench: KV-block predictors measured on real attention

APF-Bench measures how well a predictor chooses which KV blocks to keep in GPU memory. It uses attention recorded from **real models on real prompts**. Nothing in it generates synthetic attention scores.

It is step 1 of the APF rework. It replaces the synthetic-attention evaluation (`simulate_attention_scores` in `policies/speculative_prefetcher.py`) with traces from real models.

## How it works

```
trace.py     run a Hugging Face model, hook its attention layers, and record each
             decode step's attention per (layer, KV head, 16-token block)
predictors.py   oracle, StreamingLLM sink+window, previous step, EMA, H2O,
             legacy APF (the paper's, unchanged), InfiniGen-style cross-layer
             speculation, Quest
evaluate.py  replay every trace through every predictor at several GPU budgets,
             lookaheads and selection granularities
sparse_eval.py  decode with attention restricted to each predictor's blocks,
             with predictors running online, and score the task answers
```

The hook only observes. After recording, it calls the stock SDPA kernel, so the text the model generates (and whether it solved the task) is unchanged. Each trace stores the generation and a `correct` flag.

### What gets recorded at each decode step, layer and KV head

| array | content |
|---|---|
| `mass` | ground truth: softmax attention mass per block, averaged over the query heads sharing the KV head (GQA) |
| `quest` | Quest's per-block upper bound from min/max keys and the current query |
| `xlayer` | layer *l*'s attention predicted from layer *l−1*'s attention input through layer *l*'s `W_q` + RoPE (InfiniGen-style, full keys) |

### Metrics
* **mass recall**: the share of true attention mass on blocks kept in GPU memory under a budget of *k* = ⌈budget·n_blocks⌉ blocks. Both the mean and the 5th percentile are reported. The 5th percentile matters because one head missing a needle can break the answer.
* **top-k recall**: the share of the true top-*k* blocks that were kept.

### Prediction horizons
How early a prediction is available decides how much PCIe time can be hidden:

* `d step(s)`: uses only attention observed up to *d* steps earlier
* `1 layer`: available one layer ahead
* `same-step`: available only at the last moment

### Granularities
* `head`: a separate selection for each layer and KV head
* `block`: one block set shared by all layers and heads, as in a vLLM-style block table and the ICDCIT PACT-KV design

## Usage

```bash
pip install torch transformers datasets numpy
# if the Hub's Xet storage host is blocked by your network:
export HF_HUB_DISABLE_XET=1

python -m apf_bench.trace --model Qwen/Qwen2.5-0.5B-Instruct \
    --workload niah_multikey --workload variable_tracking --workload summarize \
    --ctx 4096 --steps 64 --samples 3 --out traces/

python -m apf_bench.evaluate "traces/*.npz" --budgets 0.05 0.1 0.2 --lookahead 1 4 --json results.json
```

On a GPU, pass `--device cuda --dtype bfloat16` and a larger model, such as `meta-llama/Llama-3.1-8B-Instruct` or `mistralai/Mistral-7B-Instruct-v0.3`.

Any decoder model whose attention module exposes `q_proj`, `layer_idx`, `head_dim` and `num_key_value_groups` works. That covers the Llama, Mistral and Qwen2 families in `transformers` ≥ 5.

## Task accuracy under sparse attention (`sparse_eval.py`)

Mass recall only estimates the error. `sparse_eval.py` measures the outcome directly:

1. Prefill is dense and runs once per prompt. Its KV cache is copied for each configuration.
2. During greedy decoding, each (layer, KV head) attends only to the top-*k* blocks its predictor chose. The block being written is always kept.
3. Predictors run **online**. History-based predictors only see the attention the sparse model actually computed, so a block that is dropped once is never observed again.
4. History predictors are **seeded from prefill attention**: the block mass of the last 16 prompt queries, as in SnapKV's observation window. Prefill is dense, so recording it costs nothing extra. `--no-prefill-seed` turns this off. Without the seed, history predictors fall back to sink+window at step 0 and can never discover a block in the middle of the context.
5. `prev_step_fullobs` is a diagnostic. It is given the dense attention of earlier steps, which a real sparse system never computes. The gap between it and `prev_step` measures what that feedback loop costs.

Three numbers are reported per cell:
* task accuracy
* retention: accuracy on the prompts the dense model solved
* token agreement with the dense generation

```bash
python -m apf_bench.sparse_eval --workload niah_single --workload niah_multikey \
    --ctx 4096 --samples 6 --budgets 0.02 0.05 0.1 --max-new 40 --out sparse.json
# one block set shared by all layers/heads (the PACT-KV design), history predictors only:
python -m apf_bench.sparse_eval ... --granularity block
```

## Workloads (`workloads.py`)
All haystacks are real WikiText-103 text. The needle tasks follow the RULER recipe but are generated locally.

* `niah_single`, `niah_multikey`: find a magic number for a key, then quote the sentence it appears in
* `variable_tracking`: multi-hop chain `VAR B = VAR A`, …
* `summarize`: open-ended, with diffuse attention

## Known limitations (next steps)
* Prefill attention is not recorded, so H2O's accumulator starts at decode.
* `xlayer` uses full keys. It is therefore an upper bound for InfiniGen, which uses partial channels and skewed weights.
* `sparse_eval.py` uses its own decode attention in PyTorch, which is correct but slow. It measures accuracy only, never latency.
* Single request only. PCIe contention between requests belongs in the real-system phase, not here.
