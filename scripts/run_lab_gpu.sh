#!/usr/bin/env bash
# Full PACT-KV / tierkv evaluation on the lab GPU (written for an RTX A4000, 16 GB).
# Every number is measured on the GPU. Nothing is simulated.
#
#   bash scripts/prepare_datasets.sh           # once: RULER + LongBench with their official code
#   STAGE=check bash scripts/run_lab_gpu.sh    # 5-10 min: correctness on the GPU
#   STAGE=main  bash scripts/run_lab_gpu.sh    # one stage; stages: check main scale ctx longbench mem sens traces
#   bash scripts/run_lab_gpu.sh                # everything (about a day)
#
# Llama models are gated on Hugging Face: run `huggingface-cli login` with an account that has access.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/gpu_$(date +%Y%m%d)}
PY=${PY:-python}
STAGE=${STAGE:-all}
N=${N:-25}                       # samples per task (RULER prepared with N=50, so 25 leaves a disjoint dev half)
mkdir -p "$OUT"
R=data/ruler
LB="data/longbench/repo:data/longbench/data"
run() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }
bench() { $PY -m tierkv.bench --device cuda --dtype bfloat16 "$@"; }

RULER_ALL="niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2"
RULER_CORE="niah_single_2 niah_multikey_2 niah_multivalue vt fwe qa_1"
ds() { local m=$1 len=$2; shift 2; for t in "$@"; do echo --dataset "ruler:$R/$m/$len:$t"; done; }

# Systems compared at equal T1 memory (KV pool + each method's metadata):
#   dense (all KV on GPU), hf_offload (transformers offloaded cache: industry-standard dense offload),
#   APF v2 and APF v2 predict-then-verify (ours), InfiniGen, Quest, ArkVale, ShadowKV (re-implemented on the same data plane), EMA, oracle.
SYSTEMS="hf_offload sparse:apf_v2:apf:0.06 sparse:apf_v2v:apf:0.06 sparse:infinigen:lru:0.06 sparse:quest:lru:0.06
         sparse:shadowkv:lru:0.06 sparse:ema:lru:0.06 sparse:oracle:lru:0.06"

if run check; then
  nvidia-smi | tee "$OUT/nvidia_smi.txt"
  $PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)" | tee "$OUT/versions.txt"
  $PY -m unittest tests.test_tierkv tests.test_engine tests.test_apf_bench 2>&1 | tee "$OUT/unittests.txt"
  bench --model Qwen/Qwen2.5-0.5B-Instruct --workload niah_single --samples 2 --ctx 4096 \
      --configs exact:-:lru:0.25 exact:-:apf:0.25 hf_offload sparse:apf_v2:apf:0.06 sparse:shadowkv:lru:0.06 \
      sparse:infinigen:lru:0.06 --out "$OUT/check.json" | tee "$OUT/check.log"
  [ "$STAGE" = check ] && exit 0
fi

# 1. Main table: all 13 RULER tasks at 8K, two model families of ~3B.
if run main; then
  for M in Qwen/Qwen2.5-3B-Instruct meta-llama/Llama-3.2-3B-Instruct; do
    b=$(basename $M)
    bench --model $M $(ds $b 8192 $RULER_ALL) --samples $N --budget 0.05 --equal-memory --configs $SYSTEMS \
        --out "$OUT/main_${b}_8k.json" | tee "$OUT/main_${b}_8k.log"
    # ArkVale at its original page size (32 tokens); the other systems use 16
    bench --model $M $(ds $b 8192 $RULER_ALL) --samples $N --budget 0.05 --block-size 32 --equal-memory --no-dense \
        --configs sparse:arkvale:lru:0.06 sparse:apf_v2:apf:0.06 --out "$OUT/main_${b}_8k_page32.json" | tee "$OUT/main_${b}_8k_page32.log"
  done
fi

# 2. Model size: 0.5B -> 7B, 2 and 8 KV heads (head-granular paging matters more with more KV heads).
if run scale; then
  for M in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct \
           meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct mistralai/Mistral-7B-Instruct-v0.2; do
    b=$(basename $M)
    bench --model $M $(ds $b 8192 $RULER_CORE) --samples $N --budget 0.05 --equal-memory \
        --configs sparse:apf_v2:apf:0.06 sparse:apf_v2v:apf:0.06 sparse:apf_v2:apf:0.06:block sparse:infinigen:lru:0.06 sparse:quest:lru:0.06 \
        sparse:shadowkv:lru:0.06 --out "$OUT/scale_${b}.json" | tee "$OUT/scale_${b}.log"
  done
fi

# 3. Context length.
if run ctx; then
  for LEN in 4096 16384; do
    bench --model Qwen/Qwen2.5-3B-Instruct $(ds Qwen2.5-3B-Instruct $LEN $RULER_CORE) --samples $N --budget 0.05 \
        --equal-memory --configs $SYSTEMS --out "$OUT/ctx_qwen3b_${LEN}.json" | tee "$OUT/ctx_qwen3b_${LEN}.log"
  done
fi

# 4. LongBench (real documents), official prompts and metrics, truncated to 16K.
if run longbench; then
  LBT="narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique gov_report qmsum multi_news trec triviaqa samsum passage_count passage_retrieval_en lcc repobench-p"
  bench --model Qwen/Qwen2.5-3B-Instruct $(for t in $LBT; do echo --dataset "longbench:$LB:$t"; done) --samples $N \
      --max-length 16000 --budget 0.05 --equal-memory --configs $SYSTEMS --out "$OUT/longbench_qwen3b.json" | tee "$OUT/longbench_qwen3b.log"
fi

# 5. Memory-constrained regime: Mistral-7B weights take ~14.5 GB, so a dense 16K KV cache does not fit.
#    Dense and hf_offload's prefill are expected to OOM and are recorded as OOM.
if run mem; then
  bench --model mistralai/Mistral-7B-Instruct-v0.2 $(ds Mistral-7B-Instruct-v0.2 16384 $RULER_CORE) --samples $N \
      --budget 0.05 --equal-memory --configs hf_offload sparse:apf_v2:apf:0.04 sparse:apf_v2v:apf:0.04 sparse:infinigen:lru:0.04 \
      sparse:quest:lru:0.04 sparse:shadowkv:lru:0.04 --out "$OUT/mem_mistral7b_16k.json" | tee "$OUT/mem_mistral7b_16k.log"
fi

# 6. Sensitivity: attention budget and T1 size.
if run sens; then
  for B in 0.02 0.1; do
    bench --model Qwen/Qwen2.5-3B-Instruct $(ds Qwen2.5-3B-Instruct 8192 $RULER_CORE) --samples $N --budget $B \
        --equal-memory --no-dense --configs sparse:apf_v2:apf:0.06 sparse:infinigen:lru:0.06 sparse:quest:lru:0.06 \
        sparse:shadowkv:lru:0.06 --out "$OUT/sens_budget${B}.json" | tee "$OUT/sens_budget${B}.log"
  done
  for T1 in 0.03 0.12; do
    bench --model Qwen/Qwen2.5-3B-Instruct $(ds Qwen2.5-3B-Instruct 8192 $RULER_CORE) --samples $N --no-dense \
        --configs sparse:apf_v2:apf:$T1 sparse:apf_v2:lru:$T1 sparse:apf_v2:pac:$T1 sparse:apf_v2:aol:$T1 \
        --out "$OUT/sens_t1_${T1}.json" | tee "$OUT/sens_t1_${T1}.log"
  done
fi

# 7. Concurrency: many requests share T1 and the PCIe link (multi-request engine, tierkv/engine.py).
#    The first run has --check: every page read is compared with T2 on the GPU, where the
#    grace-period and stream-order rules actually matter.
if run serve; then
  SV() { $PY -m tierkv.serve_bench --device cuda --dtype bfloat16 "$@"; }
  SV --model Qwen/Qwen2.5-0.5B-Instruct $(ds Qwen2.5-0.5B-Instruct 4096 niah_single_1 vt) --samples 4 \
      --concurrency 1 4 8 --configs sparse:apf_v2v:priority exact:-:priority --check \
      --out "$OUT/serve_check.json" | tee "$OUT/serve_check.log"
  for M in Qwen2.5-3B-Instruct Llama-3.2-3B-Instruct; do
    HFM=$([ $M = Llama-3.2-3B-Instruct ] && echo meta-llama/$M || echo Qwen/$M)
    SV --model $HFM $(ds $M 8192 $RULER_CORE) --samples 6 --concurrency 1 2 4 8 16 \
        --configs sparse:apf_v2v:priority sparse:apf_v2v:fifo sparse:apf_v2:priority sparse:apf_v2v:priority:noshare \
        --out "$OUT/serve_${M}.json" | tee "$OUT/serve_${M}.log"
  done
  # popular-document workload: each prompt submitted 4 times (prefix sharing)
  SV --model Qwen/Qwen2.5-3B-Instruct $(ds Qwen2.5-3B-Instruct 8192 niah_multikey_2 qa_1) --samples 4 --repeat 4 \
      --concurrency 4 8 16 --configs sparse:apf_v2v:priority sparse:apf_v2v:priority:noshare \
      --out "$OUT/serve_repeat.json" | tee "$OUT/serve_repeat.log"
fi

# 8. Predictor quality on recorded attention (APF-Bench).
if run traces; then
  $PY -m apf_bench.sparse_eval --model Qwen/Qwen2.5-3B-Instruct --device cuda --ctx 8192 --samples 10 \
      --budgets 0.02 0.05 0.1 --policies dense oracle ema_0.5 h2o_cumulative quest xlayer_speculation apf_v2 apf_v2_r32 \
      --out "$OUT/sparse_eval_qwen3b.json" | tee "$OUT/sparse_eval_qwen3b.log"
fi
echo "done: $OUT"
