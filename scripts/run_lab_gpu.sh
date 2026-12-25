#!/usr/bin/env bash
# Full tierkv evaluation for the lab GPU (written for an RTX A4000, 16 GB).
# Every number this produces is measured on the GPU. Nothing is simulated.
#
#   bash scripts/run_lab_gpu.sh            # everything (several hours)
#   STAGE=check bash scripts/run_lab_gpu.sh   # 5-minute correctness check only
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/tierkv_$(date +%Y%m%d)}
mkdir -p "$OUT"
PY=${PY:-python}
STAGE=${STAGE:-all}

nvidia-smi | tee "$OUT/nvidia_smi.txt"
$PY -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)" | tee "$OUT/versions.txt"

# 0. Correctness on the GPU: exact mode must equal the ordinary cache, every policy.
$PY -m unittest tests.test_tierkv tests.test_apf_bench 2>&1 | tee "$OUT/unittests.txt"
$PY -m tierkv.bench --model Qwen/Qwen2.5-0.5B-Instruct --device cuda --dtype bfloat16 --ctx 4096 --samples 2 \
    --configs exact:-:lru:0.25 exact:-:apf:0.25 sparse:apf_v2:apf:0.06 --out "$OUT/check.json" | tee "$OUT/check.log"
[ "$STAGE" = check ] && exit 0

SPARSE_CFGS="sparse:apf_v2:apf:0.06 sparse:apf_v2:lru:0.06 sparse:apf_v2:pac:0.06 sparse:apf_v2:aol:0.06
             sparse:ema:lru:0.06 sparse:oracle:lru:0.06"

# 1. Main table: 3B model, dense fits, so accuracy is compared against the dense reference.
for CTX in 8192 16384; do
  $PY -m tierkv.bench --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype bfloat16 --ctx $CTX --samples 10 \
      --workload niah_single --workload niah_multikey --workload variable_tracking --budget 0.05 \
      --equal-memory --configs exact:-:lru:0.25 exact:-:apf:0.25 $SPARSE_CFGS sparse:apf_v2:apf:0.06:block \
      --out "$OUT/qwen3b_ctx${CTX}.json" | tee "$OUT/qwen3b_ctx${CTX}.log"
done

# 2. Memory-constrained regime: 7B weights take ~14.5 GB, so a dense 16K cache does not fit.
#    Dense is expected to OOM (recorded as OOM); tiered runs keep T1 small.
$PY -m tierkv.bench --model mistralai/Mistral-7B-Instruct-v0.2 --device cuda --dtype bfloat16 --ctx 16384 \
    --samples 10 --workload niah_single --workload niah_multikey --budget 0.05 --equal-memory \
    --configs sparse:apf_v2:apf:0.04 sparse:apf_v2:lru:0.04 sparse:apf_v2:pac:0.04 sparse:ema:lru:0.04 \
    --out "$OUT/mistral7b_ctx16k.json" | tee "$OUT/mistral7b_ctx16k.log"

# 3. Sensitivity: attention budget and T1 size (3B, 8K).
for B in 0.02 0.1; do
  $PY -m tierkv.bench --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype bfloat16 --ctx 8192 --samples 10 \
      --budget $B --configs sparse:apf_v2:apf:0.06 sparse:ema:lru:0.06 sparse:oracle:lru:0.06 \
      --out "$OUT/qwen3b_budget${B}.json" | tee "$OUT/qwen3b_budget${B}.log"
done
for T1 in 0.03 0.12; do
  $PY -m tierkv.bench --model Qwen/Qwen2.5-3B-Instruct --device cuda --dtype bfloat16 --ctx 8192 --samples 10 \
      --configs sparse:apf_v2:apf:$T1 sparse:apf_v2:lru:$T1 sparse:apf_v2:pac:$T1 \
      --out "$OUT/qwen3b_t1_${T1}.json" | tee "$OUT/qwen3b_t1_${T1}.log"
done

# 4. Trace-level predictor quality and sparse accuracy on the 3B model (APF-Bench).
$PY -m apf_bench.sparse_eval --model Qwen/Qwen2.5-3B-Instruct --device cuda --ctx 8192 --samples 10 \
    --budgets 0.02 0.05 0.1 --policies dense oracle ema_0.5 h2o_cumulative quest xlayer_speculation apf_v2 apf_v2_r32 \
    --out "$OUT/sparse_eval_qwen3b.json" | tee "$OUT/sparse_eval_qwen3b.log"
echo "done: $OUT"
