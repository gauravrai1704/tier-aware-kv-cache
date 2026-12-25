#!/usr/bin/env bash
# Build the standard benchmarks with their OFFICIAL code (run once, on a machine with internet).
#
#   RULER (NVIDIA): all 13 tasks, generated per model tokenizer and context length by RULER's
#                   own scripts/data/prepare.py. Output: data/ruler/<model>/<length>/<task>/validation.jsonl
#   LongBench (THUDM): official data.zip and repo (prompts, lengths, metrics).
#                      Output: data/longbench/{repo,data}
#
#   MODELS="Qwen/Qwen2.5-3B-Instruct" LENGTHS="8192 16384" N=50 bash scripts/prepare_datasets.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
PY=${PY:-python}
MODELS=${MODELS:-"Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.2-1B-Instruct meta-llama/Llama-3.2-3B-Instruct mistralai/Mistral-7B-Instruct-v0.2"}
LENGTHS=${LENGTHS:-"4096 8192 16384"}
N=${N:-50}
TASKS=${TASKS:-"niah_single_1 niah_single_2 niah_single_3 niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multivalue niah_multiquery vt cwe fwe qa_1 qa_2"}
mkdir -p data/ext

# ---- RULER ---------------------------------------------------------------------------------
if [ ! -d data/ext/RULER ]; then
  git clone https://github.com/NVIDIA/RULER.git data/ext/RULER
fi
(cd data/ext/RULER && git lfs install --local && git lfs pull)              # english_words.json etc.
$PY -m pip install -q wonderwords nltk pyyaml tenacity html2text beautifulsoup4 scipy
$PY -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
J=data/ext/RULER/scripts/data/synthetic/json
if [ ! -f "$J/PaulGrahamEssays.json" ]; then (cd "$J" && $PY download_paulgraham_essay.py); fi
if [ ! -f "$J/squad.json" ]; then (cd "$J" && bash download_qa_dataset.sh); fi
# RULER's prepare.py launches `python`; make sure that is this interpreter
export PATH="$(dirname "$(command -v $PY)"):$PATH"
for M in $MODELS; do
  for LEN in $LENGTHS; do
    OUT="$ROOT/data/ruler/$(basename "$M")/$LEN"
    for T in $TASKS; do
      [ -s "$OUT/$T/validation.jsonl" ] && continue
      (cd data/ext/RULER/scripts/data && $PY prepare.py --save_dir "$OUT" --benchmark synthetic --task "$T" \
          --tokenizer_path "$M" --tokenizer_type hf --max_seq_length "$LEN" --model_template_type base \
          --num_samples "$N")
    done
  done
done

# ---- LongBench ----------------------------------------------------------------------------
mkdir -p data/longbench
[ -d data/longbench/repo ] || git clone https://github.com/THUDM/LongBench.git data/longbench/repo
if [ ! -d data/longbench/data ]; then
  curl -L -o data/longbench/data.zip https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip
  (cd data/longbench && unzip -q data.zip)
fi
$PY -m pip install -q rouge fuzzywuzzy jieba python-Levenshtein
echo "datasets ready under data/"
