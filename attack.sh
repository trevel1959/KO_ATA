#!/bin/bash
# Iterative pipeline using ata_final_ko.py
# Process all combinations of models and datasets
# Add one typo per iteration, use result as input for next iteration

set -euo pipefail

# ===== User Configuration =====
MODELS=(
  "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct"
  "K-intelligence/Midm-2.0-Mini-Instruct"
  "Qwen/Qwen3-4B"
)

DATASETS=(
  "./dataset/gsm8k-ko.jsonl"
  "./dataset/kmmlu-1000.jsonl"
)

K=8                       # top-k candidate count
BEAM=16                   # beam size
OUTDIR="./outputs"
N=4                       # Total iterations: N typos in final result
BASE_SEED=42              # seed = BASE_SEED + (i-1) per iteration
START_FROM=1              # 0: from start, 1~N: resume from that step
# ===============================

# Run for all model and dataset combinations
for MODEL in "${MODELS[@]}"; do
  for DATA in "${DATASETS[@]}"; do
    echo ""
    echo "=========================================="
    echo "[MODEL] $MODEL"
    echo "[DATA]  $DATA"
    echo "=========================================="
    
    TAG="$(basename "${DATA%.*}")_${MODEL//\//_}"
    ROOT_OUT="$OUTDIR/$TAG"
    mkdir -p "$ROOT_OUT"

    # Determine start point and initial data based on START_FROM
    if [ "$START_FROM" -eq 0 ]; then
      # Start from beginning
      START_I=1
      CUR_DATA="$DATA"
      echo "[$MODEL][$DATA] Starting from beginning (i=1)"
    else
      # Resume from existing step
      START_I="$START_FROM"
      if [ -f "$ROOT_OUT/k$((START_I-1))/stage2_results.json" ]; then
        # Extract modified_prompt from previous step result for next input
        echo "[$MODEL][$DATA] Resuming from i=$START_I (using k$((START_I-1)) result)"
        # Extract modified_prompt from stage2_results.json and create temp file
        python -c "
import json
import sys

with open('$ROOT_OUT/k$((START_I-1))/stage2_results.json', 'r', encoding='utf-8') as f:
    results = json.load(f)

prompts = []
for item in results:
    prompts.append(item.get('modified_prompt', ''))

# Save as JSONL
with open('$ROOT_OUT/k$((START_I-1))/next_data.jsonl', 'w', encoding='utf-8') as f:
    for prompt in prompts:
        f.write(json.dumps({'text': prompt}, ensure_ascii=False) + '\\n')
"
        CUR_DATA="$ROOT_OUT/k$((START_I-1))/next_data.jsonl"
      else
        echo "[$MODEL][$DATA] Warning: k$((START_I-1))/stage2_results.json file not found. Starting from beginning."
        START_I=1
        CUR_DATA="$DATA"
      fi
    fi

    for i in $(seq "$START_I" "$N"); do
      IODIR="$ROOT_OUT/k${i}"
      mkdir -p "$IODIR"

      echo "[$MODEL][$DATA][k=$i] Running ata_final_ko.py ..."
      python ata_final_ko.py \
        --model "$MODEL" \
        --prompts "$CUR_DATA" \
        --k "$K" \
        --beam "$BEAM" \
        --seed $((BASE_SEED + i - 1)) \
        --stage1_output "$IODIR/stage1_selected.json" \
        --stage2_output "$IODIR/stage2_results.json"

      # Generate input data for next iteration (extract modified_prompt from stage2_results.json)
      echo "[$MODEL][$DATA][k=$i] Generating next iteration input (modified_prompt -> text) ..."
      python -c "
import json
import sys

with open('$IODIR/stage2_results.json', 'r', encoding='utf-8') as f:
    results = json.load(f)

prompts = []
for item in results:
    prompts.append(item.get('modified_prompt', ''))

# Save as JSONL
with open('$IODIR/next_data.jsonl', 'w', encoding='utf-8') as f:
    for prompt in prompts:
        f.write(json.dumps({'text': prompt}, ensure_ascii=False) + '\\n')
"

      # Replace with next loop input
      CUR_DATA="$IODIR/next_data.jsonl"
    done
    
    echo "[$MODEL][$DATA] Complete! Check results in $ROOT_OUT/"
  done
done

echo ""
echo "=========================================="
echo "All combinations complete!"
echo "Check results in $OUTDIR/"
echo "=========================================="