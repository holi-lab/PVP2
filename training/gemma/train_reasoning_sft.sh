#!/bin/bash
# Reasoning-SFT for Gemma-3-4B-IT (LoRA), single GPU.
#   Stage 1: hold out 10% of the training messages, train up to $MAX_EPOCHS epochs,
#            and pick the epoch with the best validation balanced accuracy.
#   Stage 2: retrain on the full training split for that many epochs and save the adapter;
#            evaluate it on the test split.
#
# Usage (from anywhere; paths are relative to the repository root):
#   bash training/gemma/train_reasoning_sft.sh
# Override any of the variables below from the environment, e.g.
#   TRAIN_FILE=data/reasoning_sft/train_seed76.json SEED=76 bash training/gemma/train_reasoning_sft.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."   # repository root

MODEL_ID=${MODEL_ID:-google/gemma-3-4b-it}
TRAIN_FILE=${TRAIN_FILE:-data/reasoning_sft/train.json}
TEST_FILE=${TEST_FILE:-data/reasoning_sft/test.json}
IMAGE_ROOT=${IMAGE_ROOT:-data/images}
OUT=${OUT:-outputs/gemma_reasoning_sft}
MAX_EPOCHS=${MAX_EPOCHS:-10}
VAL_RATIO=${VAL_RATIO:-0.1}
SEED=${SEED:-42}
REPORT_TO=${REPORT_TO:-none}   # set to "wandb" to log to Weights & Biases

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

COMMON=(--model_id "$MODEL_ID" --train_file "$TRAIN_FILE" --image_root "$IMAGE_ROOT"
        --lora_rank 32 --lora_alpha 64 --lora_dropout 0.01
        --lr 1e-4 --batch_size 8 --grad_accum 4 --warmup_ratio 0.03
        --seed "$SEED" --report_to "$REPORT_TO")

echo "=== Stage 1: epoch selection on a ${VAL_RATIO} validation split"
python training/gemma/train_reasoning_sft.py "${COMMON[@]}" \
    --val_ratio "$VAL_RATIO" --epochs "$MAX_EPOCHS" --best_metric balanced_accuracy \
    --output_dir "$OUT/select" --run_name "gemma_reasoning_sft_select_s${SEED}"

BEST_EPOCH=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['epoch'])" \
             "$OUT/select/best_epoch.json")

echo "=== Stage 2: retrain on the full training split for ${BEST_EPOCH} epochs"
python training/gemma/train_reasoning_sft.py "${COMMON[@]}" \
    --val_ratio 0 --epochs "$BEST_EPOCH" --test_file "$TEST_FILE" \
    --output_dir "$OUT/final" --run_name "gemma_reasoning_sft_final_s${SEED}"

echo "Done. adapter: $OUT/final/adapter  test metrics: $OUT/final/test.metrics.json"
