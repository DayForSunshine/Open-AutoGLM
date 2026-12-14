#!/usr/bin/env bash
# LoRA fine-tuning of AutoGLM-Phone-9B with ms-swift on data produced by
#   scripts/convert_android_control.py --format swift --relative-paths
#
# Usage (inside the training container):
#   bash swift_sft_lora.sh [extra swift sft args...]
# Every setting below can be overridden with an environment variable, e.g.
#   EPOCHS=2 LR=5e-5 bash swift_sft_lora.sh
set -euo pipefail

MODEL="${MODEL:-zai-org/AutoGLM-Phone-9B}"
MODEL_TYPE="${MODEL_TYPE:-glm4_1v}"        # GLM-4.1V architecture; check with your ms-swift version
DATA_DIR="${DATA_DIR:-/data}"              # directory holding the jsonl and images/
DATASET="${DATASET:-android_control_train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-/output/autoglm-lora}"

LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LR="${LR:-1e-4}"
EPOCHS="${EPOCHS:-1}"
MAX_LENGTH="${MAX_LENGTH:-12288}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACC="${GRAD_ACC:-16}"
SAVE_STEPS="${SAVE_STEPS:-500}"
SAVE_LIMIT="${SAVE_LIMIT:-2}"
NUM_WORKERS="${NUM_WORKERS:-4}"

# DATASET may list several files separated by spaces, all inside DATA_DIR, e.g.
#   DATASET="trajectories.jsonl android_control_train.jsonl#3000"
# (ms-swift's "#N" suffix samples N rows from that file).
read -r -a DATASETS <<< "$DATASET"
for ds in "${DATASETS[@]}"; do
    if [[ ! -f "$DATA_DIR/${ds%%#*}" ]]; then
        echo "Dataset not found: $DATA_DIR/${ds%%#*}" >&2
        exit 1
    fi
done
mkdir -p "$OUTPUT_DIR"

# Image paths in the jsonl are relative (images/xxx.png); ms-swift resolves
# them against the current directory, so run from the data directory.
cd "$DATA_DIR"

swift sft \
    --model "$MODEL" \
    --use_hf true \
    --model_type "$MODEL_TYPE" \
    --dataset "${DATASETS[@]}" \
    --train_type lora \
    --lora_rank "$LORA_RANK" \
    --lora_alpha "$LORA_ALPHA" \
    --target_modules all-linear \
    --freeze_vit true \
    --loss_scale last_round \
    --torch_dtype bfloat16 \
    --max_length "$MAX_LENGTH" \
    --per_device_train_batch_size "$BATCH_SIZE" \
    --gradient_accumulation_steps "$GRAD_ACC" \
    --gradient_checkpointing true \
    --learning_rate "$LR" \
    --num_train_epochs "$EPOCHS" \
    --warmup_ratio 0.03 \
    --logging_steps 10 \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit "$SAVE_LIMIT" \
    --dataloader_num_workers "$NUM_WORKERS" \
    --output_dir "$OUTPUT_DIR" \
    "$@" 2>&1 | tee -a "$OUTPUT_DIR/train.log"
