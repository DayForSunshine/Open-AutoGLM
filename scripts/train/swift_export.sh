#!/usr/bin/env bash
# Merge a LoRA checkpoint from swift_sft_lora.sh into the base model, giving a
# full model directory that vLLM can serve directly.
#
# Usage (inside the training container):
#   bash swift_export.sh <checkpoint dir> [output dir]
# e.g.
#   bash swift_export.sh /output/autoglm-lora/v0-20261127-120000/checkpoint-1000 /output/autoglm-phone-9b-ft
# Without an output dir, ms-swift writes <checkpoint dir>-merged.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <checkpoint dir> [output dir]" >&2
    exit 1
fi
ADAPTER="$1"
OUTPUT="${2:-}"

if [[ ! -f "$ADAPTER/adapter_config.json" ]]; then
    echo "Not a LoRA checkpoint (no adapter_config.json): $ADAPTER" >&2
    exit 1
fi

args=(--adapters "$ADAPTER" --use_hf true --merge_lora true)
if [[ -n "$OUTPUT" ]]; then
    args+=(--output_dir "$OUTPUT")
fi

swift export "${args[@]}"
