#!/usr/bin/env bash
# Merge GRPO LoRA adapter into base weights and quantize for 4-bit inference
# Hardware target: NVIDIA A100 80GB

set -euo pipefail

BACKEND="${1:-bnb}"   # bnb | awq

echo "[run_compression] merging GRPO adapter into base Mistral-7B"
python -m src.inference.merge_adapter \
  --base_model mistralai/Mistral-7B-Instruct-v0.2 \
  --adapter_path checkpoints/grpo/final \
  --output_path merged_model/mistral7b-grpo-merged

echo "[run_compression] quantizing with backend=${BACKEND}"
python -m src.inference.quantize_export \
  --merged_path merged_model/mistral7b-grpo-merged \
  --output_path merged_model/mistral7b-grpo-4bit \
  --backend "$BACKEND"

echo "[run_compression] done"
