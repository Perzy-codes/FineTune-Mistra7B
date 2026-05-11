#!/usr/bin/env bash
# GRPO RLHF alignment on the SFT-tuned Mistral-7B
# Hardware target: NVIDIA A100 80GB

set -euo pipefail

CONFIG="${1:-configs/grpo_config.yaml}"

if [ ! -d "checkpoints/sft/final" ]; then
  echo "[run_grpo] ERROR: SFT checkpoint not found at checkpoints/sft/final"
  echo "Run scripts/run_sft.sh first."
  exit 1
fi

echo "[run_grpo] starting GRPO with verifiable rewards + KL regularization"
python -m src.rlhf.train_grpo --config "$CONFIG"

echo "[run_grpo] done — aligned policy at checkpoints/grpo/final"
