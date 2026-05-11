#!/usr/bin/env bash
# QLoRA Supervised Fine-Tuning on Mistral-7B-Instruct-v0.2
# Hardware target: NVIDIA A100 80GB

set -euo pipefail

CONFIG="${1:-configs/sft_config.yaml}"

echo "[run_sft] preparing data"
python data/prepare_dataset.py --config "$CONFIG"

echo "[run_sft] starting QLoRA SFT"
python -m src.sft.train_qlora --config "$CONFIG"

echo "[run_sft] done — adapter saved to checkpoints/sft/final"
