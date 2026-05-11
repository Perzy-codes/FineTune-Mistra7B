#!/usr/bin/env bash
# Agentic evaluation pipeline: multi-step tool-calling + LLM-as-judge scoring
# Requires ANTHROPIC_API_KEY or OPENAI_API_KEY in env

set -euo pipefail

CONFIG="${1:-configs/eval_config.yaml}"

if [ -z "${ANTHROPIC_API_KEY:-}" ] && [ -z "${OPENAI_API_KEY:-}" ]; then
  echo "[run_eval] WARN: no judge API key set (ANTHROPIC_API_KEY / OPENAI_API_KEY)"
fi

echo "[run_eval] running agentic evaluation pipeline"
python -m src.evaluation.run_eval --config "$CONFIG"

echo "[run_eval] done — see outputs/eval/"
