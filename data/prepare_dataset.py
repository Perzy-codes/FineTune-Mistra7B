"""
Dataset preparation for QLoRA SFT + GRPO RLHF on FinGPT data.

Reads dataset from HuggingFace, applies instruction prompt template,
performs stratified split, and writes JSONL files for downstream training
and evaluation.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import yaml
from datasets import load_dataset
from tqdm import tqdm


PROCESSED_DIR = Path("data/processed")
PROMPT_TEMPLATE_PATH = Path("data/prompts/sft_template.txt")


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_prompt_template() -> str:
    with open(PROMPT_TEMPLATE_PATH, "r") as f:
        return f.read()


def format_example(example: dict, template: str) -> Dict[str, str]:
    """Format a single FinGPT example into prompt-completion pair."""
    question = example.get("input") or example.get("instruction") or ""
    answer = example.get("output") or example.get("response") or ""
    prompt = template.format(question=question.strip())
    completion = json.dumps(
        {"reasoning": "", "answer": answer.strip()},
        ensure_ascii=False,
    )
    return {
        "prompt": prompt,
        "completion": completion,
        "question": question.strip(),
        "reference": answer.strip(),
    }


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sft_config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regression_size", type=int, default=500)
    args = parser.parse_args()

    cfg = load_config(args.config)
    random.seed(args.seed)

    dataset_name = cfg["data"]["dataset_name"]
    val_ratio = cfg["data"]["validation_split_ratio"]
    print(f"[data] loading {dataset_name}")
    ds = load_dataset(dataset_name, split=cfg["data"]["train_split"])

    template = load_prompt_template()
    print(f"[data] formatting {len(ds)} examples")
    formatted = [format_example(ex, template) for ex in tqdm(ds)]

    # Stratified shuffle + split
    random.shuffle(formatted)
    n_val = int(len(formatted) * val_ratio)
    n_reg = min(args.regression_size, len(formatted) // 10)

    regression = formatted[:n_reg]
    val = formatted[n_reg : n_reg + n_val]
    train = formatted[n_reg + n_val :]

    print(f"[data] splits: train={len(train)}, val={len(val)}, regression={len(regression)}")

    # SFT splits (full prompt + completion)
    write_jsonl(PROCESSED_DIR / "sft_train.jsonl", train)
    write_jsonl(PROCESSED_DIR / "sft_val.jsonl", val)

    # GRPO prompts (no completion — model generates G samples per prompt)
    grpo_prompts = [{"prompt": r["prompt"], "reference": r["reference"]} for r in train]
    write_jsonl(PROCESSED_DIR / "grpo_prompts.jsonl", grpo_prompts)

    # Regression prompts for agentic eval
    write_jsonl(PROCESSED_DIR / "regression_prompts.jsonl", regression)

    # Factual corpus: deduped ground-truth answers indexed for factual reward retrieval
    seen = set()
    corpus = []
    for r in train + val:
        ref = r["reference"]
        if ref and ref not in seen:
            seen.add(ref)
            corpus.append({"text": ref, "source": "fingpt-fiqa_qa"})
    write_jsonl(PROCESSED_DIR / "factual_corpus.jsonl", corpus)
    print(f"[data] factual corpus size: {len(corpus)}")

    print(f"[data] done — outputs in {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()
