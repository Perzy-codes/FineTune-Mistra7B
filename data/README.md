# Data

## Source

This project fine-tunes Mistral-7B on the [FinGPT](https://huggingface.co/FinGPT) family of financial instruction datasets, primarily:

- `FinGPT/fingpt-fiqa_qa` — Financial QA pairs from the FiQA benchmark
- `FinGPT/fingpt-finred` — Financial relation extraction
- `FinGPT/fingpt-headline` — News headline classification

These provide instruction-response pairs grounded in real financial domain language, which is what makes the verifiable rewards (numerical, factual) meaningful in the downstream GRPO stage.

## Pipeline

```
raw HF dataset
    │
    ▼
prepare_dataset.py   ──►   prompt formatting + train/val split
    │
    ▼
data/processed/
    ├── sft_train.jsonl
    ├── sft_val.jsonl
    ├── grpo_prompts.jsonl          (prompts only, no responses)
    ├── regression_prompts.jsonl    (held-out for eval pipeline)
    └── factual_corpus.jsonl        (retrieval corpus for verifiable factual reward)
```

## Usage

```bash
python data/prepare_dataset.py --config configs/sft_config.yaml
```

This pulls the dataset from HuggingFace, applies the instruction prompt template at `data/prompts/sft_template.txt`, performs a stratified train/val split, and writes JSONL files into `data/processed/`.

## Notes

- All processed files are gitignored. Re-run `prepare_dataset.py` to regenerate.
- The factual corpus is built from the QA ground-truth answers, indexed by embeddings at runtime by `src/rlhf/rewards/factual_reward.py`.
- Regression prompts are a fixed held-out slice (seed=42) used by the agentic eval pipeline for drift detection.
