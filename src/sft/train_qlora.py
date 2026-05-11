"""
QLoRA Supervised Fine-Tuning on Mistral-7B-Instruct-v0.2.

Run:
    python -m src.sft.train_qlora --config configs/sft_config.yaml

Hardware: NVIDIA A100 80GB. Uses 4-bit NF4 quantization (bitsandbytes) with
LoRA adapters on all attention + MLP projections.
"""

import argparse
import os
from pathlib import Path

import yaml
from datasets import load_dataset
from transformers import (
    TrainingArguments,
    Trainer,
    set_seed,
)

from src.sft.model_loader import load_model_and_tokenizer
from src.sft.data_collator import InstructionDataCollator
from src.utils.logging import setup_logging, init_wandb
from src.utils.seed import set_global_seed


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sft_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging("sft")
    set_global_seed(cfg["training"]["seed"])
    set_seed(cfg["training"]["seed"])

    logger.info(f"loading data from data/processed/sft_*.jsonl")
    train_ds = load_dataset(
        "json",
        data_files="data/processed/sft_train.jsonl",
        split="train",
    )
    val_ds = load_dataset(
        "json",
        data_files="data/processed/sft_val.jsonl",
        split="train",
    )
    logger.info(f"train={len(train_ds)}  val={len(val_ds)}")

    logger.info("loading Mistral-7B with 4-bit quantization + LoRA")
    model, tokenizer = load_model_and_tokenizer(cfg)

    collator = InstructionDataCollator(
        tokenizer=tokenizer,
        max_seq_length=cfg["data"]["max_seq_length"],
    )

    init_wandb(cfg, run_kind="sft")

    t = cfg["training"]
    training_args = TrainingArguments(
        output_dir=t["output_dir"],
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler_type"],
        warmup_ratio=t["warmup_ratio"],
        weight_decay=t["weight_decay"],
        optim=t["optim"],
        max_grad_norm=t["max_grad_norm"],
        bf16=t["bf16"],
        gradient_checkpointing=t["gradient_checkpointing"],
        logging_steps=t["logging_steps"],
        eval_steps=t["eval_steps"],
        save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"],
        evaluation_strategy=t["evaluation_strategy"],
        report_to=t["report_to"],
        seed=t["seed"],
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    logger.info("starting QLoRA SFT")
    trainer.train()

    final_dir = Path(t["output_dir"]) / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info(f"saved final adapter to {final_dir}")


if __name__ == "__main__":
    main()
