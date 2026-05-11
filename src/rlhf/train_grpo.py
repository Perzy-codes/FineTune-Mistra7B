"""
GRPO RLHF training on Mistral-7B (post-SFT).

Uses HuggingFace TRL's GRPOTrainer with:
    - Composite verifiable reward (format + numerical + factual)
    - KL divergence regularization against the frozen SFT reference policy
    - Group size G generations per prompt (group-relative advantage estimation)

Run:
    python -m src.rlhf.train_grpo --config configs/grpo_config.yaml

Hardware: NVIDIA A100 80GB.
"""

import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, AutoModelForCausalLM, set_seed
from trl import GRPOConfig, GRPOTrainer

from src.rlhf.rewards import CompositeReward
from src.utils.logging import setup_logging, init_wandb
from src.utils.seed import set_global_seed


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_bnb(cfg: dict) -> BitsAndBytesConfig:
    q = cfg["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
    )


def build_lora(cfg: dict) -> LoraConfig:
    l = cfg["lora"]
    return LoraConfig(
        r=l["r"],
        lora_alpha=l["lora_alpha"],
        lora_dropout=l["lora_dropout"],
        bias=l["bias"],
        task_type=l["task_type"],
        target_modules=l["target_modules"],
    )


def load_policy_with_sft_adapter(cfg: dict):
    """Load base model + merge SFT LoRA adapter as the starting policy."""
    bnb = build_bnb(cfg)
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["base_model"],
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=getattr(torch, cfg["model"]["torch_dtype"]),
        attn_implementation=cfg["model"].get("attn_implementation", "eager"),
    )
    base.config.use_cache = False

    sft_ckpt = cfg["model"]["sft_checkpoint"]
    if Path(sft_ckpt).exists():
        policy = PeftModel.from_pretrained(base, sft_ckpt, is_trainable=True)
        print(f"[grpo] loaded SFT adapter from {sft_ckpt}")
    else:
        print(f"[grpo] WARN: no SFT adapter at {sft_ckpt}, starting from base")
        policy = base
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/grpo_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging("grpo")
    set_global_seed(cfg["training"]["seed"])
    set_seed(cfg["training"]["seed"])

    # Prompts only — GRPO generates G completions per prompt online
    logger.info("loading GRPO prompts")
    ds = load_dataset(
        "json",
        data_files="data/processed/grpo_prompts.jsonl",
        split="train",
    )
    ds = ds.rename_columns({"prompt": "prompt", "reference": "references"})

    logger.info("loading Mistral-7B + SFT adapter as policy")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["base_model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # left-pad for generation

    policy = load_policy_with_sft_adapter(cfg)

    logger.info("initializing composite verifiable reward")
    reward_fn = CompositeReward(cfg["reward"]["config_path"])

    init_wandb(cfg, run_kind="grpo")

    g = cfg["grpo"]
    t = cfg["training"]
    grpo_config = GRPOConfig(
        output_dir=t["output_dir"],
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=g["learning_rate"],
        lr_scheduler_type=g["lr_scheduler_type"],
        warmup_ratio=g["warmup_ratio"],
        weight_decay=g["weight_decay"],
        max_grad_norm=g["max_grad_norm"],
        optim=g["optim"],
        bf16=t["bf16"],
        gradient_checkpointing=t["gradient_checkpointing"],
        logging_steps=t["logging_steps"],
        save_steps=t["save_steps"],
        save_total_limit=t["save_total_limit"],
        report_to=t["report_to"],
        seed=t["seed"],
        # GRPO specifics
        num_generations=g["num_generations"],
        temperature=g["temperature"],
        max_prompt_length=g["max_prompt_length"],
        max_completion_length=g["max_completion_length"],
        # KL regularization vs frozen reference (SFT) policy
        beta=g["beta"],
        remove_unused_columns=False,
    )

    trainer = GRPOTrainer(
        model=policy,
        args=grpo_config,
        train_dataset=ds,
        reward_funcs=reward_fn,
        tokenizer=tokenizer,
        peft_config=build_lora(cfg),
    )

    logger.info(f"starting GRPO  |  group_size={g['num_generations']}  beta={g['beta']}  estimator={g['kl_estimator']}")
    trainer.train()

    final = Path(t["output_dir"]) / "final"
    final.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(final)
    tokenizer.save_pretrained(final)
    logger.info(f"saved GRPO-aligned policy to {final}")


if __name__ == "__main__":
    main()
