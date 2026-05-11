"""
4-bit quantization + LoRA adapter setup for Mistral-7B.

Hardware target: NVIDIA A100 80GB (CUDA + bitsandbytes).
"""

from typing import Tuple

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)


def build_bnb_config(cfg: dict) -> BitsAndBytesConfig:
    q = cfg["quantization"]
    return BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
    )


def build_lora_config(cfg: dict) -> LoraConfig:
    l = cfg["lora"]
    return LoraConfig(
        r=l["r"],
        lora_alpha=l["lora_alpha"],
        lora_dropout=l["lora_dropout"],
        bias=l["bias"],
        task_type=l["task_type"],
        target_modules=l["target_modules"],
    )


def load_model_and_tokenizer(
    cfg: dict,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load Mistral-7B in 4-bit with LoRA adapters attached."""
    model_cfg = cfg["model"]
    bnb_config = build_bnb_config(cfg)

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base_model"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=getattr(torch, model_cfg["torch_dtype"]),
        attn_implementation=model_cfg.get("attn_implementation", "eager"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    # Prepare for k-bit training (cast layer norms to fp32, enable grad on input)
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=cfg["training"].get("gradient_checkpointing", True),
    )

    lora_config = build_lora_config(cfg)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer
