"""
Merge the GRPO-trained LoRA adapter back into the base Mistral-7B weights
to produce a self-contained checkpoint for downstream inference.
"""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_adapter(
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
    adapter_path: str = "checkpoints/grpo/final",
    output_path: str = "merged_model/mistral7b-grpo-merged",
    torch_dtype: str = "bfloat16",
) -> Path:
    print(f"[merge] loading base: {base_model}")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=getattr(torch, torch_dtype),
        device_map="auto",
    )
    print(f"[merge] applying adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base, adapter_path)

    print("[merge] merging weights")
    merged = model.merge_and_unload()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[merge] saving merged model to {out}")
    merged.save_pretrained(out, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.save_pretrained(out)

    print("[merge] done")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--adapter_path", default="checkpoints/grpo/final")
    parser.add_argument("--output_path", default="merged_model/mistral7b-grpo-merged")
    parser.add_argument("--torch_dtype", default="bfloat16")
    args = parser.parse_args()
    merge_adapter(**vars(args))


if __name__ == "__main__":
    main()
