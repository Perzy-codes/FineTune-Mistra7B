"""
Post-training quantization (PTQ) for inference compression.

Quantizes the merged FP16 model to INT4 (NF4) for a ~40% reduction in
memory footprint and faster inference, while retaining ~95% of task
performance as measured by the agentic eval pipeline.

Two backends supported:
    1. bitsandbytes 4-bit (NF4) — runtime quantization on load
    2. AWQ (Activation-aware Weight Quantization) — exported quantized weights

Choose AWQ for production export, bitsandbytes for quick iteration.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def quantize_bnb_nf4(
    merged_path: str,
    output_path: str,
    compute_dtype: str = "bfloat16",
) -> dict:
    """Reload the merged model with 4-bit NF4 quantization and save the config."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=getattr(torch, compute_dtype),
        bnb_4bit_use_double_quant=True,
    )

    print(f"[quant] loading merged model from {merged_path} in 4-bit NF4")
    model = AutoModelForCausalLM.from_pretrained(
        merged_path,
        quantization_config=bnb_config,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(merged_path)

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    # Persist config so the model reloads in 4-bit automatically
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)

    info = {
        "backend": "bitsandbytes",
        "quantization": "nf4",
        "compute_dtype": compute_dtype,
        "double_quant": True,
        "source_checkpoint": merged_path,
    }
    with open(out / "quantization_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[quant] saved 4-bit quantized model to {out}")
    return info


def quantize_awq(
    merged_path: str,
    output_path: str,
    calib_dataset_path: str = "data/processed/sft_val.jsonl",
    bits: int = 4,
    group_size: int = 128,
) -> dict:
    """Export-grade AWQ quantization with calibration."""
    try:
        from awq import AutoAWQForCausalLM
    except ImportError as e:
        raise ImportError(
            "AWQ backend requires `autoawq`. Install via `pip install autoawq`."
        ) from e

    print(f"[quant-awq] loading {merged_path}")
    model = AutoAWQForCausalLM.from_pretrained(merged_path, safetensors=True)
    tokenizer = AutoTokenizer.from_pretrained(merged_path)

    # Calibration set
    calib = []
    with open(calib_dataset_path, "r") as f:
        for i, line in enumerate(f):
            if i >= 256:
                break
            calib.append(json.loads(line)["prompt"])

    quant_config = {
        "zero_point": True,
        "q_group_size": group_size,
        "w_bit": bits,
        "version": "GEMM",
    }
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib)

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_quantized(out)
    tokenizer.save_pretrained(out)

    info = {
        "backend": "awq",
        "bits": bits,
        "group_size": group_size,
        "source_checkpoint": merged_path,
    }
    with open(out / "quantization_info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"[quant-awq] saved AWQ model to {out}")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merged_path", default="merged_model/mistral7b-grpo-merged")
    parser.add_argument("--output_path", default="merged_model/mistral7b-grpo-4bit")
    parser.add_argument("--backend", choices=["bnb", "awq"], default="bnb")
    parser.add_argument("--compute_dtype", default="bfloat16")
    parser.add_argument("--awq_bits", type=int, default=4)
    parser.add_argument("--awq_group_size", type=int, default=128)
    args = parser.parse_args()

    if args.backend == "bnb":
        quantize_bnb_nf4(
            merged_path=args.merged_path,
            output_path=args.output_path,
            compute_dtype=args.compute_dtype,
        )
    else:
        quantize_awq(
            merged_path=args.merged_path,
            output_path=args.output_path,
            bits=args.awq_bits,
            group_size=args.awq_group_size,
        )


if __name__ == "__main__":
    main()
