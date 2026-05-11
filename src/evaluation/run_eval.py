"""
End-to-end evaluation driver.

Pipeline:
    1. Load eval prompts (regression suite)
    2. Generate responses with the GRPO-aligned candidate model
    3. Run the agentic evaluator: format check -> calculator -> retriever -> judge
    4. Compute aggregate metrics (task accuracy, judge mean, format/numerical rates)
    5. Run regression suite vs. SFT baseline
    6. Write metrics.json + agent traces + regression report

Run:
    python -m src.evaluation.run_eval --config configs/eval_config.yaml
"""

import argparse
import json
from pathlib import Path
from typing import Callable, List

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.evaluation.agentic_evaluator import AgenticEvaluator
from src.evaluation.judge import LLMJudge
from src.evaluation.metrics import EvalMetrics
from src.evaluation.regression import RegressionRunner
from src.utils.logging import setup_logging


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_generator(
    base_model: str,
    adapter_path: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Callable[[str], str]:
    """Return a (prompt -> response) callable for the given checkpoint."""
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    if Path(adapter_path).exists():
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    def generate(prompt: str) -> str:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
            )
        response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return response

    return generate


def load_prompts(path: str) -> List[dict]:
    items = []
    with open(path, "r") as f:
        for line in f:
            items.append(json.loads(line))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/eval_config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logging("eval")

    logger.info("building candidate generator (GRPO-aligned)")
    candidate_gen = build_generator(
        base_model=cfg["evaluator"]["base_model"],
        adapter_path=cfg["evaluator"]["model_path"],
        max_new_tokens=cfg["evaluator"]["max_new_tokens"],
        temperature=cfg["evaluator"]["temperature"],
        top_p=cfg["evaluator"]["top_p"],
    )

    logger.info("initializing LLM-as-judge")
    judge = LLMJudge(**cfg["judge"])

    logger.info("initializing agentic evaluator")
    evaluator = AgenticEvaluator(
        judge=judge,
        max_steps=cfg["agent"]["max_steps"],
        tool_call_timeout_s=cfg["agent"]["tool_call_timeout_s"],
        trace_log_path=cfg["agent"]["trace_log_path"],
    )

    # ---- main eval loop ----
    logger.info("running agentic evaluation on regression prompt suite")
    prompts = load_prompts(cfg["regression"]["prompt_suite_path"])
    items = []
    for p in prompts:
        resp = candidate_gen(p["prompt"])
        items.append({
            "prompt": p["prompt"],
            "response": resp,
            "reference": p["reference"],
            "question": p.get("question"),
        })
    traces = evaluator.evaluate_batch(items)

    # ---- aggregate metrics ----
    weights = {
        "task_accuracy": cfg["metrics"]["task_accuracy"]["weight"],
        "judge_score": cfg["metrics"]["judge_score"]["weight"],
        "format_compliance": cfg["metrics"]["format_compliance"]["weight"],
        "numerical_match": cfg["metrics"]["numerical_match"]["weight"],
    }
    metrics = EvalMetrics.from_traces(traces, weights=weights)
    metrics.save(cfg["output"]["metrics_json"])
    logger.info(f"metrics: {metrics.to_dict()}")

    # ---- regression vs SFT baseline ----
    logger.info("building baseline generator (SFT)")
    baseline_gen = build_generator(
        base_model=cfg["evaluator"]["base_model"],
        adapter_path=cfg["regression"]["baseline_model_path"],
        max_new_tokens=cfg["evaluator"]["max_new_tokens"],
        temperature=cfg["evaluator"]["temperature"],
        top_p=cfg["evaluator"]["top_p"],
    )

    def quick_scorer(prompt: str, response: str, reference: str) -> float:
        return judge.score(question=prompt, reference=reference, response=response).get("weighted_score", 0.0)

    regression = RegressionRunner(
        prompt_suite_path=cfg["regression"]["prompt_suite_path"],
        failure_threshold=cfg["regression"]["failure_threshold"],
        report_path=cfg["regression"]["report_path"],
    )
    report = regression.run(baseline_gen, candidate_gen, quick_scorer)
    logger.info(f"regression summary: n_regressed={report.get('n_regressed')}/{report.get('n')}")

    logger.info(f"done — metrics at {cfg['output']['metrics_json']}")


if __name__ == "__main__":
    main()
