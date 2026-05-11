"""
Automated prompt regression testing.

Runs a fixed held-out prompt suite against a candidate model and a baseline
model, compares per-prompt scores, and flags regressions where the candidate
underperforms the baseline by more than a configurable threshold.

This catches the silent degradation case where a new GRPO checkpoint improves
on aggregate metrics but breaks specific behaviors that worked before.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class RegressionResult:
    prompt: str
    reference: str
    baseline_score: float
    candidate_score: float
    delta: float
    regressed: bool


class RegressionRunner:
    def __init__(
        self,
        prompt_suite_path: str = "data/processed/regression_prompts.jsonl",
        failure_threshold: float = 0.05,
        report_path: Optional[str] = None,
    ):
        self.prompts = self._load_prompts(prompt_suite_path)
        self.threshold = failure_threshold
        self.report_path = Path(report_path) if report_path else None
        if self.report_path:
            self.report_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_prompts(path: str) -> List[Dict[str, str]]:
        out = []
        with open(path, "r") as f:
            for line in f:
                out.append(json.loads(line))
        return out

    def run(
        self,
        baseline_generator: Callable[[str], str],
        candidate_generator: Callable[[str], str],
        scorer: Callable[[str, str, str], float],
    ) -> Dict[str, Any]:
        """
        Args:
            baseline_generator:  prompt -> response from baseline model (e.g. SFT)
            candidate_generator: prompt -> response from candidate (e.g. GRPO)
            scorer:              (prompt, response, reference) -> scalar in [0, 5]
        """
        results: List[RegressionResult] = []

        for item in self.prompts:
            prompt = item["prompt"]
            reference = item["reference"]

            b_resp = baseline_generator(prompt)
            c_resp = candidate_generator(prompt)

            b_score = scorer(prompt, b_resp, reference)
            c_score = scorer(prompt, c_resp, reference)
            delta = c_score - b_score
            regressed = (delta < -self.threshold * 5.0)  # threshold on 0-5 scale

            results.append(RegressionResult(
                prompt=prompt[:500],
                reference=reference[:500],
                baseline_score=b_score,
                candidate_score=c_score,
                delta=delta,
                regressed=regressed,
            ))

        report = self._summarize(results)
        if self.report_path:
            with open(self.report_path, "w") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
        return report

    @staticmethod
    def _summarize(results: List[RegressionResult]) -> Dict[str, Any]:
        n = len(results)
        if n == 0:
            return {"n": 0}
        regressed = [r for r in results if r.regressed]
        b_mean = sum(r.baseline_score for r in results) / n
        c_mean = sum(r.candidate_score for r in results) / n
        return {
            "n": n,
            "baseline_mean": b_mean,
            "candidate_mean": c_mean,
            "mean_delta": c_mean - b_mean,
            "n_regressed": len(regressed),
            "regression_rate": len(regressed) / n,
            "regressed_examples": [
                {
                    "prompt": r.prompt[:300],
                    "baseline": r.baseline_score,
                    "candidate": r.candidate_score,
                    "delta": r.delta,
                }
                for r in regressed[:25]
            ],
        }
