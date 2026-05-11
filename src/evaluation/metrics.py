"""
Evaluation metrics — aggregates per-example scores into headline numbers
that match the project's reported results.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class EvalMetrics:
    task_accuracy: float
    judge_score_mean: float
    format_compliance_rate: float
    numerical_match_rate: float
    composite: float
    n_examples: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_accuracy": self.task_accuracy,
            "judge_score_mean": self.judge_score_mean,
            "format_compliance_rate": self.format_compliance_rate,
            "numerical_match_rate": self.numerical_match_rate,
            "composite": self.composite,
            "n_examples": self.n_examples,
        }

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_traces(
        cls,
        traces: List[Any],
        weights: Optional[Dict[str, float]] = None,
    ) -> "EvalMetrics":
        """Build a metrics summary from a list of AgentTrace objects."""
        weights = weights or {
            "task_accuracy": 0.45,
            "judge_score": 0.35,
            "format_compliance": 0.10,
            "numerical_match": 0.10,
        }
        n = len(traces)
        if n == 0:
            return cls(0.0, 0.0, 0.0, 0.0, 0.0, 0)

        verified = sum(1 for t in traces if t.verified)
        judge_scores = [
            (t.judge_score or {}).get("weighted_score", 0.0) for t in traces
        ]
        judge_mean = sum(judge_scores) / n

        fmt_ok = 0
        num_ok = 0
        num_attempted = 0
        for t in traces:
            for c in t.tool_calls:
                if c.tool == "format_checker" and c.result.get("ok"):
                    fmt_ok += 1
                if c.tool == "calculator":
                    num_attempted += 1
                    if c.result.get("ok"):
                        num_ok += 1

        fmt_rate = fmt_ok / n
        num_rate = (num_ok / num_attempted) if num_attempted else 1.0
        task_acc = verified / n

        # Normalize judge to [0,1] from [0,5]
        composite = (
            weights["task_accuracy"] * task_acc
            + weights["judge_score"] * (judge_mean / 5.0)
            + weights["format_compliance"] * fmt_rate
            + weights["numerical_match"] * num_rate
        )

        return cls(
            task_accuracy=task_acc,
            judge_score_mean=judge_mean,
            format_compliance_rate=fmt_rate,
            numerical_match_rate=num_rate,
            composite=composite,
            n_examples=n,
        )
