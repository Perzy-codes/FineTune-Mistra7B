"""
Composite reward: weighted aggregation of verifiable reward functions.

This is the actual reward callable handed to GRPOTrainer. Each component
is computed independently and combined via the configured aggregation rule.
"""

from typing import Dict, List, Optional

import yaml

from src.rlhf.rewards.format_reward import batch_format_reward
from src.rlhf.rewards.numerical_reward import batch_numerical_reward
from src.rlhf.rewards.factual_reward import FactualReward


class CompositeReward:
    def __init__(self, config_path: str = "configs/reward_config.yaml"):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.weights = self.cfg["weights"]
        self.format_cfg = self.cfg["format"]
        self.numerical_cfg = self.cfg["numerical"]
        self.agg_cfg = self.cfg["aggregation"]

        fcfg = self.cfg["factual"]
        self.factual = FactualReward(
            embedding_model=fcfg["embedding_model"],
            evidence_corpus=fcfg["evidence_corpus"],
            retrieval_top_k=fcfg["retrieval_top_k"],
            similarity_threshold=fcfg["similarity_threshold"],
        )

    def __call__(
        self,
        completions: List[str],
        references: Optional[List[str]] = None,
        **_: dict,
    ) -> List[float]:
        """
        TRL's GRPOTrainer reward signature: callable(completions, **kwargs) -> List[float].
        We accept references via kwargs (passed through dataset columns).
        """
        refs = references if references else [""] * len(completions)

        fmt = batch_format_reward(
            completions,
            required_sections=self.format_cfg["required_sections"],
            schema_strict=self.format_cfg["schema_strict"],
            penalize_extra_keys=self.format_cfg["penalize_extra_keys"],
        )
        num = batch_numerical_reward(
            completions,
            refs,
            relative_tolerance=self.numerical_cfg["relative_tolerance"],
            absolute_tolerance=self.numerical_cfg["absolute_tolerance"],
            extract_pattern=self.numerical_cfg["extract_pattern"],
            partial_credit=self.numerical_cfg["partial_credit"],
        )
        fact = self.factual.batch_score(completions, refs)

        return self.aggregate(fmt, num, fact)

    def aggregate(
        self,
        fmt: List[float],
        num: List[float],
        fact: List[float],
    ) -> List[float]:
        method = self.agg_cfg["method"]
        clip_lo = self.agg_cfg["clip_min"]
        clip_hi = self.agg_cfg["clip_max"]
        w = self.weights

        rewards = []
        for f_, n_, fa_ in zip(fmt, num, fact):
            if method == "weighted_sum":
                r = w["format"] * f_ + w["numerical"] * n_ + w["factual"] * fa_
            elif method == "weighted_mean":
                total_w = w["format"] + w["numerical"] + w["factual"]
                r = (w["format"] * f_ + w["numerical"] * n_ + w["factual"] * fa_) / total_w
            elif method == "min":
                r = min(f_, n_, fa_)
            elif method == "product":
                r = f_ * n_ * fa_
            else:
                raise ValueError(f"unknown aggregation method: {method}")
            rewards.append(max(clip_lo, min(clip_hi, r)))

        if self.agg_cfg["normalize_per_batch"] and len(rewards) > 1:
            mean_r = sum(rewards) / len(rewards)
            std_r = (sum((x - mean_r) ** 2 for x in rewards) / len(rewards)) ** 0.5 + 1e-8
            rewards = [(x - mean_r) / std_r for x in rewards]

        return rewards

    def per_component(
        self,
        completions: List[str],
        references: Optional[List[str]] = None,
    ) -> Dict[str, List[float]]:
        """Useful for logging individual reward components during training."""
        refs = references if references else [""] * len(completions)
        return {
            "format": batch_format_reward(
                completions,
                required_sections=self.format_cfg["required_sections"],
                schema_strict=self.format_cfg["schema_strict"],
                penalize_extra_keys=self.format_cfg["penalize_extra_keys"],
            ),
            "numerical": batch_numerical_reward(
                completions,
                refs,
                relative_tolerance=self.numerical_cfg["relative_tolerance"],
                absolute_tolerance=self.numerical_cfg["absolute_tolerance"],
                extract_pattern=self.numerical_cfg["extract_pattern"],
                partial_credit=self.numerical_cfg["partial_credit"],
            ),
            "factual": self.factual.batch_score(completions, refs),
        }
