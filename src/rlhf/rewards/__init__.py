"""
Verifiable reward functions for GRPO.

Each reward is deterministically computable from the model output
(no learned reward model), keeping the training signal grounded
and fully auditable.
"""

from src.rlhf.rewards.format_reward import format_reward
from src.rlhf.rewards.numerical_reward import numerical_reward
from src.rlhf.rewards.factual_reward import FactualReward
from src.rlhf.rewards.composite import CompositeReward

__all__ = [
    "format_reward",
    "numerical_reward",
    "FactualReward",
    "CompositeReward",
]
