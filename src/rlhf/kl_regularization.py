"""
KL divergence regularization against a frozen reference policy.

GRPO already uses a per-token KL penalty term added to the loss. This
module provides the estimator choice (k1/k2/k3 from Schulman's blog)
plus utilities for logging and analyzing KL across training.

The KL term keeps the policy from drifting too far from the SFT-tuned
reference model, which:
  1. Preserves general capabilities learned during SFT
  2. Prevents reward hacking (collapse to high-reward but degenerate outputs)
  3. Stabilizes training without a learned reward model
"""

from typing import Literal

import torch


KLEstimator = Literal["k1", "k2", "k3"]


def kl_per_token(
    policy_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    estimator: KLEstimator = "k3",
) -> torch.Tensor:
    """
    Per-token KL divergence estimator KL(policy || reference).

    Estimators (from http://joschu.net/blog/kl-approx.html):
        k1: log(p/q)               — unbiased, high variance, can be negative
        k2: 0.5 * (log(p/q))^2     — biased, always positive
        k3: (q/p - 1) - log(q/p)   — unbiased, low variance, always positive  ← default

    Args:
        policy_logprobs:    (B, T) log-probs from current policy
        reference_logprobs: (B, T) log-probs from frozen reference
        estimator:          which approximation to use

    Returns:
        (B, T) per-token KL values
    """
    log_ratio = policy_logprobs - reference_logprobs  # log(p/q)

    if estimator == "k1":
        return log_ratio
    if estimator == "k2":
        return 0.5 * log_ratio.pow(2)
    if estimator == "k3":
        # (q/p - 1) - log(q/p) = exp(-log_ratio) - 1 + log_ratio
        return torch.exp(-log_ratio) - 1.0 + log_ratio
    raise ValueError(f"unknown KL estimator: {estimator}")


def masked_kl_mean(
    kl_tokens: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Mean KL over valid (non-pad) completion tokens."""
    masked = kl_tokens * mask
    denom = mask.sum().clamp_min(1.0)
    return masked.sum() / denom


def kl_penalty_loss(
    policy_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
    estimator: KLEstimator = "k3",
) -> torch.Tensor:
    """
    Scaled KL penalty term added to the GRPO objective.

        L_kl = beta * E_t [ KL(pi_theta(.|s_t) || pi_ref(.|s_t)) ]

    Returns a scalar loss contribution.
    """
    kl = kl_per_token(policy_logprobs, reference_logprobs, estimator=estimator)
    return beta * masked_kl_mean(kl, mask)


@torch.no_grad()
def diagnostic_kl(
    policy_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    mask: torch.Tensor,
) -> dict:
    """All three estimators reported side-by-side for logging dashboards."""
    return {
        "kl/k1": masked_kl_mean(
            kl_per_token(policy_logprobs, reference_logprobs, "k1"), mask
        ).item(),
        "kl/k2": masked_kl_mean(
            kl_per_token(policy_logprobs, reference_logprobs, "k2"), mask
        ).item(),
        "kl/k3": masked_kl_mean(
            kl_per_token(policy_logprobs, reference_logprobs, "k3"), mask
        ).item(),
    }
