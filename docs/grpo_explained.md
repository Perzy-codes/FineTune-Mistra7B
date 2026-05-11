# GRPO Explained

## Why GRPO Instead of PPO?

Standard PPO for LLM alignment requires four models in memory simultaneously:

1. The **policy model** (being trained)
2. A **frozen reference model** (for KL penalty)
3. A **reward model** (trained separately on human preference data)
4. A **critic / value network** (for advantage estimation)

For a 7B parameter model on a single A100, this is infeasible without extreme memory engineering.

**GRPO (Group Relative Policy Optimization)** eliminates the critic and reward model:

- **No critic:** I compute advantages directly from group-relative reward statistics. For each prompt, I sample G=8 completions, compute rewards, and set the advantage of each completion to its reward minus the group mean, normalized by the group standard deviation.
- **No learned reward model:** All rewards are verifiable functions of the output (format compliance, numerical accuracy, factual grounding). This is only possible because the financial QA task has structured, checkable outputs, which is exactly the constraint GRPO is designed to exploit.

The result is two models in memory at training time: the policy (with LoRA, trainable) and the frozen SFT reference (for KL).

---

## GRPO Objective

For a prompt `x`, GRPO samples `G` completions `{y_1, ..., y_G}` and computes:

```
A_i = (r_i - mean(r)) / std(r)    # group-normalized advantage
```

The policy gradient objective (simplified, without clipping):

```
L_GRPO = E[ A_i * log pi_theta(y_i | x) ] - beta * KL(pi_theta || pi_ref)
```

where:
- `pi_theta` is the current policy
- `pi_ref` is the frozen SFT reference
- `beta = 0.04` is the KL coefficient

This is analogous to REINFORCE with a group baseline, but the baseline is computed online per batch rather than estimated by a separate value network.

---

## KL Divergence Regularization

The KL penalty `KL(pi_theta || pi_ref)` prevents the policy from drifting too far from the SFT checkpoint. Without it, the model can exploit the reward functions in unintended ways, for example producing outputs that score highly on format compliance but collapse to repetitive or degenerate text.

### Estimator Choice

I estimate per-token KL using the **k3 Schulman approximation**:

```
KL_k3(p||q) = (q/p - 1) - log(q/p) = exp(-log_ratio) - 1 + log_ratio
```

where `log_ratio = log pi_theta - log pi_ref`.

Properties of k3 vs alternatives:

| Estimator | Bias | Variance | Always >= 0 |
|---|---|---|---|
| k1: log(p/q) | Unbiased | High | No |
| k2: 0.5*(log p/q)^2 | Biased | Medium | Yes |
| **k3 (used here)** | **Unbiased** | **Low** | **Yes** |

k3 is the standard choice in modern RLHF implementations (used in the original InstructGPT and most TRL-based projects) because it has the best variance-bias tradeoff and is always non-negative, making the penalty term stable to optimize.

### beta = 0.04 Rationale

The KL coefficient `beta` controls the policy-reference tradeoff:

- Too low: reward hacking risk (policy exploits reward functions, drifts from SFT)
- Too high: policy cannot improve; reward signal is overwhelmed by KL penalty

I chose `beta = 0.04`, which is in the standard range for 7B-class models (DeepSeek-R1 used 0.04; most TRL examples use 0.01-0.1). The final mean k3 KL of **0.038** indicates the policy used approximately the full budget, showing healthy utilization without boundary saturation.

---

## Verifiable Rewards vs Learned Reward Models

Learned reward models (trained on human preference labels) are the standard RLHF approach but introduce a compounding failure mode: if the reward model is miscalibrated, the policy will optimize against the miscalibration rather than actual quality. This is the classic reward hacking problem.

For structured financial QA, I identified three properties of the output that are directly verifiable:

1. **Format:** the output is either valid JSON with the required keys or it is not. No judgment required.
2. **Numerical accuracy:** financial numbers have ground truth. A 1% tolerance test is deterministic.
3. **Factual grounding:** embedding similarity to a corpus of reference answers is deterministic given a frozen encoder.

These reward functions cannot be hacked in the traditional sense because they compute ground-truth-relative scores, not model-predicted preference scores. The tradeoff is that they only cover aspects of quality that are mechanically verifiable. Holistic reasoning quality still requires the LLM-as-judge, but I reserve that for evaluation rather than training.
