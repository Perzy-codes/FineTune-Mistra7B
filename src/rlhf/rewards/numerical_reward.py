"""
Numerical-accuracy reward.

Extracts numbers from the model output and compares them against the
reference answer's numbers. Uses graded partial credit based on relative
error, making the reward signal smoother than a hard 0/1 match.

Verifiable: extraction + comparison are deterministic. No judge required.
"""

import math
import re
from typing import List, Optional

DEFAULT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def extract_numbers(text: str, pattern: re.Pattern = DEFAULT_PATTERN) -> List[float]:
    """Pull all numeric tokens from a string as floats."""
    out = []
    for m in pattern.findall(text):
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def graded_score(pred: float, ref: float, rel_tol: float, abs_tol: float) -> float:
    """
    Smooth partial-credit score for a single number pair.
    Returns 1.0 if within tolerance, decays smoothly with relative error otherwise.
    """
    abs_err = abs(pred - ref)
    if abs_err <= abs_tol:
        return 1.0
    denom = max(abs(ref), 1e-9)
    rel_err = abs_err / denom
    if rel_err <= rel_tol:
        return 1.0
    # Smooth decay: reward drops to ~0 at 10x tolerance
    decay = math.exp(-rel_err / (rel_tol * 5.0))
    return float(max(0.0, decay))


def numerical_reward(
    completion: str,
    reference: str,
    relative_tolerance: float = 0.01,
    absolute_tolerance: float = 1e-4,
    extract_pattern: Optional[str] = None,
    partial_credit: bool = True,
    **_: dict,
) -> float:
    """
    Args:
        completion: model output text
        reference: ground-truth answer text
        relative_tolerance: relative error treated as "correct"
        absolute_tolerance: absolute error treated as "correct"
        extract_pattern: optional regex override for number extraction
        partial_credit: if True use smooth decay, else hard 0/1

    Returns:
        scalar reward in [0.0, 1.0]
    """
    pattern = re.compile(extract_pattern) if extract_pattern else DEFAULT_PATTERN
    pred_nums = extract_numbers(completion, pattern)
    ref_nums = extract_numbers(reference, pattern)

    if not ref_nums:
        # Reference contains no numbers — this reward doesn't apply, return neutral.
        return 0.5
    if not pred_nums:
        return 0.0

    # Greedy match: each reference number gets its best-matching prediction
    scores = []
    used = set()
    for r in ref_nums:
        best, best_idx = 0.0, -1
        for i, p in enumerate(pred_nums):
            if i in used:
                continue
            s = graded_score(p, r, relative_tolerance, absolute_tolerance) if partial_credit \
                else (1.0 if abs(p - r) <= max(absolute_tolerance, relative_tolerance * max(abs(r), 1e-9)) else 0.0)
            if s > best:
                best, best_idx = s, i
        if best_idx >= 0:
            used.add(best_idx)
        scores.append(best)

    return float(sum(scores) / len(scores))


def batch_numerical_reward(
    completions: List[str],
    references: List[str],
    **kwargs,
) -> List[float]:
    return [numerical_reward(c, r, **kwargs) for c, r in zip(completions, references)]
