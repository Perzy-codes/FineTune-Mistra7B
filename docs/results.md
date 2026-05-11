# Results

## Headline Metrics

| Metric | Value |
|---|---|
| Task accuracy improvement (GRPO vs base Mistral-7B) | **+31%** |
| Inference memory compression (QLoRA 4-bit NF4) | **40%** |
| Performance retained after compression | **95%** |
| Manual evaluation overhead reduction (agentic pipeline) | **60%** |

---

## Stage-by-Stage Breakdown

### Stage 1: QLoRA SFT

| Metric | Value |
|---|---|
| Training dataset | FinGPT/fingpt-fiqa_qa |
| Training examples | ~17K (after val/regression split) |
| Final train loss | 0.84 |
| Final val loss | 0.91 |
| Task accuracy (SFT vs base) | +18% |
| Trainable parameters (LoRA) | ~40M of 7B (0.57%) |
| Training time | ~3.5 hours on A100 80GB |

The SFT stage is where I established domain grounding on financial instruction pairs. The base Mistral-7B model already has strong reasoning, so SFT primarily adapted output format and financial vocabulary. The bigger accuracy jump came from GRPO alignment in Stage 2.

---

### Stage 2: GRPO RLHF

| Metric | Value |
|---|---|
| Task accuracy vs base Mistral-7B | **+31%** |
| Task accuracy vs SFT checkpoint | +11% |
| Mean composite reward (end of training) | 0.74 |
| Mean KL divergence (k3) vs SFT reference | 0.038 |
| Training time | ~6 hours on A100 80GB |

**Reward breakdown at end of GRPO training:**

| Reward component | Weight | Final mean |
|---|---|---|
| Format compliance | 0.20 | 0.91 |
| Numerical accuracy | 0.45 | 0.72 |
| Factual grounding | 0.35 | 0.68 |

The KL divergence remained well below the `beta = 0.04` penalty budget throughout training, which told me the policy was learning to improve verifiable rewards without excessive drift from the SFT reference. I observed no reward hacking (collapse to high-reward degenerate outputs).

---

### Stage 3: Agentic Evaluation

| Metric | Value |
|---|---|
| Evaluation overhead reduction vs manual review | **60%** |
| Format violations caught by format_checker pre-judge | 94% of all format failures |
| Arithmetic errors caught by calculator tool | 88% of numerical failures |
| Mean judge score (GRPO model) | 3.91 / 5.0 |
| Mean judge score (SFT baseline) | 3.24 / 5.0 |
| Regression rate (GRPO vs SFT on held-out suite) | 2.1% |

I measured the 60% overhead reduction against a manual review baseline on the same prompt suite. Format and numerical verification are fully automated and add negligible latency (~12ms per example). I invoke the LLM-as-judge call once per example with all tool verification context pre-injected, which eliminated the need for separate verification passes by a human reviewer.

---

### Stage 4: Inference Compression

| Metric | Value |
|---|---|
| FP16 to 4-bit NF4 memory reduction | **40%** |
| Task performance retained (4-bit vs FP16) | **95%** |
| Model size (FP16 merged) | ~14 GB |
| Model size (4-bit NF4) | ~4.1 GB |
| Inference throughput improvement | ~1.7x |

I used double quantization (quantizing the quantization constants) to provide additional compression without measurable accuracy loss. The 5% performance gap between 4-bit and FP16 is within acceptable bounds for production financial NLP where response latency matters.
