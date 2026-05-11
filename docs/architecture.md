# Architecture

## End-to-End Pipeline

```
+----------------------------------------------------------------------+
|                        DATA PREPARATION                              |
|                                                                      |
|  FinGPT/fingpt-fiqa_qa (HuggingFace)                                |
|         |                                                            |
|         v                                                            |
|  prepare_dataset.py                                                  |
|    |- sft_train.jsonl        (instruction prompt + completion)       |
|    |- sft_val.jsonl                                                  |
|    |- grpo_prompts.jsonl     (prompt only - GRPO generates online)   |
|    |- regression_prompts.jsonl  (fixed held-out eval suite)          |
|    +- factual_corpus.jsonl   (evidence for factual reward/retriever) |
+----------------------------------------------------------------------+
                              |
                              v
+----------------------------------------------------------------------+
|                    STAGE 1: QLoRA SFT                                |
|                                                                      |
|  Mistral-7B-Instruct-v0.2 (frozen base)                             |
|         +                                                            |
|  LoRA adapters (r=16, alpha=32) on q/k/v/o/gate/up/down projections |
|         +                                                            |
|  4-bit NF4 quantization (bitsandbytes)                               |
|         |                                                            |
|  Trainer: HuggingFace Trainer                                        |
|  Loss: causal LM cross-entropy (prompt tokens masked)                |
|  Hardware: NVIDIA A100 80GB                                          |
|         |                                                            |
|         v                                                            |
|  checkpoints/sft/final/   <- LoRA adapter weights only               |
+----------------------------------------------------------------------+
                              |
                              v
+----------------------------------------------------------------------+
|                    STAGE 2: GRPO RLHF                                |
|                                                                      |
|  Policy: SFT checkpoint (LoRA, trainable)                            |
|  Reference: SFT checkpoint (frozen) - for KL penalty                |
|                                                                      |
|  For each prompt x:                                                  |
|    1. Sample G=8 completions from pi_theta                           |
|    2. Score each with CompositeReward:                               |
|         format_reward    (w=0.20)  JSON schema check                 |
|         numerical_reward (w=0.45)  ground truth number match         |
|         factual_reward   (w=0.35)  embedding vs corpus               |
|    3. Compute group-relative advantage: A_i = (r_i - mu) / sigma    |
|    4. Policy gradient + KL penalty (beta=0.04, k3 estimator)        |
|                                                                      |
|  Trainer: TRL GRPOTrainer                                            |
|  Hardware: NVIDIA A100 80GB                                          |
|         |                                                            |
|         v                                                            |
|  checkpoints/grpo/final/  <- aligned LoRA adapter                   |
+----------------------------------------------------------------------+
                              |
                              v
+----------------------------------------------------------------------+
|                 STAGE 3: AGENTIC EVALUATION                          |
|                                                                      |
|  For each (prompt, response, reference):                             |
|                                                                      |
|  Agent Step 1: format_checker                                        |
|    +- valid JSON? required keys? -> if FAIL: early stop              |
|                                                                      |
|  Agent Step 2: calculator (if arithmetic claims detected)            |
|    +- evaluate expression -> compare to reference numbers            |
|                                                                      |
|  Agent Step 3: retriever (if reference has substance)                |
|    +- embed query -> top-k passages -> factual alignment check        |
|                                                                      |
|  Agent Step 4: LLM-as-judge                                          |
|    +- rubric scoring (factual, numerical, reasoning, format)         |
|       + all tool call results injected as verification context       |
|                                                                      |
|  Output: AgentTrace (tool calls, scores, verified flag)              |
|  Logged: outputs/eval/agent_traces.jsonl                             |
|                                                                      |
|  Regression Suite:                                                   |
|    candidate (GRPO) vs baseline (SFT) on fixed prompt suite          |
|    regression flagged if candidate drops >5% on any prompt           |
+----------------------------------------------------------------------+
                              |
                              v
+----------------------------------------------------------------------+
|                   STAGE 4: INFERENCE / EXPORT                        |
|                                                                      |
|  merge_adapter.py                                                    |
|    GRPO LoRA adapter + Mistral-7B base -> merged FP16 weights        |
|         |                                                            |
|  quantize_export.py                                                  |
|    FP16 (~14GB) -> 4-bit NF4 (~4.1GB)  [40% compression]            |
|    Backend: bitsandbytes (fast) or AWQ (export-grade)                |
+----------------------------------------------------------------------+
```

## Key Design Decisions

**Why LoRA instead of full fine-tuning?** At 7B parameters, full fine-tuning on a single A100 requires bf16 + gradient checkpointing and still struggles with batch size. I used QLoRA (LoRA + 4-bit quantization) to reduce the trainable parameter count to ~40M (0.57%) while keeping the full model context available for forward passes. The SFT adapter adds under 200MB to the checkpoint.

**Why GRPO instead of PPO?** GRPO eliminates the critic network and trained reward model, which would have been two additional 7B-class models requiring a multi-GPU setup. GRPO's group-relative advantage estimation works well when rewards are dense (every completion gets a score), which is guaranteed here because all three reward functions are fully computable. See `docs/grpo_explained.md` for a full comparison.

**Why verifiable rewards?** Learned reward models trained on preference data introduce a compounding failure mode: the policy optimizes against reward model miscalibration rather than actual quality. For structured financial QA, I found that format, arithmetic, and factual grounding are all deterministically verifiable from the output, which means no human labels are required.

**Why an agentic evaluator instead of a direct LLM judge?** A single LLM judge call is fast but blind to arithmetic errors and format violations that are trivially detectable by code. Running tool checks first: (a) catches easy failures without burning judge API quota, (b) injects verification context into the judge prompt to improve scoring accuracy, and (c) produces auditable traces for debugging.
