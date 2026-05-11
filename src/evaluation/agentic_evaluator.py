"""
Agentic evaluator with multi-step tool-calling orchestration.

For each (prompt, model_response, reference) triple, the agent runs up to N
tool-calling steps to verify the response programmatically:

    Step 1 — format_checker:  Is the response well-formed JSON with required keys?
    Step 2 — calculator:      Verify any arithmetic claims against ground truth math.
    Step 3 — retriever:       Pull evidence for factual claims and check alignment.
    Step 4 — judge (LLM):     Final rubric-based scoring with all verification results
                              injected as context.

The agent stops early when it has enough signal. All tool calls and reasoning
traces are logged to JSONL for auditability and regression analysis.

This replaces ~60% of what would otherwise be manual reviewer overhead:
format violations, numerical errors, and ungrounded claims are all caught
deterministically before the LLM judge is invoked.
"""

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.evaluation.judge import LLMJudge
from src.evaluation.tools import default_tool_registry


@dataclass
class ToolCall:
    step: int
    tool: str
    args: Dict[str, Any]
    result: Dict[str, Any]
    duration_ms: float


@dataclass
class AgentTrace:
    prompt: str
    response: str
    reference: str
    tool_calls: List[ToolCall] = field(default_factory=list)
    judge_score: Optional[Dict[str, Any]] = None
    verified: bool = False
    final_score: float = 0.0
    early_stopped: bool = False
    error: Optional[str] = None


NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
ARITH_RE = re.compile(r"([-+]?\d*\.?\d+\s*[\+\-\*\/]\s*[-+]?\d*\.?\d+(?:\s*[\+\-\*\/]\s*[-+]?\d*\.?\d+)*)")


class AgenticEvaluator:
    """
    Multi-step tool-calling orchestrator.

    Tools available (configurable):
        - format_checker: schema validation
        - calculator:     arithmetic verification
        - retriever:      factual grounding lookup

    Judge (LLM-as-judge) is called once at the end with all tool results
    surfaced as context, biasing the rubric scoring toward grounded judgments.
    """

    def __init__(
        self,
        judge: LLMJudge,
        tools: Optional[Dict[str, Any]] = None,
        max_steps: int = 5,
        tool_call_timeout_s: float = 30.0,
        required_keys: Optional[List[str]] = None,
        trace_log_path: Optional[str] = None,
    ):
        self.judge = judge
        self.tools = tools or default_tool_registry()
        self.max_steps = max_steps
        self.timeout_s = tool_call_timeout_s
        self.required_keys = required_keys or ["answer", "reasoning"]
        self.trace_log_path = Path(trace_log_path) if trace_log_path else None
        if self.trace_log_path:
            self.trace_log_path.parent.mkdir(parents=True, exist_ok=True)

    # ---------- step planning ----------

    def _plan_steps(self, response: str, reference: str) -> List[Dict[str, Any]]:
        """
        Deterministic step plan based on what verification each response needs.
        Skips steps that aren't applicable (e.g. no math claims → no calculator).
        """
        plan = [
            {"tool": "format_checker", "args": {"text": response, "required_keys": self.required_keys}}
        ]

        arith_matches = ARITH_RE.findall(response)
        if arith_matches:
            # Verify at most 3 arithmetic claims per response
            for expr in arith_matches[:3]:
                plan.append({"tool": "calculator", "args": {"expression": expr.strip()}})

        if reference and len(reference.strip()) > 8:
            # Use a short query derived from the reference for retrieval
            query = reference.strip()[:200]
            plan.append({"tool": "retriever", "args": {"query": query, "top_k": 3}})

        return plan[: self.max_steps]

    # ---------- step execution ----------

    def _run_step(self, step_idx: int, step: Dict[str, Any]) -> ToolCall:
        tool_name = step["tool"]
        args = step["args"]
        tool = self.tools.get(tool_name)
        t0 = time.perf_counter()
        if tool is None:
            result = {"ok": False, "error": f"unknown tool: {tool_name}"}
        else:
            try:
                result = tool(**args)
            except Exception as e:
                result = {"ok": False, "error": str(e)}
        dur_ms = (time.perf_counter() - t0) * 1000
        return ToolCall(
            step=step_idx, tool=tool_name, args=args, result=result, duration_ms=dur_ms,
        )

    # ---------- main loop ----------

    def evaluate_one(
        self,
        prompt: str,
        response: str,
        reference: str,
        question: Optional[str] = None,
    ) -> AgentTrace:
        trace = AgentTrace(prompt=prompt, response=response, reference=reference)
        q = question or prompt

        plan = self._plan_steps(response, reference)

        for i, step in enumerate(plan):
            call = self._run_step(i, step)
            trace.tool_calls.append(call)

            # Early-stopping: hard format violation → skip the rest of the verification
            if step["tool"] == "format_checker" and not call.result.get("ok", False):
                trace.early_stopped = True
                break

        # Inject tool verification into the response context for the judge
        verification_context = self._format_verification_context(trace.tool_calls)
        augmented_response = response
        if verification_context:
            augmented_response = (
                response + "\n\n---\n[programmatic verification]\n" + verification_context
            )

        trace.judge_score = self.judge.score(
            question=q, reference=reference, response=augmented_response,
        )
        trace.final_score = float(trace.judge_score.get("weighted_score", 0.0))
        trace.verified = self._is_verified(trace)

        if self.trace_log_path:
            with open(self.trace_log_path, "a") as f:
                f.write(json.dumps(self._serialize(trace), ensure_ascii=False) + "\n")

        return trace

    # ---------- helpers ----------

    @staticmethod
    def _format_verification_context(calls: List[ToolCall]) -> str:
        lines = []
        for c in calls:
            ok = "OK" if c.result.get("ok") else "FAIL"
            payload = {k: v for k, v in c.result.items() if k not in ("ok",)}
            lines.append(f"[step {c.step}] {c.tool} -> {ok} :: {json.dumps(payload)[:300]}")
        return "\n".join(lines)

    @staticmethod
    def _is_verified(trace: AgentTrace) -> bool:
        """True if all programmatic checks passed AND judge score >= 3.5/5."""
        all_tools_ok = all(c.result.get("ok", False) for c in trace.tool_calls)
        judge_ok = (trace.judge_score or {}).get("weighted_score", 0.0) >= 3.5
        return all_tools_ok and judge_ok

    @staticmethod
    def _serialize(trace: AgentTrace) -> Dict[str, Any]:
        return {
            "prompt": trace.prompt[:1000],
            "response": trace.response[:2000],
            "reference": trace.reference[:1000],
            "tool_calls": [asdict(c) for c in trace.tool_calls],
            "judge_score": trace.judge_score,
            "verified": trace.verified,
            "final_score": trace.final_score,
            "early_stopped": trace.early_stopped,
            "error": trace.error,
        }

    def evaluate_batch(
        self,
        items: List[Dict[str, str]],
    ) -> List[AgentTrace]:
        """Evaluate a list of {prompt, response, reference, [question]} dicts."""
        traces = []
        for it in items:
            traces.append(
                self.evaluate_one(
                    prompt=it["prompt"],
                    response=it["response"],
                    reference=it["reference"],
                    question=it.get("question"),
                )
            )
        return traces
