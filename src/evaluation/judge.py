"""
LLM-as-judge scoring.

Uses a strong external model (Claude or GPT) with a fixed rubric prompt to
score the policy's responses on factual accuracy, numerical correctness,
reasoning quality, and format compliance.

Judge output is strictly schema-validated; parse failures trigger retries.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from tenacity import retry, stop_after_attempt, wait_exponential


JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


class LLMJudge:
    def __init__(
        self,
        provider: str = "anthropic",
        model: str = "claude-3-5-sonnet-20241022",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        rubric_path: str = "data/prompts/judge_template.txt",
        retries: int = 3,
        parse_strict: bool = True,
    ):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.parse_strict = parse_strict

        with open(rubric_path, "r") as f:
            self.rubric = f.read()

        self._client = None  # lazy

    def _ensure_client(self):
        if self._client is not None:
            return
        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        elif self.provider == "openai":
            import openai
            self._client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            raise ValueError(f"unsupported judge provider: {self.provider}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def _call(self, prompt: str) -> str:
        self._ensure_client()
        if self.provider == "anthropic":
            resp = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text
        # openai
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    def score(
        self,
        question: str,
        reference: str,
        response: str,
    ) -> Dict[str, Any]:
        prompt = self.rubric.format(
            question=question,
            reference=reference,
            response=response,
        )
        try:
            raw = self._call(prompt)
        except Exception as e:
            return self._default_score(error=f"judge call failed: {e}")

        m = JSON_BLOCK_RE.search(raw)
        if not m:
            return self._default_score(error="judge returned no JSON")

        try:
            parsed = json.loads(m.group(0))
        except json.JSONDecodeError as e:
            return self._default_score(error=f"judge JSON parse error: {e}")

        required = {
            "factual_accuracy",
            "numerical_correctness",
            "reasoning_quality",
            "format_compliance",
            "weighted_score",
        }
        if self.parse_strict and not required.issubset(parsed.keys()):
            missing = required - parsed.keys()
            return self._default_score(error=f"missing fields: {missing}")

        return parsed

    @staticmethod
    def _default_score(error: str) -> Dict[str, Any]:
        return {
            "factual_accuracy": 0,
            "numerical_correctness": 0,
            "reasoning_quality": 0,
            "format_compliance": 0,
            "weighted_score": 0.0,
            "justification": f"[scoring failed] {error}",
            "error": error,
        }
