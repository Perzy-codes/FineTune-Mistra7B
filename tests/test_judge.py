"""
Tests for LLM-as-judge parsing and default-score fallback logic.
Judge API calls are mocked — no external calls in the test suite.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.evaluation.judge import LLMJudge


VALID_JUDGE_JSON = {
    "factual_accuracy": 4,
    "numerical_correctness": 5,
    "reasoning_quality": 4,
    "format_compliance": 5,
    "weighted_score": 4.3,
    "justification": "The response is accurate and well-formatted.",
}


class TestLLMJudgeParsing:
    def setup_method(self):
        self.judge = LLMJudge(
            provider="anthropic",
            rubric_path="data/prompts/judge_template.txt",
            parse_strict=True,
        )
        # Prevent real API client initialization
        self.judge._client = MagicMock()

    def _mock_call(self, response_text: str):
        with patch.object(self.judge, "_call", return_value=response_text) as m:
            yield m

    def test_clean_json_parsed_correctly(self):
        raw = json.dumps(VALID_JUDGE_JSON)
        with patch.object(self.judge, "_call", return_value=raw):
            result = self.judge.score("q", "ref", "resp")
        assert result["weighted_score"] == pytest.approx(4.3)
        assert result["factual_accuracy"] == 4

    def test_json_embedded_in_prose(self):
        raw = f"Sure! Here is my evaluation:\n{json.dumps(VALID_JUDGE_JSON)}\nHope that helps."
        with patch.object(self.judge, "_call", return_value=raw):
            result = self.judge.score("q", "ref", "resp")
        assert result["weighted_score"] == pytest.approx(4.3)

    def test_missing_field_returns_default_score(self):
        partial = {k: v for k, v in VALID_JUDGE_JSON.items() if k != "weighted_score"}
        raw = json.dumps(partial)
        with patch.object(self.judge, "_call", return_value=raw):
            result = self.judge.score("q", "ref", "resp")
        assert result["weighted_score"] == 0.0
        assert "error" in result

    def test_no_json_block_returns_default(self):
        with patch.object(self.judge, "_call", return_value="No JSON here at all."):
            result = self.judge.score("q", "ref", "resp")
        assert result["weighted_score"] == 0.0
        assert "error" in result

    def test_api_exception_returns_default(self):
        with patch.object(self.judge, "_call", side_effect=Exception("network error")):
            result = self.judge.score("q", "ref", "resp")
        assert result["weighted_score"] == 0.0
        assert "judge call failed" in result["error"]

    def test_default_score_structure(self):
        default = LLMJudge._default_score("test error")
        required = {
            "factual_accuracy", "numerical_correctness", "reasoning_quality",
            "format_compliance", "weighted_score", "justification", "error",
        }
        assert required.issubset(default.keys())
        assert default["weighted_score"] == 0.0

    def test_non_strict_parse_allows_missing_fields(self):
        self.judge.parse_strict = False
        partial = {"weighted_score": 3.5, "justification": "ok"}
        raw = json.dumps(partial)
        with patch.object(self.judge, "_call", return_value=raw):
            result = self.judge.score("q", "ref", "resp")
        assert result["weighted_score"] == pytest.approx(3.5)
