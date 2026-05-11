"""Unit tests for agentic evaluation tools."""

import pytest

from src.evaluation.tools.calculator import CalculatorTool
from src.evaluation.tools.format_checker import FormatCheckerTool


class TestCalculatorTool:
    def setup_method(self):
        self.calc = CalculatorTool()

    def test_addition(self):
        r = self.calc("1 + 1")
        assert r["ok"] is True
        assert r["value"] == 2.0

    def test_multiplication(self):
        r = self.calc("0.07 * 1500")
        assert r["ok"] is True
        assert abs(r["value"] - 105.0) < 1e-9

    def test_nested_expression(self):
        r = self.calc("(100 + 50) * 2")
        assert r["ok"] is True
        assert r["value"] == 300.0

    def test_division(self):
        r = self.calc("10 / 4")
        assert r["ok"] is True
        assert r["value"] == pytest.approx(2.5)

    def test_power(self):
        r = self.calc("2 ** 10")
        assert r["ok"] is True
        assert r["value"] == 1024.0

    def test_rejects_function_calls(self):
        r = self.calc("__import__('os').system('ls')")
        assert r["ok"] is False

    def test_rejects_variable_names(self):
        r = self.calc("x + 1")
        assert r["ok"] is False

    def test_division_by_zero(self):
        r = self.calc("1 / 0")
        assert r["ok"] is False

    def test_float_precision(self):
        r = self.calc("0.1 + 0.2")
        assert r["ok"] is True
        assert abs(r["value"] - 0.3) < 1e-9

    def test_negative_numbers(self):
        r = self.calc("-5 * 3")
        assert r["ok"] is True
        assert r["value"] == -15.0


class TestFormatCheckerTool:
    def setup_method(self):
        self.checker = FormatCheckerTool()

    def test_valid_json_all_keys(self):
        r = self.checker(
            text='{"answer": "42", "reasoning": "step by step"}',
            required_keys=["answer", "reasoning"],
        )
        assert r["ok"] is True
        assert r["valid_json"] is True
        assert r["violations"] == []

    def test_invalid_json(self):
        r = self.checker(text="not json", required_keys=["answer"])
        assert r["ok"] is False
        assert r["valid_json"] is False
        assert len(r["violations"]) > 0

    def test_missing_key(self):
        r = self.checker(
            text='{"answer": "42"}',
            required_keys=["answer", "reasoning"],
        )
        assert r["ok"] is False
        assert any("reasoning" in v for v in r["violations"])

    def test_empty_value_flagged(self):
        r = self.checker(
            text='{"answer": "", "reasoning": "ok"}',
            required_keys=["answer", "reasoning"],
        )
        assert r["ok"] is False
        assert any("answer" in v for v in r["violations"])

    def test_json_embedded_in_prose(self):
        text = 'Here is my answer:\n{"answer": "7%", "reasoning": "compound"}\nEnd.'
        r = self.checker(text=text, required_keys=["answer", "reasoning"])
        assert r["ok"] is True

    def test_no_json_block(self):
        r = self.checker(text="plain text response with no braces", required_keys=["answer"])
        assert r["ok"] is False
        assert not r["valid_json"]

    def test_parsed_returned_on_success(self):
        r = self.checker(
            text='{"answer": "yes", "reasoning": "clear"}',
            required_keys=["answer", "reasoning"],
        )
        assert r["parsed"] is not None
        assert r["parsed"]["answer"] == "yes"
