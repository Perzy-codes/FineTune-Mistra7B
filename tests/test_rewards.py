"""Unit tests for verifiable reward functions."""

import json

import pytest

from src.rlhf.rewards.format_reward import format_reward, extract_json_block
from src.rlhf.rewards.numerical_reward import numerical_reward, extract_numbers, graded_score


# ---------- format_reward ----------

class TestFormatReward:
    def test_valid_json_all_keys_present(self):
        comp = '{"answer": "42", "reasoning": "because"}'
        r = format_reward(comp, required_sections=["answer", "reasoning"])
        assert r == 1.0

    def test_valid_json_missing_one_key(self):
        comp = '{"answer": "42"}'
        r = format_reward(comp, required_sections=["answer", "reasoning"])
        assert r == 0.5

    def test_invalid_json(self):
        comp = "not json at all"
        r = format_reward(comp, required_sections=["answer", "reasoning"])
        assert r == 0.0

    def test_empty_value_treated_as_missing(self):
        comp = '{"answer": "", "reasoning": "x"}'
        r = format_reward(comp, required_sections=["answer", "reasoning"])
        assert r == 0.5

    def test_extracts_json_from_surrounding_text(self):
        comp = "Sure, here is my response:\n{\"answer\": \"7\", \"reasoning\": \"y\"}\nThanks!"
        r = format_reward(comp, required_sections=["answer", "reasoning"])
        assert r == 1.0

    def test_extract_json_block_returns_first_object(self):
        text = 'noise {"a": 1} more noise'
        assert extract_json_block(text) == '{"a": 1}'

    def test_penalize_extra_keys(self):
        comp = '{"answer": "1", "reasoning": "2", "extra1": "x", "extra2": "y"}'
        r_no_pen = format_reward(comp, required_sections=["answer", "reasoning"], penalize_extra_keys=False)
        r_pen = format_reward(comp, required_sections=["answer", "reasoning"], penalize_extra_keys=True)
        assert r_no_pen == 1.0
        assert r_pen == pytest.approx(0.9, abs=1e-6)


# ---------- numerical_reward ----------

class TestNumericalReward:
    def test_exact_match(self):
        r = numerical_reward("Answer is 42", "42")
        assert r == 1.0

    def test_within_tolerance(self):
        r = numerical_reward("Answer is 42.001", "42", relative_tolerance=0.01)
        assert r == 1.0

    def test_outside_tolerance_partial_credit(self):
        r = numerical_reward("Answer is 50", "42", relative_tolerance=0.01, partial_credit=True)
        assert 0.0 < r < 1.0

    def test_no_numbers_in_completion(self):
        r = numerical_reward("no numbers here", "42")
        assert r == 0.0

    def test_no_numbers_in_reference_returns_neutral(self):
        r = numerical_reward("answer 5", "no numbers here")
        assert r == 0.5

    def test_multiple_numbers_greedy_match(self):
        r = numerical_reward("first 10 second 20", "10 and 20")
        assert r == 1.0

    def test_hard_match_mode(self):
        r_hard = numerical_reward("42.5", "42", relative_tolerance=0.001, partial_credit=False)
        assert r_hard == 0.0
        r_soft = numerical_reward("42.5", "42", relative_tolerance=0.001, partial_credit=True)
        assert r_soft > 0.0

    def test_extract_numbers(self):
        nums = extract_numbers("Profit was $1.5M, up 23% from -2e3")
        assert 1.5 in nums and 23.0 in nums and -2000.0 in nums

    def test_graded_score_within_tolerance(self):
        assert graded_score(100.0, 100.0, 0.01, 1e-4) == 1.0
        assert graded_score(101.0, 100.0, 0.02, 1e-4) == 1.0
        assert graded_score(150.0, 100.0, 0.01, 1e-4) < 0.5
