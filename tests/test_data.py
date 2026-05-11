"""
Tests for dataset preparation utilities.
Uses local fixture data — no HuggingFace network calls.
"""

import json
import os
import tempfile
from pathlib import Path

import pytest

from data.prepare_dataset import format_example, write_jsonl, load_prompt_template


TEMPLATE = """[INST] You are a financial analyst. Answer the question.

Question: {question}

Respond in JSON: {{"reasoning": "<...>", "answer": "<...>"}}
[/INST]"""


class TestFormatExample:
    def test_formats_with_input_key(self):
        ex = {"input": "What is P/E ratio?", "output": "Price to Earnings ratio"}
        r = format_example(ex, TEMPLATE)
        assert "What is P/E ratio?" in r["prompt"]
        assert "Price to Earnings ratio" in r["reference"]
        assert "prompt" in r and "completion" in r

    def test_formats_with_instruction_key(self):
        ex = {"instruction": "Explain DCF", "output": "Discounted Cash Flow"}
        r = format_example(ex, TEMPLATE)
        assert "Explain DCF" in r["prompt"]

    def test_completion_is_valid_json(self):
        ex = {"input": "Q?", "output": "A"}
        r = format_example(ex, TEMPLATE)
        parsed = json.loads(r["completion"])
        assert "answer" in parsed

    def test_empty_output_handled(self):
        ex = {"input": "Q?", "output": ""}
        r = format_example(ex, TEMPLATE)
        assert r["reference"] == ""

    def test_all_required_keys_present(self):
        ex = {"input": "test", "output": "result"}
        r = format_example(ex, TEMPLATE)
        for key in ["prompt", "completion", "question", "reference"]:
            assert key in r


class TestWriteJsonl:
    def test_writes_and_reads_back(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.jsonl"
            rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
            write_jsonl(path, rows)
            loaded = []
            with open(path) as f:
                for line in f:
                    loaded.append(json.loads(line))
            assert loaded == rows

    def test_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "deep" / "out.jsonl"
            write_jsonl(path, [{"x": 1}])
            assert path.exists()

    def test_unicode_safe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "out.jsonl"
            rows = [{"text": "Financial data: 收益率 25%"}]
            write_jsonl(path, rows)
            with open(path, encoding="utf-8") as f:
                loaded = json.loads(f.readline())
            assert "收益率" in loaded["text"]


class TestLoadPromptTemplate:
    def test_loads_real_template(self):
        # Only run if running from repo root
        template_path = Path("data/prompts/sft_template.txt")
        if not template_path.exists():
            pytest.skip("template file not found — run from repo root")
        tmpl = load_prompt_template()
        assert "{question}" in tmpl

    def test_template_can_be_formatted(self):
        formatted = TEMPLATE.format(question="What is alpha?")
        assert "What is alpha?" in formatted
        assert "{question}" not in formatted
