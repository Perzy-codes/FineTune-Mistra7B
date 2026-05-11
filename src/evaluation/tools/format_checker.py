"""
Format-checker tool — validates model outputs against the expected JSON schema.
Used by the evaluation agent to flag format violations programmatically.
"""

import json
import re
from typing import Any, Dict, List


JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)


class FormatCheckerTool:
    name = "format_checker"
    description = (
        "Validate that a model output is well-formed JSON containing all "
        "required keys with non-empty values. Returns parsed structure and "
        "any violations."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "required_keys": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["text", "required_keys"],
    }

    def __call__(
        self,
        text: str,
        required_keys: List[str],
        **_: dict,
    ) -> Dict[str, Any]:
        m = JSON_BLOCK_RE.search(text)
        if not m:
            return {
                "ok": False,
                "valid_json": False,
                "violations": ["no JSON block found"],
                "parsed": None,
            }
        block = m.group(0)
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError as e:
            return {
                "ok": False,
                "valid_json": False,
                "violations": [f"JSON parse error: {e}"],
                "parsed": None,
            }

        violations = []
        if not isinstance(parsed, dict):
            violations.append("top-level is not an object")
        else:
            for k in required_keys:
                if k not in parsed:
                    violations.append(f"missing key: {k}")
                elif not str(parsed[k]).strip():
                    violations.append(f"empty value for key: {k}")

        return {
            "ok": len(violations) == 0,
            "valid_json": True,
            "violations": violations,
            "parsed": parsed,
        }
