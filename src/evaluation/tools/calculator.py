"""
Calculator tool — evaluates arithmetic expressions and verifies numerical
claims made in model output. Used by the agentic evaluator to programmatically
check math without trusting either the policy or the judge LLM.
"""

import ast
import operator
from typing import Any, Dict


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    """Recursively evaluate a restricted arithmetic AST. Rejects anything non-arithmetic."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError(f"non-numeric constant: {node.value!r}")
    if isinstance(node, ast.BinOp):
        op = _ALLOWED_BINOPS.get(type(node.op))
        if op is None:
            raise ValueError(f"disallowed op: {type(node.op).__name__}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _ALLOWED_UNARY.get(type(node.op))
        if op is None:
            raise ValueError(f"disallowed unary op: {type(node.op).__name__}")
        return op(_safe_eval(node.operand))
    raise ValueError(f"disallowed node: {type(node).__name__}")


class CalculatorTool:
    name = "calculator"
    description = (
        "Evaluate a numeric arithmetic expression and return the result. "
        "Supports + - * / // % ** and parentheses. No variables or function calls."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "arithmetic expression e.g. '0.07 * 1500'"},
        },
        "required": ["expression"],
    }

    def __call__(self, expression: str, **_: dict) -> Dict[str, Any]:
        try:
            tree = ast.parse(expression, mode="eval")
            value = _safe_eval(tree)
            return {"ok": True, "value": value, "expression": expression}
        except Exception as e:
            return {"ok": False, "error": str(e), "expression": expression}
