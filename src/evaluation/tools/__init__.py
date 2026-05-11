"""Tools the evaluation agent can call during multi-step verification."""

from src.evaluation.tools.calculator import CalculatorTool
from src.evaluation.tools.retriever import RetrieverTool
from src.evaluation.tools.format_checker import FormatCheckerTool

__all__ = ["CalculatorTool", "RetrieverTool", "FormatCheckerTool"]


def default_tool_registry():
    """Returns the default set of tools as a {name: instance} map."""
    return {
        "calculator": CalculatorTool(),
        "retriever": RetrieverTool(),
        "format_checker": FormatCheckerTool(),
    }
