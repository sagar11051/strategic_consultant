"""
Arithmetic for reports.

The model says what to work out, as an expression; this file does the sum. An expression may only use
numbers that are in the findings, so a guessed price cannot enter a report as a calculation.
"""

from __future__ import annotations

import ast
import operator
import re

from strategic_analyst.schemas import WorkedFigure

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_NUMBER = re.compile(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])\d+(?:\.\d+)?")
_SMALL = 12  # counts, list numbers, and months: too common to be worth questioning


def calculate(expression: str) -> float:
    """+ - * / and brackets on plain numbers. Raises ValueError on anything else."""

    def value(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        raise ValueError(f"Not simple arithmetic: {expression}")

    try:
        return value(ast.parse(expression.strip(), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        raise ValueError(f"Cannot work out: {expression}") from exc


def _plain(expression: str) -> str:
    """'cost = 24 cbm × 118 EUR/cbm' → '24  * 118 ': models add names and units even when asked not to."""
    sides = expression.split("=")
    expression = next((side for side in sides if re.search(r"\d.*[-+*/×÷−]", side)), sides[-1])
    expression = re.sub(r"(?<=\d)[\s,](?=\d{3}(?!\d))", "", expression)  # thousands
    expression = re.sub(r"[^\W\d_]+(?:/[^\W\d_]+)?|[€$£%]", "", expression)  # units
    return expression.replace("×", "*").replace("÷", "/").replace("−", "-")


def numbers_in(text: str) -> set[float]:
    text = re.sub(r"\[\d+\]", " ", text)  # citations
    text = re.sub(r"(?<=\d)[\u00a0\u202f](?=\d{3}(?!\d))", "", text)  # 2 450
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}


def show(number: float) -> str:
    """2832.0 → 2,832 and 22.966 → 22.97."""
    return f"{number:,.0f}" if abs(number) >= 1000 else f"{number:.2f}".rstrip("0").rstrip(".")


def work_out(figures: list[WorkedFigure], evidence: str) -> str:
    """One line per figure that can be trusted: label, sum, and result. The rest are left out."""
    known = numbers_in(evidence) | {100.0}
    lines = []
    for figure in figures:
        expression = " ".join(_plain(figure.expression).split())
        try:
            result = calculate(expression)
        except ValueError:
            continue
        if not numbers_in(expression) <= known:
            continue
        known |= {round(result, digits) for digits in (0, 1, 2)}
        lines.append(f"- {figure.label}: {expression} = {show(result)} {figure.unit}".rstrip())
    return "\n".join(lines)


def unsupported(text: str, evidence: str) -> list[str]:
    """Numbers in a section that are not in the evidence. A hint for the reviewer, not a verdict."""
    known = numbers_in(evidence)
    known |= {round(n, digits) for n in known for digits in (0, 1)}
    return [show(n) for n in sorted(numbers_in(text) - known) if n > _SMALL or n != int(n)]
