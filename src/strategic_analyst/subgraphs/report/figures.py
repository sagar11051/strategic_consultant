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


def _plain(expression: str, results: dict[str, float]) -> str:
    """'cost = 24 cbm × F1 EUR/cbm' → '24  * 118 ': names become their results, and stray units go."""
    for name in sorted(results, key=len, reverse=True):
        value = repr(round(results[name], 4)).removesuffix(".0")
        expression = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", value, expression, flags=re.IGNORECASE)
    sides = expression.split("=")
    expression = next((side for side in sides if re.search(r"\d.*[-+*/×÷−]", side)), sides[-1])
    if re.search(r"[^\W\d]\d", expression):
        raise ValueError(f"Unknown name in: {expression}")  # not 'F7 * 62' read as 7 * 62
    expression = re.sub(r"(?<=\d)[\s,](?=\d{3}(?!\d))", "", expression)  # thousands
    expression = re.sub(r"[^\W\d_]+(?:/[^\W\d_]+)?|[€$£%]", "", expression)  # units
    return expression.replace("×", "*").replace("÷", "/").replace("−", "-")


def numbers_in(text: str) -> set[float]:
    text = re.sub(r"\[\d+\]", " ", text)  # citations
    text = re.sub(r"(?<![\d.,])(\d{1,3})\s(?=\d{3}(?!\d))", r"\1", text)  # 2 450
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}


def show(number: float) -> str:
    """2832.0 → 2,832 and 22.966 → 22.97."""
    return f"{number:,.0f}" if abs(number) >= 1000 else f"{number:.2f}".rstrip("0").rstrip(".")


def work_out(figures: list[WorkedFigure], evidence: str) -> str:
    """One line per figure that can be trusted: label, sum, and result. The rest are left out."""
    return "\n".join(line for _, line, _ in _worked(figures, evidence))


def fill_in(text: str, figures: list[WorkedFigure], evidence: str) -> str:
    """Names such as F2 replaced by their results. Writers do not know the names, and once printed them."""
    shown = {name: result for name, _, result in _worked(figures, evidence)}
    for i, figure in enumerate(figures, 1):
        name = _name(figure, i)
        result = shown.get(name, figure.label)
        text = re.sub(rf"\b{name}\b(?:\s*{re.escape(figure.unit)}(?!\w))?", lambda _, r=result: r, text)
    return text


def _name(figure: WorkedFigure, position: int) -> str:
    return figure.name if re.fullmatch(r"F\d+", figure.name) else f"F{position}"


def _worked(figures: list[WorkedFigure], evidence: str) -> list[tuple[str, str, str]]:
    """(name, the line for writers, the result with its unit) for each figure that can be trusted."""
    known = numbers_in(evidence) | {1.0, 100.0}
    # A 12% margin is worked out with 0.12 or 0.88.
    for percent in re.findall(r"(\d+(?:\.\d+)?)\s?%", evidence):
        share = float(percent) / 100
        known |= {round(n, 4) for n in (share, 1 - share, 1 + share)}
    results: dict[str, float] = {}
    worked = []
    for i, figure in enumerate(figures, 1):
        try:
            expression = " ".join(_plain(figure.expression, results).split())
            result = calculate(expression)
        except ValueError:
            continue
        if figure.unit.startswith("%") and "/" in expression and 100.0 not in numbers_in(expression):
            expression, result = f"({expression}) * 100", result * 100  # 493 / 1682 is 29.3%, not 0.3%
        if not numbers_in(expression) <= known:
            continue
        known |= {round(result, digits) for digits in (0, 1, 2, 4)}
        name, shown = _name(figure, i), f"{show(result)} {figure.unit}".rstrip()
        results |= {name: result, figure.name or figure.label: result}
        worked.append((name, f"- {figure.label}: {expression} = {shown}", shown))
    return worked


def unsupported(text: str, evidence: str) -> list[str]:
    """Numbers in a section that are not in the evidence. A hint for the reviewer, not a verdict."""
    known = numbers_in(evidence)
    known |= {round(n, digits) for n in known for digits in (0, 1)}
    return [show(n) for n in sorted(numbers_in(text) - known) if n > _SMALL or n != int(n)]
