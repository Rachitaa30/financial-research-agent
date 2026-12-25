"""Safe AST-based arithmetic and financial ratio calculator (never uses eval())."""

from __future__ import annotations

import ast
import operator
from typing import Callable


_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero in financial calculation.")
        if isinstance(node.op, ast.Pow) and abs(right) > 20:
            raise ValueError("Exponent magnitude capped at 20 for safety.")
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"Unsupported expression node: {ast.dump(node)}")


class FinancialCalculator:
    """Safe expression evaluator plus helper methods for standard financial ratios."""

    def calculate(self, expression: str, round_digits: int = 4) -> dict:
        tree = ast.parse(expression.strip(), mode="eval")
        value = _eval_node(tree)
        return {
            "expression": expression.strip(),
            "value": round(value, round_digits),
        }

    def ratio(self, name: str, **kwargs: float) -> dict:
        """Compute named financial ratios safely."""
        name_norm = name.lower().strip()
        if name_norm == "gross_margin_pct":
            expr = f"({kwargs['gross_profit']} / {kwargs['revenue']}) * 100"
        elif name_norm == "operating_margin_pct":
            expr = f"({kwargs['operating_income']} / {kwargs['revenue']}) * 100"
        elif name_norm == "net_margin_pct":
            expr = f"({kwargs['net_income']} / {kwargs['revenue']}) * 100"
        elif name_norm == "free_cash_flow":
            expr = f"{kwargs['operating_cash_flow']} - {kwargs['capex']}"
        elif name_norm == "fcf_margin_pct":
            expr = f"(({kwargs['operating_cash_flow']} - {kwargs['capex']}) / {kwargs['revenue']}) * 100"
        elif name_norm == "roe_pct":
            expr = f"({kwargs['net_income']} / {kwargs['stockholders_equity']}) * 100"
        elif name_norm == "debt_to_equity":
            expr = f"{kwargs['total_debt']} / {kwargs['stockholders_equity']}"
        elif name_norm == "net_debt":
            expr = f"{kwargs['total_debt']} - {kwargs['cash_and_equiv']}"
        elif name_norm == "net_debt_to_ebitda":
            expr = f"({kwargs['total_debt']} - {kwargs['cash_and_equiv']}) / {kwargs['ebitda']}"
        elif name_norm == "yoy_growth_pct":
            expr = f"(({kwargs['current']} - {kwargs['previous']}) / {kwargs['previous']}) * 100"
        elif name_norm == "rd_pct_of_revenue":
            expr = f"({kwargs['r_and_d']} / {kwargs['revenue']}) * 100"
        elif name_norm == "eps":
            expr = f"{kwargs['net_income']} / {kwargs['shares_out_m']}"
        else:
            raise ValueError(f"Unknown ratio: {name}")

        result = self.calculate(expr)
        result["ratio_name"] = name_norm
        return result
