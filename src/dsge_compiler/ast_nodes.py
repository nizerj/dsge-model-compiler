"""Typed immutable AST nodes and pretty-printing helpers for DSGE models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union


@dataclass(frozen=True)
class NumberLit:
    """Numeric floating-point literal."""

    value: float


@dataclass(frozen=True)
class VarRef:
    """Reference to a declared endogenous or exogenous variable with lead/lag offset."""

    name: str
    lead_lag: int = 0


@dataclass(frozen=True)
class ParamRef:
    """Reference to a declared model parameter."""

    name: str


@dataclass(frozen=True)
class UnaryOp:
    """Unary arithmetic operation (+ or -)."""

    op: Literal["+", "-"]
    operand: Expr


@dataclass(frozen=True)
class BinaryOp:
    """Binary arithmetic operation (+, -, *, /, ^)."""

    op: Literal["+", "-", "*", "/", "^"]
    left: Expr
    right: Expr


@dataclass(frozen=True)
class CallExpr:
    """Built-in mathematical function call (e.g., exp, log, sqrt)."""

    func: str
    args: tuple[Expr, ...]


Expr = Union[NumberLit, VarRef, ParamRef, UnaryOp, BinaryOp, CallExpr]


@dataclass(frozen=True)
class Equation:
    """Model equation of the form lhs = rhs."""

    lhs: Expr
    rhs: Expr
    raw_text: str = ""


@dataclass(frozen=True)
class ModelSpec:
    """Complete parsed and validated DSGE model specification."""

    endogenous: tuple[str, ...]
    exogenous: tuple[str, ...]
    parameters: tuple[str, ...]
    param_values: dict[str, float]
    equations: tuple[Equation, ...]
    initval: dict[str, float]


_PRECEDENCE: dict[str, int] = {
    "+": 1,
    "-": 1,
    "*": 2,
    "/": 2,
    "unary": 3,
    "^": 4,
}


def _expr_precedence(node: Expr) -> int:
    if isinstance(node, BinaryOp):
        return _PRECEDENCE[node.op]
    if isinstance(node, UnaryOp):
        return _PRECEDENCE["unary"]
    return 5


def format_expr(node: Expr) -> str:
    """Format an expression AST node as canonical human-readable DSL text."""
    if isinstance(node, NumberLit):
        if node.value == int(node.value) and abs(node.value) < 1e12:
            return f"{int(node.value)}.0" if "." not in repr(node.value) else repr(node.value)
        return repr(node.value)

    if isinstance(node, VarRef):
        if node.lead_lag == 0:
            return node.name
        sign = "+" if node.lead_lag > 0 else ""
        return f"{node.name}({sign}{node.lead_lag})"

    if isinstance(node, ParamRef):
        return node.name

    if isinstance(node, UnaryOp):
        inner = format_expr(node.operand)
        if isinstance(node.operand, BinaryOp) and _expr_precedence(node.operand) < _PRECEDENCE["unary"]:
            return f"{node.op}({inner})"
        if isinstance(node.operand, UnaryOp):
            return f"{node.op}({inner})"
        return f"{node.op}{inner}"

    if isinstance(node, BinaryOp):
        prec = _PRECEDENCE[node.op]
        left_str = format_expr(node.left)
        right_str = format_expr(node.right)

        left_prec = _expr_precedence(node.left)
        right_prec = _expr_precedence(node.right)

        if node.op == "^":
            if left_prec <= prec and isinstance(node.left, (BinaryOp, UnaryOp)):
                left_str = f"({left_str})"
            if right_prec < prec:
                right_str = f"({right_str})"
        else:
            if left_prec < prec:
                left_str = f"({left_str})"
            if right_prec < prec or (
                right_prec == prec and node.op in ("-", "/") and isinstance(node.right, BinaryOp)
            ):
                right_str = f"({right_str})"

        return f"{left_str} {node.op} {right_str}"

    if isinstance(node, CallExpr):
        args_str = ", ".join(format_expr(arg) for arg in node.args)
        return f"{node.func}({args_str})"

    raise TypeError(f"Unsupported AST node type: {type(node).__name__}")


def format_equation(eq: Equation) -> str:
    """Format a model equation AST node as 'lhs = rhs'."""
    return f"{format_expr(eq.lhs)} = {format_expr(eq.rhs)}"


def format_model(spec: ModelSpec) -> str:
    """Format an entire ModelSpec back into canonical DSL text."""
    lines: list[str] = []
    if spec.endogenous:
        lines.append(f"var {' '.join(spec.endogenous)};")
    if spec.exogenous:
        lines.append(f"varexo {' '.join(spec.exogenous)};")
    if spec.parameters:
        lines.append(f"parameters {' '.join(spec.parameters)};")
        for pname in spec.parameters:
            if pname in spec.param_values:
                lines.append(f"{pname} = {spec.param_values[pname]!r};")

    lines.append("")
    lines.append("model;")
    for eq in spec.equations:
        lines.append(f"    {format_equation(eq)};")
    lines.append("end;")

    if spec.initval:
        lines.append("")
        lines.append("initval;")
        for vname in spec.endogenous:
            if vname in spec.initval:
                lines.append(f"    {vname} = {spec.initval[vname]!r};")
        lines.append("end;")

    return "\n".join(lines) + "\n"
