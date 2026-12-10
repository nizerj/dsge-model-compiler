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
    """Built-in mathematical function call (e.g., exp, log, sqrt, pow)."""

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


@dataclass(frozen=True)
class IncidenceMatrix:
    """Lead/lag incidence matrix (-1, 0, +1) per equation for a DSGE model."""

    variables: tuple[str, ...]
    exogenous: tuple[str, ...]
    shifts: tuple[int, ...]
    lag: tuple[tuple[int, ...], ...]
    curr: tuple[tuple[int, ...], ...]
    lead: tuple[tuple[int, ...], ...]
    exo: tuple[tuple[int, ...], ...]
    summary: tuple[tuple[int, ...], ...]
    per_equation: tuple[dict[str, tuple[int, ...]], ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize the incidence matrix to a JSON-compatible dictionary."""
        return {
            "variables": list(self.variables),
            "exogenous": list(self.exogenous),
            "shifts": list(self.shifts),
            "lag": [list(row) for row in self.lag],
            "curr": [list(row) for row in self.curr],
            "lead": [list(row) for row in self.lead],
            "exo": [list(row) for row in self.exo],
            "summary": {
                "-1": list(self.summary[0]),
                "0": list(self.summary[1]),
                "+1": list(self.summary[2]),
            },
            "equations": [
                {
                    "equation": idx,
                    "lag": [v for j, v in enumerate(self.variables) if self.lag[idx][j]],
                    "curr": [v for j, v in enumerate(self.variables) if self.curr[idx][j]],
                    "lead": [v for j, v in enumerate(self.variables) if self.lead[idx][j]],
                    "exo": [e for k, e in enumerate(self.exogenous) if self.exo[idx][k]],
                    "by_variable": {v: list(shifts) for v, shifts in eq_map.items()},
                }
                for idx, eq_map in enumerate(self.per_equation)
            ],
        }


def _collect_var_refs(node: Expr, out: set[tuple[str, int]]) -> None:
    """Recursively collect (name, lead_lag) variable references from an expression AST."""
    if isinstance(node, VarRef):
        out.add((node.name, node.lead_lag))
        return
    if isinstance(node, UnaryOp):
        _collect_var_refs(node.operand, out)
        return
    if isinstance(node, BinaryOp):
        _collect_var_refs(node.left, out)
        _collect_var_refs(node.right, out)
        return
    if isinstance(node, CallExpr):
        for arg in node.args:
            _collect_var_refs(arg, out)
        return


def extract_incidence_matrix(spec: ModelSpec) -> IncidenceMatrix:
    """Extract the per-equation (-1, 0, +1) variable lead/lag incidence matrix."""
    endo_set = set(spec.endogenous)
    lag_rows: list[tuple[int, ...]] = []
    curr_rows: list[tuple[int, ...]] = []
    lead_rows: list[tuple[int, ...]] = []
    exo_rows: list[tuple[int, ...]] = []
    per_eq: list[dict[str, tuple[int, ...]]] = []

    for eq in spec.equations:
        refs: set[tuple[str, int]] = set()
        _collect_var_refs(eq.lhs, refs)
        _collect_var_refs(eq.rhs, refs)

        lag_rows.append(tuple(1 if (v, -1) in refs else 0 for v in spec.endogenous))
        curr_rows.append(tuple(1 if (v, 0) in refs else 0 for v in spec.endogenous))
        lead_rows.append(tuple(1 if (v, 1) in refs else 0 for v in spec.endogenous))
        exo_rows.append(tuple(1 if (e, 0) in refs else 0 for e in spec.exogenous))

        by_var: dict[str, list[int]] = {}
        for name, shift in refs:
            if name in endo_set:
                by_var.setdefault(name, []).append(shift)
        eq_map = {
            v: tuple(sorted(by_var[v]))
            for v in spec.endogenous
            if v in by_var
        }
        per_eq.append(eq_map)

    n_var = len(spec.endogenous)
    summary = (
        tuple(1 if any(row[j] for row in lag_rows) else 0 for j in range(n_var)),
        tuple(1 if any(row[j] for row in curr_rows) else 0 for j in range(n_var)),
        tuple(1 if any(row[j] for row in lead_rows) else 0 for j in range(n_var)),
    )

    return IncidenceMatrix(
        variables=spec.endogenous,
        exogenous=spec.exogenous,
        shifts=(-1, 0, 1),
        lag=tuple(lag_rows),
        curr=tuple(curr_rows),
        lead=tuple(lead_rows),
        exo=tuple(exo_rows),
        summary=summary,
        per_equation=tuple(per_eq),
    )
