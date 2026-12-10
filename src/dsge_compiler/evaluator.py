"""AST expression evaluation, steady-state residual/Jacobian checks, and baseline IRF preview."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple

import numpy as np

from .ast_nodes import (
    BinaryOp,
    CallExpr,
    Expr,
    ModelSpec,
    NumberLit,
    ParamRef,
    UnaryOp,
    VarRef,
    format_equation,
)


class EvaluationError(ValueError):
    """Raised when evaluating a DSGE AST expression or model fails."""


class Jacobians(NamedTuple):
    """Central finite-difference Jacobian blocks for F(x_{t-1}, x_t, x_{t+1}, e_t) = 0."""

    J_lag: np.ndarray
    J_curr: np.ndarray
    J_lead: np.ndarray
    J_exo: np.ndarray


@dataclass(frozen=True)
class EquationResidual:
    """Per-equation steady-state residual summary."""

    index: int
    raw_text: str
    formatted: str
    residual: float


@dataclass(frozen=True)
class SteadyStateReport:
    """Diagnostic summary of steady-state residuals and Jacobian ranks."""

    passed: bool
    tol: float
    residuals: np.ndarray
    max_abs_residual: float
    l2_norm: float
    jacobians: Jacobians
    curr_jacobian_rank: int
    static_jacobian_rank: int
    equation_diagnostics: tuple[EquationResidual, ...]


@dataclass(frozen=True)
class IRFPreview:
    """Baseline linearized impulse response preview prior to QZ/Klein saddle-path solving."""

    shock: str
    horizon: int
    shock_size: float
    variables: tuple[str, ...]
    responses: dict[str, list[float]]
    is_baseline_preview: bool = True
    note: str = (
        "Baseline linearized impact/AR(1) preview from contemporaneous and lag "
        "Jacobians (prior to QZ/Klein saddle-path solving)."
    )


def eval_expr(node: Expr, env: Mapping[Any, float]) -> float:
    """Evaluate an expression AST node against a variable/parameter environment."""
    if isinstance(node, NumberLit):
        return float(node.value)

    if isinstance(node, ParamRef):
        if node.name not in env:
            raise EvaluationError(f"Missing parameter value for '{node.name}'")
        return float(env[node.name])

    if isinstance(node, VarRef):
        key = (node.name, node.lead_lag)
        if key in env:
            return float(env[key])
        if node.name in env:
            return float(env[node.name])
        raise EvaluationError(
            f"Missing variable value for '{node.name}' at shift {node.lead_lag}"
        )

    if isinstance(node, UnaryOp):
        operand = eval_expr(node.operand, env)
        return operand if node.op == "+" else -operand

    if isinstance(node, BinaryOp):
        left = eval_expr(node.left, env)
        right = eval_expr(node.right, env)
        if node.op == "+":
            result = left + right
        elif node.op == "-":
            result = left - right
        elif node.op == "*":
            result = left * right
        elif node.op == "/":
            if right == 0.0:
                raise EvaluationError("Division by zero during AST evaluation")
            result = left / right
        elif node.op == "^":
            if left == 0.0 and right < 0.0:
                raise EvaluationError("Zero raised to a negative power")
            if left < 0.0 and not float(right).is_integer():
                raise EvaluationError(
                    f"Negative base ({left}) raised to non-integer exponent ({right})"
                )
            try:
                result = float(left**right)
            except (OverflowError, ValueError, ZeroDivisionError) as exc:
                raise EvaluationError(f"Power evaluation error: {exc}") from exc
        else:
            raise EvaluationError(f"Unsupported binary operator '{node.op}'")

        if not math.isfinite(result):
            raise EvaluationError("Non-finite arithmetic result")
        return result

    if isinstance(node, CallExpr):
        if len(node.args) != 1:
            raise EvaluationError(
                f"Function '{node.func}' expected 1 argument, got {len(node.args)}"
            )
        arg = eval_expr(node.args[0], env)
        if node.func == "exp":
            try:
                result = math.exp(arg)
            except OverflowError as exc:
                raise EvaluationError(f"exp({arg}) overflow") from exc
        elif node.func == "log":
            if arg <= 0.0:
                raise EvaluationError(f"log() domain error for argument {arg}")
            result = math.log(arg)
        elif node.func == "sqrt":
            if arg < 0.0:
                raise EvaluationError(f"sqrt() domain error for argument {arg}")
            result = math.sqrt(arg)
        else:
            raise EvaluationError(f"Unsupported function '{node.func}'")

        if not math.isfinite(result):
            raise EvaluationError(f"Non-finite result from {node.func}({arg})")
        return result

    raise EvaluationError(f"Unsupported AST node type: {type(node).__name__}")


def _build_env(
    spec: ModelSpec,
    values: Mapping[str, float] | None,
    shock_values: Mapping[str, float] | None,
    lag_values: Mapping[str, float] | None,
    lead_values: Mapping[str, float] | None,
) -> dict[Any, float]:
    missing_params = [p for p in spec.parameters if p not in spec.param_values]
    if missing_params:
        raise EvaluationError(
            f"Missing parameter assignment(s): {', '.join(missing_params)}"
        )

    base = dict(spec.initval)
    if values is not None:
        base.update(values)

    for v in spec.endogenous:
        if v not in base:
            raise EvaluationError(f"Missing steady-state value for variable '{v}'")

    lag = base if lag_values is None else {**base, **lag_values}
    lead = base if lead_values is None else {**base, **lead_values}
    shocks = {e: 0.0 for e in spec.exogenous}
    if shock_values is not None:
        shocks.update(shock_values)

    env: dict[Any, float] = {}
    env.update(spec.param_values)
    for e, sval in shocks.items():
        env[e] = float(sval)
        env[(e, 0)] = float(sval)
    for v in spec.endogenous:
        env[v] = float(base[v])
        env[(v, -1)] = float(lag[v])
        env[(v, 0)] = float(base[v])
        env[(v, 1)] = float(lead[v])
    return env


def evaluate_residuals(
    spec: ModelSpec,
    values: Mapping[str, float] | None = None,
    shock_values: Mapping[str, float] | None = None,
    lag_values: Mapping[str, float] | None = None,
    lead_values: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Evaluate per-equation residuals (lhs - rhs) at the supplied state and shocks."""
    env = _build_env(spec, values, shock_values, lag_values, lead_values)
    residuals = np.empty(len(spec.equations), dtype=np.float64)
    for idx, eq in enumerate(spec.equations):
        residuals[idx] = eval_expr(eq.lhs, env) - eval_expr(eq.rhs, env)
    return residuals


def finite_diff_jacobian(
    spec: ModelSpec,
    values: Mapping[str, float] | None = None,
    shock_values: Mapping[str, float] | None = None,
    eps: float = 1e-6,
) -> Jacobians:
    """Compute central finite-difference Jacobians (J_lag, J_curr, J_lead, J_exo)."""
    if eps <= 0.0:
        raise EvaluationError(f"Finite-difference step eps must be positive, got {eps}")

    n_eq = len(spec.equations)
    n_var = len(spec.endogenous)
    n_exo = len(spec.exogenous)

    base = dict(spec.initval)
    if values is not None:
        base.update(values)
    shocks = {e: 0.0 for e in spec.exogenous}
    if shock_values is not None:
        shocks.update(shock_values)

    j_lag = np.zeros((n_eq, n_var), dtype=np.float64)
    j_curr = np.zeros((n_eq, n_var), dtype=np.float64)
    j_lead = np.zeros((n_eq, n_var), dtype=np.float64)
    j_exo = np.zeros((n_eq, n_exo), dtype=np.float64)

    inv_2eps = 1.0 / (2.0 * eps)

    for j, var_name in enumerate(spec.endogenous):
        x0 = float(base[var_name])

        r_plus = evaluate_residuals(
            spec, values=base, shock_values=shocks, lag_values={var_name: x0 + eps}
        )
        r_minus = evaluate_residuals(
            spec, values=base, shock_values=shocks, lag_values={var_name: x0 - eps}
        )
        j_lag[:, j] = (r_plus - r_minus) * inv_2eps

        curr_plus = dict(base)
        curr_plus[var_name] = x0 + eps
        curr_minus = dict(base)
        curr_minus[var_name] = x0 - eps
        r_plus = evaluate_residuals(
            spec,
            values=curr_plus,
            shock_values=shocks,
            lag_values=base,
            lead_values=base,
        )
        r_minus = evaluate_residuals(
            spec,
            values=curr_minus,
            shock_values=shocks,
            lag_values=base,
            lead_values=base,
        )
        j_curr[:, j] = (r_plus - r_minus) * inv_2eps

        r_plus = evaluate_residuals(
            spec, values=base, shock_values=shocks, lead_values={var_name: x0 + eps}
        )
        r_minus = evaluate_residuals(
            spec, values=base, shock_values=shocks, lead_values={var_name: x0 - eps}
        )
        j_lead[:, j] = (r_plus - r_minus) * inv_2eps

    for k, exo_name in enumerate(spec.exogenous):
        e0 = float(shocks[exo_name])
        shocks_plus = dict(shocks)
        shocks_plus[exo_name] = e0 + eps
        shocks_minus = dict(shocks)
        shocks_minus[exo_name] = e0 - eps
        r_plus = evaluate_residuals(spec, values=base, shock_values=shocks_plus)
        r_minus = evaluate_residuals(spec, values=base, shock_values=shocks_minus)
        j_exo[:, k] = (r_plus - r_minus) * inv_2eps

    return Jacobians(J_lag=j_lag, J_curr=j_curr, J_lead=j_lead, J_exo=j_exo)


def check_steady_state(
    spec: ModelSpec,
    values: Mapping[str, float] | None = None,
    tol: float = 1e-8,
    eps: float = 1e-6,
) -> SteadyStateReport:
    """Compute steady-state residuals, Jacobian blocks, and rank diagnostics."""
    residuals = evaluate_residuals(spec, values=values)
    jacs = finite_diff_jacobian(spec, values=values, eps=eps)

    max_abs = float(np.max(np.abs(residuals))) if residuals.size else 0.0
    l2_norm = float(np.linalg.norm(residuals))
    curr_rank = int(np.linalg.matrix_rank(jacs.J_curr)) if jacs.J_curr.size else 0
    static_jac = jacs.J_lag + jacs.J_curr + jacs.J_lead
    static_rank = int(np.linalg.matrix_rank(static_jac)) if static_jac.size else 0

    diagnostics = tuple(
        EquationResidual(
            index=i,
            raw_text=eq.raw_text or format_equation(eq),
            formatted=format_equation(eq),
            residual=float(residuals[i]),
        )
        for i, eq in enumerate(spec.equations)
    )

    return SteadyStateReport(
        passed=max_abs <= tol,
        tol=tol,
        residuals=residuals,
        max_abs_residual=max_abs,
        l2_norm=l2_norm,
        jacobians=jacs,
        curr_jacobian_rank=curr_rank,
        static_jacobian_rank=static_rank,
        equation_diagnostics=diagnostics,
    )


def _solve_linear_system(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve matrix @ x = rhs, falling back to least-squares if matrix is singular."""
    n = matrix.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if np.linalg.matrix_rank(matrix) == n:
        return np.linalg.solve(matrix, rhs)
    solution, _, _, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
    return solution


def preview_irf(
    spec: ModelSpec,
    shock_name: str,
    horizon: int = 24,
    shock_size: float = 0.01,
    values: Mapping[str, float] | None = None,
) -> IRFPreview:
    """Generate a baseline diagnostic IRF preview from contemporaneous and lag Jacobians."""
    if shock_name not in spec.exogenous:
        raise EvaluationError(
            f"Unknown exogenous shock '{shock_name}'; declared shocks: {spec.exogenous}"
        )
    if horizon < 0:
        raise EvaluationError(f"IRF horizon must be non-negative, got {horizon}")

    jacs = finite_diff_jacobian(spec, values=values)
    shock_idx = spec.exogenous.index(shock_name)
    n_var = len(spec.endogenous)

    trajectory = np.zeros((horizon + 1, n_var), dtype=np.float64)
    impact_rhs = -jacs.J_exo[:, shock_idx] * float(shock_size)
    trajectory[0] = _solve_linear_system(jacs.J_curr, impact_rhs)

    for t in range(1, horizon + 1):
        lag_rhs = -jacs.J_lag @ trajectory[t - 1]
        trajectory[t] = _solve_linear_system(jacs.J_curr, lag_rhs)

    responses = {
        var_name: [float(trajectory[t, i]) for t in range(horizon + 1)]
        for i, var_name in enumerate(spec.endogenous)
    }

    return IRFPreview(
        shock=shock_name,
        horizon=horizon,
        shock_size=float(shock_size),
        variables=spec.endogenous,
        responses=responses,
    )
