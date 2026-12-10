"""AST expression evaluation, steady-state residual/Jacobian checks, and baseline IRF preview."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, replace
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
    """Central finite-difference Jacobian blocks for F(x_{t-1}, x_t, x_{t+1}, e_t) = 0.

    Linearized form: A * E_t[x_{t+1}] + B * x_t + C * x_{t-1} + D * e_t = 0.
    """

    J_lag: np.ndarray
    J_curr: np.ndarray
    J_lead: np.ndarray
    J_exo: np.ndarray

    @property
    def A(self) -> np.ndarray:
        """Lead Jacobian dF / dx_{t+1}."""
        return self.J_lead

    @property
    def B(self) -> np.ndarray:
        """Contemporaneous Jacobian dF / dx_t."""
        return self.J_curr

    @property
    def C(self) -> np.ndarray:
        """Lag Jacobian dF / dx_{t-1}."""
        return self.J_lag

    @property
    def D(self) -> np.ndarray:
        """Exogenous shock Jacobian dF / de_t."""
        return self.J_exo

    @property
    def dimensions(self) -> dict[str, tuple[int, int]]:
        """Dimensions of A, B, C, D and legacy J_* Jacobian blocks."""
        return {
            "A": self.J_lead.shape,
            "B": self.J_curr.shape,
            "C": self.J_lag.shape,
            "D": self.J_exo.shape,
            "J_lag": self.J_lag.shape,
            "J_curr": self.J_curr.shape,
            "J_lead": self.J_lead.shape,
            "J_exo": self.J_exo.shape,
        }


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
class SteadyStateSolution:
    """Result of damped Newton-Raphson steady-state root finding."""

    converged: bool
    values: dict[str, float]
    vector: np.ndarray
    residuals: np.ndarray
    max_abs_residual: float
    l2_norm: float
    iterations: int
    tol: float
    message: str
    jacobians: Jacobians | None = None


@dataclass(frozen=True)
class BlanchardKahnReport:
    """Generalized-eigenvalue Blanchard-Kahn saddle-path stability diagnostics."""

    satisfied: bool
    status: str
    n_stable: int
    n_unstable: int
    n_unstable_finite: int
    n_infinite: int
    n_forward: int
    n_predetermined: int
    n_static: int
    n_dynamic: int
    tol: float
    eigenvalues: tuple[complex, ...]
    moduli: tuple[float, ...]
    message: str


@dataclass(frozen=True)
class IRFPreview:
    """Baseline linearized AR(1) impulse response preview prior to QZ/Klein saddle-path solving."""

    shock: str
    horizon: int
    shock_size: float
    variables: tuple[str, ...]
    responses: dict[str, list[float]]
    is_baseline_preview: bool = True
    persistence: float = 0.0
    note: str = (
        "Baseline linearized impact/AR(1) preview from contemporaneous and lag "
        "Jacobians (prior to QZ/Klein saddle-path solving)."
    )


def _eval_power(base: float, exponent: float, *, context: str = "power") -> float:
    """Evaluate base ** exponent with explicit domain and finiteness checks."""
    if base == 0.0 and exponent < 0.0:
        raise EvaluationError(f"Zero raised to a negative power in {context}")
    if base < 0.0 and not float(exponent).is_integer():
        raise EvaluationError(
            f"Negative base ({base}) raised to non-integer exponent ({exponent}) in {context}"
        )
    try:
        result = float(base**exponent)
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise EvaluationError(f"Power evaluation error in {context}: {exc}") from exc
    if not math.isfinite(result):
        raise EvaluationError(f"Non-finite power result in {context}")
    return result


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
            result = _eval_power(left, right, context="'^' operator")
        else:
            raise EvaluationError(f"Unsupported binary operator '{node.op}'")

        if not math.isfinite(result):
            raise EvaluationError("Non-finite arithmetic result")
        return result

    if isinstance(node, CallExpr):
        if node.func == "pow":
            if len(node.args) != 2:
                raise EvaluationError(
                    f"Function 'pow' expected 2 arguments, got {len(node.args)}"
                )
            base = eval_expr(node.args[0], env)
            exponent = eval_expr(node.args[1], env)
            return _eval_power(base, exponent, context="pow()")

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


def _eval_steady_vec(spec: ModelSpec, x_vec: np.ndarray) -> np.ndarray:
    """Evaluate steady-state residuals F(x, x, x, 0) from an endogenous vector."""
    val_map = {name: float(x_vec[i]) for i, name in enumerate(spec.endogenous)}
    return evaluate_residuals(spec, values=val_map)


def _static_finite_diff_jacobian(
    spec: ModelSpec,
    x_vec: np.ndarray,
    r_curr: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Compute central-difference static Jacobian dF(x, x, x, 0) / dx with domain fallbacks."""
    n_eq = len(spec.equations)
    n_var = len(spec.endogenous)
    jac = np.zeros((n_eq, n_var), dtype=np.float64)
    inv_2eps = 1.0 / (2.0 * eps)
    inv_eps = 1.0 / eps

    for j in range(n_var):
        x_plus = x_vec.copy()
        x_plus[j] += eps
        x_minus = x_vec.copy()
        x_minus[j] -= eps

        plus_err = False
        minus_err = False
        try:
            r_plus = _eval_steady_vec(spec, x_plus)
        except EvaluationError:
            plus_err = True
            r_plus = r_curr

        try:
            r_minus = _eval_steady_vec(spec, x_minus)
        except EvaluationError:
            minus_err = True
            r_minus = r_curr

        if not plus_err and not minus_err:
            jac[:, j] = (r_plus - r_minus) * inv_2eps
        elif not plus_err:
            jac[:, j] = (r_plus - r_curr) * inv_eps
        elif not minus_err:
            jac[:, j] = (r_curr - r_minus) * inv_eps
        else:
            raise EvaluationError(
                f"Cannot differentiate around variable '{spec.endogenous[j]}' due to domain error"
            )
    return jac


def _compute_newton_step(jac: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Compute Newton search direction with Levenberg-Marquardt fallback for ill-conditioned J."""
    n = jac.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    cond = float(np.linalg.cond(jac))
    if math.isfinite(cond) and cond < 1e12:
        return np.linalg.solve(jac, -residuals)
    mu = 1e-8 * max(1.0, float(np.linalg.norm(jac, ord="fro") ** 2))
    return np.linalg.solve(jac.T @ jac + mu * np.eye(n), -(jac.T @ residuals))


def solve_steady_state(
    spec: ModelSpec,
    initial_guess: Mapping[str, float] | None = None,
    tol: float = 1e-10,
    max_iter: int = 100,
    eps: float = 1e-6,
    damping: float = 1.0,
) -> SteadyStateSolution:
    """Solve F(x, x, x, 0) = 0 using damped Newton-Raphson with backtracking line search."""
    if tol <= 0.0:
        raise EvaluationError(f"Tolerance must be positive, got {tol}")
    if max_iter < 1:
        raise EvaluationError(f"max_iter must be >= 1, got {max_iter}")
    if eps <= 0.0:
        raise EvaluationError(f"Finite-difference step eps must be positive, got {eps}")
    if not (0.0 < damping <= 1.0):
        raise EvaluationError(f"Initial damping factor must be in (0, 1], got {damping}")

    missing_params = [p for p in spec.parameters if p not in spec.param_values]
    if missing_params:
        raise EvaluationError(
            f"Missing parameter assignment(s): {', '.join(missing_params)}"
        )

    n_var = len(spec.endogenous)
    if n_var == 0:
        empty = np.zeros((0,), dtype=np.float64)
        return SteadyStateSolution(
            converged=True,
            values={},
            vector=empty,
            residuals=empty,
            max_abs_residual=0.0,
            l2_norm=0.0,
            iterations=0,
            tol=tol,
            message="No endogenous variables to solve",
            jacobians=finite_diff_jacobian(spec, values={}, eps=eps),
        )

    guess = dict(spec.initval)
    if initial_guess is not None:
        guess.update(initial_guess)
    for var_name in spec.endogenous:
        if var_name not in guess:
            raise EvaluationError(f"Missing initial guess for variable '{var_name}'")

    x = np.array([float(guess[v]) for v in spec.endogenous], dtype=np.float64)
    r = _eval_steady_vec(spec, x)

    best_x = x.copy()
    best_r = r.copy()
    best_norm = float(np.linalg.norm(r))

    max_abs = float(np.max(np.abs(r)))
    if max_abs <= tol:
        ss_values = {v: float(x[i]) for i, v in enumerate(spec.endogenous)}
        return SteadyStateSolution(
            converged=True,
            values=ss_values,
            vector=x,
            residuals=r,
            max_abs_residual=max_abs,
            l2_norm=best_norm,
            iterations=0,
            tol=tol,
            message="Initial guess already satisfies steady-state tolerance",
            jacobians=finite_diff_jacobian(spec, values=ss_values, eps=eps),
        )

    converged = False
    iters_done = 0
    message = f"Did not converge within {max_iter} iterations"

    for iteration in range(1, max_iter + 1):
        iters_done = iteration
        jac = _static_finite_diff_jacobian(spec, x, r, eps)
        r_norm = float(np.linalg.norm(r))
        phi = 0.5 * r_norm * r_norm
        grad_phi = jac.T @ r

        dx = _compute_newton_step(jac, r)
        slope = float(grad_phi @ dx)
        if not math.isfinite(slope) or slope >= 0.0:
            mu = max(1e-6, 1e-4 * float(np.linalg.norm(jac, ord="fro") ** 2))
            dx = np.linalg.solve(jac.T @ jac + mu * np.eye(n_var), -grad_phi)
            slope = float(grad_phi @ dx)

        step = float(damping)
        accepted = False
        for _ in range(35):
            x_trial = x + step * dx
            try:
                r_trial = _eval_steady_vec(spec, x_trial)
            except EvaluationError:
                step *= 0.5
                continue

            trial_norm = float(np.linalg.norm(r_trial))
            trial_phi = 0.5 * trial_norm * trial_norm
            if math.isfinite(trial_phi) and (
                trial_phi <= phi + 1e-4 * step * slope or trial_norm < r_norm
            ):
                x = x_trial
                r = r_trial
                accepted = True
                break
            step *= 0.5

        if not accepted:
            lm_accepted = False
            jac_fro_sq = float(np.linalg.norm(jac, ord="fro") ** 2)
            for mu_scale in (1e-4, 1e-2, 1.0, 100.0):
                mu = mu_scale * max(1.0, jac_fro_sq)
                dx_lm = np.linalg.solve(jac.T @ jac + mu * np.eye(n_var), -grad_phi)
                for step_lm in (1.0, 0.5, 0.25, 0.1, 0.01):
                    x_trial = x + step_lm * dx_lm
                    try:
                        r_trial = _eval_steady_vec(spec, x_trial)
                    except EvaluationError:
                        continue
                    trial_norm = float(np.linalg.norm(r_trial))
                    if math.isfinite(trial_norm) and trial_norm < r_norm:
                        x = x_trial
                        r = r_trial
                        lm_accepted = True
                        break
                if lm_accepted:
                    break
            if not lm_accepted:
                message = (
                    f"Line search stalled at iteration {iteration} "
                    f"(max |residual|={float(np.max(np.abs(r))):.3e})"
                )
                break

        curr_norm = float(np.linalg.norm(r))
        if curr_norm < best_norm:
            best_norm = curr_norm
            best_x = x.copy()
            best_r = r.copy()

        max_abs = float(np.max(np.abs(r)))
        if max_abs <= tol:
            converged = True
            message = f"Converged in {iteration} iteration(s)"
            break

    ss_values = {v: float(best_x[i]) for i, v in enumerate(spec.endogenous)}
    try:
        jacs: Jacobians | None = finite_diff_jacobian(spec, values=ss_values, eps=eps)
    except EvaluationError:
        jacs = None

    return SteadyStateSolution(
        converged=converged,
        values=ss_values,
        vector=best_x,
        residuals=best_r,
        max_abs_residual=float(np.max(np.abs(best_r))),
        l2_norm=best_norm,
        iterations=iters_done,
        tol=tol,
        message=message,
        jacobians=jacs,
    )


def _deflate_and_solve_pencil(
    M: np.ndarray,
    N: np.ndarray,
    scale: float,
) -> tuple[tuple[complex, ...], int, bool]:
    """Extract finite generalized eigenvalues of M * v = lambda * N * v via SVD deflation."""
    k = M.shape[0]
    n_inf = 0

    while True:
        if k == 0:
            return (), n_inf, False

        U, s, Vt = np.linalg.svd(N, full_matrices=True)
        tol_n = max(scale, float(s[0]) if s.size else 0.0) * k * 1e-10
        r = int(np.sum(s > tol_n))

        if r == k:
            m_tilde = U.T @ M @ Vt.T
            eigvals = np.linalg.eigvals((1.0 / s)[:, None] * m_tilde)
            return tuple(complex(z) for z in eigvals), n_inf, False

        if r == 0:
            s_m = np.linalg.svd(M, compute_uv=False)
            tol_m = max(scale, float(s_m[0]) if s_m.size else 0.0) * k * 1e-10
            rank_m = int(np.sum(s_m > tol_m))
            if rank_m < k:
                return (), n_inf, True
            return (), n_inf + k, False

        m_t = U.T @ M @ Vt.T
        s1 = s[:r]
        m = k - r
        m11 = m_t[:r, :r]
        m12 = m_t[:r, r:]
        m21 = m_t[r:, :r]
        m22 = m_t[r:, r:]

        u2, s2, vt2 = np.linalg.svd(m22, full_matrices=True)
        tol_2 = max(scale, float(s2[0]) if s2.size else 0.0) * m * 1e-10
        r2 = int(np.sum(s2 > tol_2))

        if r2 == m:
            m22_inv_m21 = vt2.T @ ((1.0 / s2)[:, None] * (u2.T @ m21))
            m_schur = m11 - m12 @ m22_inv_m21
            eigvals = np.linalg.eigvals((1.0 / s1)[:, None] * m_schur)
            return tuple(complex(z) for z in eigvals), n_inf + m, False

        p = m - r2
        if r2 > 0:
            u2_a = u2[:, :r2]
            u2_b = u2[:, r2:]
            v2_a = vt2[:r2, :].T
            v2_b = vt2[r2:, :].T
            m12_a = m12 @ v2_a
            m12_b = m12 @ v2_b
            m21_a = u2_a.T @ m21
            m21_b = u2_b.T @ m21
            a11 = m11 - m12_a @ ((1.0 / s2[:r2])[:, None] * m21_a)
            a12 = m12_b
            a21 = m21_b
        else:
            a11 = m11
            a12 = m12
            a21 = m21

        if r < p:
            return (), n_inf, True

        ub, sb, _ = np.linalg.svd(a12, full_matrices=True)
        _, sa, vta = np.linalg.svd(a21, full_matrices=True)
        tol_b = max(scale, float(sb[0]) if sb.size else 0.0) * max(r, p) * 1e-10
        tol_a = max(scale, float(sa[0]) if sa.size else 0.0) * max(r, p) * 1e-10
        rank_b = int(np.sum(sb > tol_b))
        rank_a = int(np.sum(sa > tol_a))
        if rank_b < p or rank_a < p:
            return (), n_inf, True

        ub2 = ub[:, p:]
        va2 = vta[p:, :].T
        M = ub2.T @ a11 @ va2
        N = ub2.T @ (s1[:, None] * va2)
        n_inf += r2 + 2 * p
        k = r - p


def blanchard_kahn_check(
    spec: ModelSpec,
    values: Mapping[str, float] | None = None,
    jacs: Jacobians | None = None,
    unit_root_tol: float = 1e-7,
) -> BlanchardKahnReport:
    """Count stable vs unstable generalized eigenvalues and verify Blanchard-Kahn conditions."""
    if unit_root_tol < 0.0:
        raise EvaluationError(f"unit_root_tol must be non-negative, got {unit_root_tol}")

    if jacs is None:
        jacs = finite_diff_jacobian(spec, values=values)

    A, B, C = jacs.A, jacs.B, jacs.C
    n = len(spec.endogenous)
    if n == 0:
        return BlanchardKahnReport(
            satisfied=True,
            status="determinate",
            n_stable=0,
            n_unstable=0,
            n_unstable_finite=0,
            n_infinite=0,
            n_forward=0,
            n_predetermined=0,
            n_static=0,
            n_dynamic=0,
            tol=unit_root_tol,
            eigenvalues=(),
            moduli=(),
            message="No endogenous variables; trivially determinate",
        )

    max_entry = max(
        1.0,
        float(np.max(np.abs(A))) if A.size else 0.0,
        float(np.max(np.abs(B))) if B.size else 0.0,
        float(np.max(np.abs(C))) if C.size else 0.0,
    )
    zero_tol = max_entry * 1e-11

    is_lag = [bool(np.any(np.abs(C[:, j]) > zero_tol)) for j in range(n)]
    is_lead = [bool(np.any(np.abs(A[:, j]) > zero_tol)) for j in range(n)]

    static_idx = [j for j in range(n) if not is_lag[j] and not is_lead[j]]
    pred_idx = [j for j in range(n) if is_lag[j] and not is_lead[j]]
    both_idx = [j for j in range(n) if is_lag[j] and is_lead[j]]
    lead_idx = [j for j in range(n) if not is_lag[j] and is_lead[j]]

    n_s = len(static_idx)
    n_p = len(pred_idx)
    n_m = len(both_idx)
    n_f = len(lead_idx)
    n_forward = n_f + n_m
    n_predetermined = n_p + n_m
    n_dyn = n_p + 2 * n_m + n_f

    if n_s > 0:
        b_static = B[:, static_idx]
        u_s, s_s, _ = np.linalg.svd(b_static, full_matrices=True)
        rank_s = int(np.sum(s_s > max_entry * max(n, n_s) * 1e-10))
        if rank_s < n_s:
            return BlanchardKahnReport(
                satisfied=False,
                status="singular",
                n_stable=0,
                n_unstable=0,
                n_unstable_finite=0,
                n_infinite=0,
                n_forward=n_forward,
                n_predetermined=n_predetermined,
                n_static=n_s,
                n_dynamic=n_dyn,
                tol=unit_root_tol,
                eigenvalues=(),
                moduli=(),
                message="Static block Jacobian is rank-deficient; model pencil is singular",
            )
        u_dyn = u_s[:, n_s:]
    else:
        u_dyn = np.eye(n, dtype=np.float64)

    if n_dyn == 0:
        return BlanchardKahnReport(
            satisfied=True,
            status="determinate",
            n_stable=0,
            n_unstable=0,
            n_unstable_finite=0,
            n_infinite=0,
            n_forward=0,
            n_predetermined=0,
            n_static=n_s,
            n_dynamic=0,
            tol=unit_root_tol,
            eigenvalues=(),
            moduli=(),
            message="Purely static non-singular system; unique static equilibrium",
        )

    n_eq_dyn = n - n_s
    a_r = u_dyn.T @ A
    b_r = u_dyn.T @ B
    c_r = u_dyn.T @ C

    c_p = slice(0, n_p)
    c_bm = slice(n_p, n_p + n_m)
    c_bt = slice(n_p + n_m, n_p + 2 * n_m)
    c_l = slice(n_p + 2 * n_m, n_dyn)

    d_dyn = np.zeros((n_dyn, n_dyn), dtype=np.float64)
    e_dyn = np.zeros((n_dyn, n_dyn), dtype=np.float64)

    if n_p > 0:
        d_dyn[:n_eq_dyn, c_p] = b_r[:, pred_idx]
        e_dyn[:n_eq_dyn, c_p] = -c_r[:, pred_idx]
    if n_m > 0:
        d_dyn[:n_eq_dyn, c_bt] = a_r[:, both_idx]
        e_dyn[:n_eq_dyn, c_bm] = -c_r[:, both_idx]
        e_dyn[:n_eq_dyn, c_bt] = -b_r[:, both_idx]
        d_dyn[n_eq_dyn:, c_bm] = np.eye(n_m, dtype=np.float64)
        e_dyn[n_eq_dyn:, c_bt] = np.eye(n_m, dtype=np.float64)
    if n_f > 0:
        d_dyn[:n_eq_dyn, c_l] = a_r[:, lead_idx]
        e_dyn[:n_eq_dyn, c_l] = -b_r[:, lead_idx]

    pencil_scale = max(
        1.0,
        float(np.linalg.norm(d_dyn, ord=2)),
        float(np.linalg.norm(e_dyn, ord=2)),
    )
    finite_eigs, n_inf, is_singular = _deflate_and_solve_pencil(e_dyn, d_dyn, pencil_scale)
    sorted_eigs = tuple(
        sorted(finite_eigs, key=lambda z: (abs(z), z.real, z.imag))
    )
    moduli = tuple(float(abs(z)) for z in sorted_eigs)

    cutoff = 1.0 + unit_root_tol
    n_stable = sum(1 for m in moduli if m <= cutoff)
    n_unstable_finite = sum(1 for m in moduli if m > cutoff)
    n_unstable = n_unstable_finite + n_inf

    if is_singular:
        status = "singular"
        satisfied = False
        message = "Dynamic linear pencil is algebraically singular"
    elif n_unstable == n_forward:
        status = "determinate"
        satisfied = True
        message = (
            f"Blanchard-Kahn condition satisfied: {n_unstable} unstable root(s) "
            f"({n_unstable_finite} finite, {n_inf} infinite) == {n_forward} forward variable(s)"
        )
    elif n_unstable < n_forward:
        status = "indeterminate"
        satisfied = False
        message = (
            f"Indeterminacy (multiple equilibria): {n_unstable} unstable root(s) "
            f"< {n_forward} forward variable(s)"
        )
    else:
        status = "explosive"
        satisfied = False
        message = (
            f"No stable equilibrium (explosive): {n_unstable} unstable root(s) "
            f"> {n_forward} forward variable(s)"
        )

    return BlanchardKahnReport(
        satisfied=satisfied,
        status=status,
        n_stable=n_stable,
        n_unstable=n_unstable,
        n_unstable_finite=n_unstable_finite,
        n_infinite=n_inf,
        n_forward=n_forward,
        n_predetermined=n_predetermined,
        n_static=n_s,
        n_dynamic=n_dyn,
        tol=unit_root_tol,
        eigenvalues=sorted_eigs,
        moduli=moduli,
        message=message,
    )


def generate_ar1_irf(
    spec: ModelSpec,
    shock_name: str,
    horizon: int = 24,
    shock_size: float = 0.01,
    persistence: float = 0.0,
    values: Mapping[str, float] | None = None,
    jacs: Jacobians | None = None,
) -> IRFPreview:
    """Generate a prototype AR(1) impulse response using contemporaneous and lag Jacobians."""
    if shock_name not in spec.exogenous:
        raise EvaluationError(
            f"Unknown exogenous shock '{shock_name}'; declared shocks: {spec.exogenous}"
        )
    if horizon < 0:
        raise EvaluationError(f"IRF horizon must be non-negative, got {horizon}")
    if not math.isfinite(persistence):
        raise EvaluationError(f"AR(1) persistence must be finite, got {persistence}")

    if jacs is None:
        jacs = finite_diff_jacobian(spec, values=values)
    shock_idx = spec.exogenous.index(shock_name)
    n_var = len(spec.endogenous)

    trajectory = np.zeros((horizon + 1, n_var), dtype=np.float64)
    exo_col = jacs.D[:, shock_idx]
    impact_rhs = -exo_col * float(shock_size)
    trajectory[0] = _solve_linear_system(jacs.B, impact_rhs)

    for t in range(1, horizon + 1):
        rhs = -jacs.C @ trajectory[t - 1]
        if persistence != 0.0:
            rhs = rhs - exo_col * (float(shock_size) * (float(persistence) ** t))
        trajectory[t] = _solve_linear_system(jacs.B, rhs)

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
        persistence=float(persistence),
    )


def preview_irf(
    spec: ModelSpec,
    shock_name: str,
    horizon: int = 24,
    shock_size: float = 0.01,
    values: Mapping[str, float] | None = None,
    persistence: float = 0.0,
) -> IRFPreview:
    """Generate a baseline diagnostic IRF preview from contemporaneous and lag Jacobians."""
    return generate_ar1_irf(
        spec,
        shock_name=shock_name,
        horizon=horizon,
        shock_size=shock_size,
        persistence=persistence,
        values=values,
    )


def apply_param_overrides(
    spec: ModelSpec,
    overrides: Mapping[str, float] | None,
) -> ModelSpec:
    """Return a ModelSpec copy with validated numeric parameter overrides applied."""
    if not overrides:
        return spec

    updated = dict(spec.param_values)
    declared = set(spec.parameters)
    for name, raw_val in overrides.items():
        if name not in declared:
            raise EvaluationError(
                f"Unknown parameter '{name}'; declared parameters: {spec.parameters}"
            )
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise EvaluationError(f"Invalid numeric value for parameter '{name}': {raw_val!r}") from exc
        if not math.isfinite(val):
            raise EvaluationError(f"Parameter '{name}' must be finite, got {val}")
        updated[name] = val

    return replace(spec, param_values=updated)


def format_irf_csv(irf: IRFPreview) -> str:
    """Serialize an IRFPreview into CSV with columns t,<var1>,...,<varN>."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["t", *irf.variables])
    for t in range(irf.horizon + 1):
        row = [t] + [f"{irf.responses[v][t]:.10g}" for v in irf.variables]
        writer.writerow(row)
    return buf.getvalue()


def format_irf_json(irf: IRFPreview) -> str:
    """Serialize an IRFPreview into structured JSON for export."""
    rows = [
        {"t": t, **{v: irf.responses[v][t] for v in irf.variables}}
        for t in range(irf.horizon + 1)
    ]
    payload = {
        "shock": irf.shock,
        "horizon": irf.horizon,
        "shock_size": irf.shock_size,
        "persistence": irf.persistence,
        "is_baseline_preview": irf.is_baseline_preview,
        "note": irf.note,
        "variables": list(irf.variables),
        "periods": list(range(irf.horizon + 1)),
        "series": irf.responses,
        "rows": rows,
    }
    return json.dumps(payload, indent=2)
