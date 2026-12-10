"""Unit tests for AST evaluation, steady-state residuals, and finite-difference Jacobians."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dsge_compiler.evaluator import (
    EvaluationError,
    check_steady_state,
    eval_expr,
    evaluate_residuals,
    finite_diff_jacobian,
)
from dsge_compiler.parser import parse_model


def test_eval_expr_flat_and_time_shifted_environments() -> None:
    src = """
    var c k;
    parameters beta alpha;
    beta = 0.99;
    alpha = 0.33;
    model;
        c = beta * c(+1) + k(-1)^alpha;
        k = k(-1) - c;
    end;
    """
    spec = parse_model(src)
    rhs = spec.equations[0].rhs

    val_flat = eval_expr(rhs, {"c": 2.0, "k": 8.0, "beta": 0.99, "alpha": 0.33})
    assert val_flat == pytest.approx(0.99 * 2.0 + 8.0**0.33, rel=1e-12)

    val_shifted = eval_expr(
        rhs,
        {
            ("c", 1): 3.0,
            ("k", -1): 5.0,
            "beta": 0.99,
            "alpha": 0.33,
        },
    )
    assert val_shifted == pytest.approx(0.99 * 3.0 + 5.0**0.33, rel=1e-12)


def test_eval_expr_domain_and_zero_division_errors() -> None:
    src = """
    var x y;
    model;
        x = log(y);
        y = 1 / x;
    end;
    """
    spec = parse_model(src)
    with pytest.raises(EvaluationError):
        eval_expr(spec.equations[0].rhs, {"y": 0.0})
    with pytest.raises(EvaluationError):
        eval_expr(spec.equations[1].rhs, {"x": 0.0})


def test_finite_diff_jacobian_matches_analytical_derivatives() -> None:
    src = """
    var c k;
    varexo e;
    parameters beta alpha delta;
    beta = 0.99;
    alpha = 0.36;
    delta = 0.025;
    model;
        1 / c = beta * (1 / c(+1)) * (1 + alpha * k^(alpha - 1) - delta);
        k = (1 - delta) * k(-1) + k(-1)^alpha - c + exp(e) - 1;
    end;
    initval;
        c = 1.5;
        k = 10.0;
    end;
    """
    spec = parse_model(src)
    c0, k0 = 1.5, 10.0
    beta, alpha, delta = 0.99, 0.36, 0.025
    mpk = alpha * (k0 ** (alpha - 1.0))

    jacs = finite_diff_jacobian(spec, eps=1e-6)

    # Analytical F_0 = 1/c - beta*(1/c(+1))*(1 + alpha*k^(alpha-1) - delta)
    # Analytical F_1 = k - (1 - delta)*k(-1) - k(-1)^alpha + c - exp(e) + 1
    expected_lag = np.array(
        [
            [0.0, 0.0],
            [0.0, -(1.0 - delta) - alpha * (k0 ** (alpha - 1.0))],
        ]
    )
    expected_curr = np.array(
        [
            [
                -1.0 / (c0**2),
                -beta * (1.0 / c0) * alpha * (alpha - 1.0) * (k0 ** (alpha - 2.0)),
            ],
            [1.0, 1.0],
        ]
    )
    expected_lead = np.array(
        [
            [beta * (1.0 + mpk - delta) / (c0**2), 0.0],
            [0.0, 0.0],
        ]
    )
    expected_exo = np.array([[0.0], [-math.exp(0.0)]])

    np.testing.assert_allclose(jacs.J_lag, expected_lag, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(jacs.J_curr, expected_curr, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(jacs.J_lead, expected_lead, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(jacs.J_exo, expected_exo, atol=1e-9, rtol=1e-9)


def test_steady_state_sensitivity_when_initval_perturbed() -> None:
    src = """
    var x;
    parameters rho;
    rho = 0.8;
    model;
        x = rho * x(-1) + 2.0;
    end;
    initval;
        x = 10.0;
    end;
    """
    spec = parse_model(src)
    ok_report = check_steady_state(spec, tol=1e-10)
    assert ok_report.passed
    assert ok_report.max_abs_residual < 1e-12

    perturbed_residuals = evaluate_residuals(spec, values={"x": 10.5})
    assert abs(perturbed_residuals[0]) == pytest.approx(0.5 * (1.0 - 0.8), rel=1e-12)

    bad_report = check_steady_state(spec, values={"x": 10.5}, tol=1e-8)
    assert not bad_report.passed
    assert bad_report.max_abs_residual == pytest.approx(0.1, rel=1e-12)
