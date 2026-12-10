"""Tests for Milestone 1: math functions, incidence matrix, Newton solver, A/B/C/D Jacobians, BK counter, and server APIs."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from dsge_compiler.ast_nodes import (
    CallExpr,
    extract_incidence_matrix,
    format_expr,
    format_model,
)
from dsge_compiler.evaluator import (
    EvaluationError,
    blanchard_kahn_check,
    eval_expr,
    finite_diff_jacobian,
    generate_ar1_irf,
    solve_steady_state,
)
from dsge_compiler.parser import ParseError, parse_model
from dsge_compiler.server import analyze_source, create_server

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def _request_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_pow_and_math_functions_parse_format_and_eval() -> None:
    src = """
    var y k;
    parameters a b;
    a = pow(2, 3);
    b = sqrt(16) + log(exp(1));
    model;
        y = pow(k(-1), 0.5) + log(exp(a));
        k = sqrt(y) + b;
    end;
    initval;
        y = pow(4, 2);
        k = 9.0;
    end;
    """
    spec = parse_model(src)
    assert spec.param_values["a"] == pytest.approx(8.0, rel=1e-12)
    assert spec.param_values["b"] == pytest.approx(5.0, rel=1e-12)
    assert spec.initval["y"] == pytest.approx(16.0, rel=1e-12)

    eq0_rhs = spec.equations[0].rhs
    assert format_expr(eq0_rhs) == "pow(k(-1), 0.5) + log(exp(a))"
    assert eval_expr(eq0_rhs, {("k", -1): 9.0, "a": 8.0}) == pytest.approx(11.0, rel=1e-12)

    reparsed = parse_model(format_model(spec))
    assert reparsed.param_values == pytest.approx(spec.param_values)
    assert isinstance(reparsed.equations[0].rhs.left, CallExpr)
    assert reparsed.equations[0].rhs.left.func == "pow"


def test_pow_validation_and_domain_errors() -> None:
    with pytest.raises(ParseError):
        parse_model("var x;\nmodel;\n x = pow(x);\nend;\n")
    with pytest.raises(ParseError):
        parse_model("var x;\nmodel;\n x = pow(x, 2, 3);\nend;\n")
    with pytest.raises(ParseError):
        parse_model("var pow;\nmodel;\n pow = 1;\nend;\n")

    spec = parse_model("var x y;\nmodel;\n x = pow(y, -1);\n y = pow(x, 0.5);\nend;\n")
    with pytest.raises(EvaluationError):
        eval_expr(spec.equations[0].rhs, {"y": 0.0})
    with pytest.raises(EvaluationError):
        eval_expr(spec.equations[1].rhs, {"x": -2.0})


def test_extract_incidence_matrix_per_equation_and_models() -> None:
    src = """
    var c k y;
    varexo e;
    parameters alpha beta;
    alpha = 0.33;
    beta = 0.99;
    model;
        c = beta * c(+1);
        k = k(-1) + y - c;
        y = pow(k(-1), alpha) * exp(e);
    end;
    """
    spec = parse_model(src)
    inc = extract_incidence_matrix(spec)

    assert inc.variables == ("c", "k", "y")
    assert inc.exogenous == ("e",)
    assert inc.shifts == (-1, 0, 1)

    assert inc.lag == ((0, 0, 0), (0, 1, 0), (0, 1, 0))
    assert inc.curr == ((1, 0, 0), (1, 1, 1), (0, 0, 1))
    assert inc.lead == ((1, 0, 0), (0, 0, 0), (0, 0, 0))
    assert inc.exo == ((0,), (0,), (1,))
    assert inc.summary == ((0, 1, 0), (1, 1, 1), (1, 0, 0))

    rbc_spec = parse_model((MODELS_DIR / "rbc.dsge").read_text(encoding="utf-8"))
    rbc_inc = extract_incidence_matrix(rbc_spec)
    # rbc endogenous order: y, c, k, i, n, w, r, a
    assert rbc_inc.summary[0] == (0, 0, 1, 0, 0, 0, 0, 1)
    assert rbc_inc.summary[2] == (0, 1, 0, 0, 0, 0, 1, 0)
    assert rbc_inc.exo[7] == (1,)


def test_newton_steady_state_solver_converges_from_perturbed_guesses() -> None:
    rbc_spec = parse_model((MODELS_DIR / "rbc.dsge").read_text(encoding="utf-8"))
    perturbed_rbc = {
        "y": 1.0,
        "c": 0.8,
        "k": 8.0,
        "i": 0.2,
        "n": 0.35,
        "w": 1.5,
        "r": 0.05,
        "a": 1.2,
    }
    sol_rbc = solve_steady_state(rbc_spec, initial_guess=perturbed_rbc, tol=1e-10)
    assert sol_rbc.converged
    assert sol_rbc.iterations >= 1
    assert sol_rbc.max_abs_residual < 1e-10
    for name, expected in rbc_spec.initval.items():
        assert sol_rbc.values[name] == pytest.approx(expected, rel=1e-8, abs=1e-9)

    nk3_spec = parse_model((MODELS_DIR / "nk3.dsge").read_text(encoding="utf-8"))
    perturbed_nk3 = {
        "x": 0.5,
        "pi": -0.2,
        "i": 0.1,
        "u_d": 0.3,
        "u_s": -0.2,
        "u_m": 0.1,
    }
    sol_nk3 = solve_steady_state(nk3_spec, initial_guess=perturbed_nk3, tol=1e-12)
    assert sol_nk3.converged
    assert sol_nk3.max_abs_residual < 1e-11
    for name, expected in nk3_spec.initval.items():
        assert sol_nk3.values[name] == pytest.approx(expected, abs=1e-10)


def test_newton_solver_nonlinear_pow_model_and_nonconvergence() -> None:
    src = """
    var c k;
    parameters beta alpha delta;
    beta = 0.96;
    alpha = 0.36;
    delta = 0.08;
    model;
        1 / c = beta * (1 / c(+1)) * (1 + alpha * pow(k, alpha - 1) - delta);
        k = (1 - delta) * k(-1) + pow(k(-1), alpha) - c;
    end;
    initval;
        c = 0.5;
        k = 2.0;
    end;
    """
    spec = parse_model(src)
    beta, alpha, delta = 0.96, 0.36, 0.08
    k_star = (alpha / (1.0 / beta - 1.0 + delta)) ** (1.0 / (1.0 - alpha))
    c_star = (k_star**alpha) - delta * k_star

    sol = solve_steady_state(spec, tol=1e-10)
    assert sol.converged
    assert sol.max_abs_residual < 1e-10
    assert sol.values["k"] == pytest.approx(k_star, rel=1e-8)
    assert sol.values["c"] == pytest.approx(c_star, rel=1e-8)

    inconsistent = parse_model("var x;\nmodel;\n exp(x) = -1;\nend;\ninitval;\n x = 0.0;\nend;\n")
    no_sol = solve_steady_state(inconsistent, max_iter=15, tol=1e-10)
    assert not no_sol.converged
    assert no_sol.max_abs_residual > 0.5


def test_abcd_jacobians_match_analytical_derivatives() -> None:
    src = """
    var c k;
    varexo e;
    parameters beta alpha delta;
    beta = 0.99;
    alpha = 0.36;
    delta = 0.025;
    model;
        1 / c = beta * (1 / c(+1)) * (1 + alpha * pow(k, alpha - 1) - delta);
        k = (1 - delta) * k(-1) + pow(k(-1), alpha) - c + exp(e) - 1;
    end;
    initval;
        c = 1.5;
        k = 10.0;
    end;
    """
    spec = parse_model(src)
    jacs = finite_diff_jacobian(spec, eps=1e-6)

    assert jacs.A is jacs.J_lead
    assert jacs.B is jacs.J_curr
    assert jacs.C is jacs.J_lag
    assert jacs.D is jacs.J_exo
    assert jacs.dimensions["A"] == (2, 2)
    assert jacs.dimensions["B"] == (2, 2)
    assert jacs.dimensions["C"] == (2, 2)
    assert jacs.dimensions["D"] == (2, 1)

    c0, k0 = 1.5, 10.0
    beta, alpha, delta = 0.99, 0.36, 0.025
    mpk = alpha * (k0 ** (alpha - 1.0))

    np.testing.assert_allclose(
        jacs.A,
        np.array([[beta * (1.0 + mpk - delta) / (c0**2), 0.0], [0.0, 0.0]]),
        atol=1e-9,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        jacs.C,
        np.array([[0.0, 0.0], [0.0, -(1.0 - delta) - mpk]]),
        atol=1e-9,
        rtol=1e-9,
    )
    np.testing.assert_allclose(jacs.D, np.array([[0.0], [-math.exp(0.0)]]), atol=1e-9)


def test_blanchard_kahn_determinate_indeterminate_and_explosive() -> None:
    rbc_spec = parse_model((MODELS_DIR / "rbc.dsge").read_text(encoding="utf-8"))
    rbc_bk = blanchard_kahn_check(rbc_spec)
    assert rbc_bk.satisfied is True
    assert rbc_bk.status == "determinate"
    assert rbc_bk.n_stable == 2
    assert rbc_bk.n_unstable == 2
    assert rbc_bk.n_forward == 2
    assert rbc_bk.n_predetermined == 2

    nk3_source = (MODELS_DIR / "nk3.dsge").read_text(encoding="utf-8")
    nk3_spec = parse_model(nk3_source)
    nk3_bk = blanchard_kahn_check(nk3_spec)
    assert nk3_bk.satisfied is True
    assert nk3_bk.status == "determinate"
    assert nk3_bk.n_stable == 3
    assert nk3_bk.n_unstable == 2
    assert nk3_bk.n_unstable_finite == 2
    assert nk3_bk.n_infinite == 0
    assert nk3_bk.n_forward == 2
    np.testing.assert_allclose(sorted(nk3_bk.moduli[:3]), [0.5, 0.6, 0.8], atol=1e-7)

    passive_nk3_source = nk3_source.replace("phi_pi = 1.5;", "phi_pi = 0.5;")
    passive_bk = blanchard_kahn_check(parse_model(passive_nk3_source))
    assert passive_bk.satisfied is False
    assert passive_bk.status == "indeterminate"
    assert passive_bk.n_unstable == 1
    assert passive_bk.n_forward == 2

    explosive_spec = parse_model("var x;\nvarexo e;\nmodel;\n x = 1.5 * x(-1) + e;\nend;\n")
    explosive_bk = blanchard_kahn_check(explosive_spec)
    assert explosive_bk.satisfied is False
    assert explosive_bk.status == "explosive"
    assert explosive_bk.n_unstable == 1
    assert explosive_bk.n_forward == 0
    np.testing.assert_allclose(explosive_bk.moduli, [1.5], atol=1e-7)

    mixed_spec = parse_model("var x;\nvarexo e;\nmodel;\n x = 0.4 * x(-1) + 0.4 * x(+1) + e;\nend;\n")
    mixed_bk = blanchard_kahn_check(mixed_spec)
    assert mixed_bk.satisfied is True
    assert mixed_bk.status == "determinate"
    assert mixed_bk.n_dynamic == 2
    assert mixed_bk.n_stable == 1
    assert mixed_bk.n_unstable == 1
    np.testing.assert_allclose(mixed_bk.moduli, [0.5, 2.0], atol=1e-7)


def test_prototype_ar1_irf_generator() -> None:
    ar_spec = parse_model(
        "var x;\nvarexo e;\nparameters rho sig;\nrho = 0.8;\nsig = 0.5;\n"
        "model;\n x = rho * x(-1) + sig * e;\nend;\n"
    )
    irf = generate_ar1_irf(ar_spec, shock_name="e", horizon=4, shock_size=1.0)
    expected = [0.5 * (0.8**t) for t in range(5)]
    np.testing.assert_allclose(irf.responses["x"], expected, atol=1e-9)

    static_spec = parse_model("var x;\nvarexo e;\nmodel;\n x = 2.0 * e;\nend;\n")
    irf_pers = generate_ar1_irf(
        static_spec, shock_name="e", horizon=4, shock_size=0.01, persistence=0.7
    )
    expected_pers = [0.02 * (0.7**t) for t in range(5)]
    np.testing.assert_allclose(irf_pers.responses["x"], expected_pers, atol=1e-9)


def test_server_exposes_milestone1_diagnostics_and_endpoints() -> None:
    rbc_source = (MODELS_DIR / "rbc.dsge").read_text(encoding="utf-8")
    # Perturb initial values in source to confirm analyze_source solves SS via Newton
    perturbed_source = rbc_source.replace("k = 13.236179019128844;", "k = 11.5;")
    analysis = analyze_source(perturbed_source, shock="e_a", horizon=12, shock_size=0.01)

    assert analysis["incidence_matrix"]["summary"]["-1"] == [0, 0, 1, 0, 0, 0, 0, 1]
    assert analysis["newton_steady_state"]["converged"] is True
    assert analysis["newton_steady_state"]["iterations"] >= 1
    assert analysis["newton_steady_state"]["max_abs_residual"] < 1e-10
    assert analysis["jacobians"]["dimensions"]["A"] == [8, 8]
    assert analysis["jacobians"]["dimensions"]["D"] == [8, 1]
    assert analysis["blanchard_kahn"]["satisfied"] is True
    assert analysis["blanchard_kahn"]["status"] == "determinate"
    assert len(analysis["irf"]["arrays"]["y"]) == 13

    server = create_server(host="127.0.0.1", port=0, models_dir=MODELS_DIR)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _, port = server.server_address
    base_url = f"http://127.0.0.1:{port}"

    try:
        status, inc_data = _request_json(
            f"{base_url}/api/incidence",
            method="POST",
            payload={"source": rbc_source},
        )
        assert status == 200
        assert inc_data["incidence_matrix"]["summary"]["+1"] == [0, 1, 0, 0, 0, 0, 1, 0]

        status, ss_data = _request_json(
            f"{base_url}/api/steady-state",
            method="POST",
            payload={"source": perturbed_source},
        )
        assert status == 200
        assert ss_data["newton_steady_state"]["converged"] is True
        assert ss_data["blanchard_kahn"]["status"] == "determinate"
        assert ss_data["jacobians"]["dimensions"]["B"] == [8, 8]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
