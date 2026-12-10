"""Integration tests for models/rbc.dsge and models/nk3.dsge."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from dsge_compiler.evaluator import check_steady_state, preview_irf
from dsge_compiler.parser import parse_model

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def test_rbc_model_steady_state_jacobian_and_irf() -> None:
    source = (MODELS_DIR / "rbc.dsge").read_text(encoding="utf-8")
    spec = parse_model(source)

    assert spec.endogenous == ("y", "c", "k", "i", "n", "w", "r", "a")
    assert spec.exogenous == ("e_a",)
    assert len(spec.parameters) == 5
    assert len(spec.equations) == 8

    report = check_steady_state(spec, tol=1e-10)
    assert report.passed, f"Unexpected RBC steady-state residuals: {report.residuals}"
    assert report.max_abs_residual < 1e-10

    jacs = report.jacobians
    assert jacs.J_lag.shape == (8, 8)
    assert jacs.J_curr.shape == (8, 8)
    assert jacs.J_lead.shape == (8, 8)
    assert jacs.J_exo.shape == (8, 1)
    assert report.curr_jacobian_rank == 8
    assert report.static_jacobian_rank == 8

    irf = preview_irf(spec, shock_name="e_a", horizon=24, shock_size=0.01)
    assert irf.is_baseline_preview is True
    assert "prior to QZ/Klein" in irf.note
    assert len(irf.responses["a"]) == 25
    assert np.isfinite(irf.responses["y"]).all()
    assert irf.responses["a"][0] > 0.0
    assert irf.responses["y"][0] > 0.0


def test_nk3_model_steady_state_jacobian_and_irfs() -> None:
    source = (MODELS_DIR / "nk3.dsge").read_text(encoding="utf-8")
    spec = parse_model(source)

    assert spec.endogenous == ("x", "pi", "i", "u_d", "u_s", "u_m")
    assert spec.exogenous == ("e_d", "e_s", "e_m")
    assert len(spec.parameters) == 11
    assert len(spec.equations) == 6
    assert spec.initval["pi"] == 0.0

    report = check_steady_state(spec, tol=1e-10)
    assert report.passed, f"Unexpected NK3 steady-state residuals: {report.residuals}"
    assert report.max_abs_residual < 1e-10

    jacs = report.jacobians
    assert jacs.J_lag.shape == (6, 6)
    assert jacs.J_curr.shape == (6, 6)
    assert jacs.J_lead.shape == (6, 6)
    assert jacs.J_exo.shape == (6, 3)
    assert report.curr_jacobian_rank == 6
    assert report.static_jacobian_rank == 6

    for shock in spec.exogenous:
        irf = preview_irf(spec, shock_name=shock, horizon=24, shock_size=0.01)
        assert irf.is_baseline_preview is True
        assert len(irf.responses["pi"]) == 25
        assert np.isfinite(irf.responses["x"]).all()

    irf_m = preview_irf(spec, shock_name="e_m", horizon=24, shock_size=0.01)
    assert irf_m.responses["i"][0] > 0.0
    assert irf_m.responses["x"][0] < 0.0
