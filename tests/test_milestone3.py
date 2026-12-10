"""Milestone 3 tests: 4-model convergence, IRF CSV/JSON export, parameter overrides, and POST /api/models."""

from __future__ import annotations

import csv
import io
import json
import shutil
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from dsge_compiler.evaluator import (
    EvaluationError,
    apply_param_overrides,
    blanchard_kahn_check,
    check_steady_state,
    format_irf_csv,
    format_irf_json,
    generate_ar1_irf,
    solve_steady_state,
)
from dsge_compiler.parser import parse_model
from dsge_compiler.server import create_server

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
ALL_FOUR_MODELS = ("rbc.dsge", "nk3.dsge", "open_economy_nk.dsge", "fiscal_rbc.dsge")


def _request_raw(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict[str, str], str]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers.items()), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers.items()), err.read().decode("utf-8")


def test_all_four_models_parse_and_converge() -> None:
    for filename in ALL_FOUR_MODELS:
        model_path = MODELS_DIR / filename
        assert model_path.is_file(), f"Missing model file: {filename}"
        spec = parse_model(model_path.read_text(encoding="utf-8"))

        sol = solve_steady_state(spec, tol=1e-10)
        assert sol.converged, f"{filename} failed to converge from initval: {sol.message}"
        assert sol.max_abs_residual < 1e-10

        # Also verify Newton convergence from a perturbed initial guess
        perturbed = {
            var: (val * 1.10 if abs(val) > 1e-6 else val + 0.05)
            for var, val in spec.initval.items()
        }
        sol_perturbed = solve_steady_state(spec, initial_guess=perturbed, tol=1e-10)
        assert sol_perturbed.converged, (
            f"{filename} failed to converge from perturbed guess: {sol_perturbed.message}"
        )
        assert sol_perturbed.max_abs_residual < 1e-10

        report = check_steady_state(spec, values=sol.values, tol=1e-10)
        assert report.passed
        bk = blanchard_kahn_check(spec, values=sol.values, jacs=report.jacobians)
        assert bk.satisfied, f"{filename} BK check failed: {bk.message}"


def test_irf_csv_shape_matches_horizon_by_variables() -> None:
    for filename in ALL_FOUR_MODELS:
        spec = parse_model((MODELS_DIR / filename).read_text(encoding="utf-8"))
        horizon = 18
        irf = generate_ar1_irf(spec, shock_name=spec.exogenous[0], horizon=horizon, shock_size=0.01)

        csv_text = format_irf_csv(irf)
        rows = list(csv.reader(io.StringIO(csv_text)))

        assert rows[0] == ["t", *spec.endogenous]
        data_rows = rows[1:]
        # Periods t = 0..horizon => horizon + 1 rows, each with period column + len(endogenous) variables
        assert len(data_rows) == horizon + 1
        for expected_t, row in enumerate(data_rows):
            assert len(row) == 1 + len(spec.endogenous)
            assert int(row[0]) == expected_t
            values = [float(cell) for cell in row[1:]]
            assert np.isfinite(values).all()

        json_payload = json.loads(format_irf_json(irf))
        assert json_payload["shock"] == spec.exogenous[0]
        assert json_payload["horizon"] == horizon
        assert json_payload["variables"] == list(spec.endogenous)
        assert len(json_payload["rows"]) == horizon + 1


def test_apply_param_overrides_updates_steady_state_and_rejects_unknown() -> None:
    spec = parse_model((MODELS_DIR / "fiscal_rbc.dsge").read_text(encoding="utf-8"))
    base_sol = solve_steady_state(spec)
    overridden = apply_param_overrides(spec, {"tau_n": 0.30, "g_bar": 0.25})
    new_sol = solve_steady_state(overridden)

    assert new_sol.converged
    assert new_sol.values["g"] == pytest.approx(0.25, rel=1e-8)
    assert new_sol.values["c"] != pytest.approx(base_sol.values["c"], rel=1e-3)

    with pytest.raises(EvaluationError, match="Unknown parameter"):
        apply_param_overrides(spec, {"not_a_param": 1.0})


def test_save_endpoint_validates_dsl_and_export_endpoints_work() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_models = Path(tmpdir) / "models"
        shutil.copytree(MODELS_DIR, tmp_models)

        server = create_server(host="127.0.0.1", port=0, models_dir=tmp_models)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        _, port = server.server_address
        base_url = f"http://127.0.0.1:{port}"

        try:
            # 1. Library lists all 4 models
            status, _, body = _request_raw(f"{base_url}/api/models")
            assert status == 200
            names = {item["name"] for item in json.loads(body)["models"]}
            assert set(ALL_FOUR_MODELS).issubset(names)

            # 2. Save rejects invalid DSL with a clear error and does not write a file
            invalid_dsl = "var x;\nmodel;\n    x = undeclared_symbol;\nend;\n"
            status, _, body = _request_raw(
                f"{base_url}/api/models",
                method="POST",
                payload={"name": "broken_model", "source": invalid_dsl},
            )
            assert status == 400
            err = json.loads(body)
            assert "undeclared_symbol" in err["error"]
            assert err["line"] == 3
            assert not (tmp_models / "broken_model.dsge").exists()

            # 3. Save rejects path traversal filename
            valid_source = (tmp_models / "fiscal_rbc.dsge").read_text(encoding="utf-8")
            status, _, body = _request_raw(
                f"{base_url}/api/models",
                method="POST",
                payload={"name": "../escape.dsge", "source": valid_source},
            )
            assert status == 400
            assert "path" in json.loads(body)["error"].lower()

            # 4. Save accepts valid DSL and persists to library
            status, _, body = _request_raw(
                f"{base_url}/api/models",
                method="POST",
                payload={"name": "custom_fiscal", "source": valid_source},
            )
            assert status == 200
            saved = json.loads(body)
            assert saved["saved"] is True
            assert saved["name"] == "custom_fiscal.dsge"
            assert (tmp_models / "custom_fiscal.dsge").is_file()
            assert any(m["name"] == "custom_fiscal.dsge" for m in saved["models"])

            # 5. Live parameter overrides on /api/analyze
            status, _, body = _request_raw(
                f"{base_url}/api/analyze",
                method="POST",
                payload={
                    "source": valid_source,
                    "shock": "e_g",
                    "horizon": 12,
                    "param_overrides": {"g_bar": 0.28},
                },
            )
            assert status == 200
            analyzed = json.loads(body)
            assert analyzed["steady_state"]["converged"] is True
            assert analyzed["steady_state"]["solution"]["g"] == pytest.approx(0.28, rel=1e-7)

            # 6. IRF CSV export shape check via HTTP
            status, headers, csv_body = _request_raw(
                f"{base_url}/api/irf/export",
                method="POST",
                payload={
                    "source": valid_source,
                    "shock": "e_g",
                    "horizon": 12,
                    "format": "csv",
                },
            )
            assert status == 200
            assert "text/csv" in headers.get("Content-Type", "")
            parsed_rows = list(csv.reader(io.StringIO(csv_body)))
            assert parsed_rows[0] == ["t", "y", "c", "k", "i", "n", "w", "r", "g", "a"]
            assert len(parsed_rows) == 1 + 13

            # 7. IRF JSON export check via HTTP
            status, headers, json_body = _request_raw(
                f"{base_url}/api/irf/export",
                method="POST",
                payload={
                    "source": valid_source,
                    "shock": "e_g",
                    "horizon": 12,
                    "format": "json",
                },
            )
            assert status == 200
            assert "application/json" in headers.get("Content-Type", "")
            exported = json.loads(json_body)
            assert exported["shock"] == "e_g"
            assert exported["horizon"] == 12
            assert len(exported["rows"]) == 13
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
