"""Local HTTP server and self-contained Chrome UI for DSGE AST, steady-state, and IRF preview."""

from __future__ import annotations

import argparse
import json
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .ast_nodes import extract_incidence_matrix, format_equation
from .evaluator import (
    EvaluationError,
    apply_param_overrides,
    blanchard_kahn_check,
    check_steady_state,
    format_irf_csv,
    format_irf_json,
    generate_ar1_irf,
    solve_steady_state,
)
from .lexer import LexerError
from .parser import ParseError, parse_model


def _default_models_dir() -> Path:
    pkg_repo_models = Path(__file__).resolve().parents[2] / "models"
    if pkg_repo_models.is_dir():
        return pkg_repo_models
    cwd_models = Path.cwd() / "models"
    return cwd_models


def _load_models(models_dir: Path) -> list[dict[str, str]]:
    if not models_dir.is_dir():
        return []
    items: list[dict[str, str]] = []
    for path in sorted(models_dir.glob("*.dsge")):
        items.append(
            {
                "name": path.name,
                "label": path.stem,
                "source": path.read_text(encoding="utf-8"),
            }
        )
    return items


_SAFE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*\.dsge$")


def _normalize_model_filename(raw_name: str) -> str:
    cleaned = raw_name.strip()
    if not cleaned:
        raise ValueError("Model name must not be empty")
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError("Model name must not contain path separators or '..'")
    if not cleaned.endswith(".dsge"):
        cleaned = f"{cleaned}.dsge"
    if not _SAFE_MODEL_NAME_RE.match(cleaned):
        raise ValueError(
            "Model name may only contain letters, digits, underscores, and hyphens (e.g. my_model.dsge)"
        )
    return cleaned


def save_model_source(models_dir: Path, name: str, source: str) -> dict[str, Any]:
    """Validate DSGE DSL source and save it as a .dsge file in models_dir."""
    filename = _normalize_model_filename(name)
    # Validate DSL syntax and semantics before writing to disk
    parse_model(source)
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / filename
    target.write_text(source, encoding="utf-8")
    return {
        "saved": True,
        "name": filename,
        "label": target.stem,
        "model": {
            "name": filename,
            "label": target.stem,
            "source": source,
        },
        "models": _load_models(models_dir),
    }


def _matrix_rank(mat: np.ndarray) -> int:
    return int(np.linalg.matrix_rank(mat)) if mat.size else 0


def _serialize_newton_solution(sol: Any) -> dict[str, Any]:
    return {
        "converged": sol.converged,
        "iterations": sol.iterations,
        "tol": sol.tol,
        "max_abs_residual": sol.max_abs_residual,
        "l2_norm": sol.l2_norm,
        "values": dict(sol.values),
        "residuals": [float(r) for r in sol.residuals],
        "message": sol.message,
    }


def _serialize_blanchard_kahn(bk: Any) -> dict[str, Any]:
    return {
        "satisfied": bk.satisfied,
        "status": bk.status,
        "n_stable": bk.n_stable,
        "n_unstable": bk.n_unstable,
        "n_unstable_finite": bk.n_unstable_finite,
        "n_infinite": bk.n_infinite,
        "n_forward": bk.n_forward,
        "n_predetermined": bk.n_predetermined,
        "n_static": bk.n_static,
        "n_dynamic": bk.n_dynamic,
        "tol": bk.tol,
        "eigenvalues": [
            {"real": float(z.real), "imag": float(z.imag), "abs": float(abs(z))}
            for z in bk.eigenvalues
        ],
        "moduli": [float(m) for m in bk.moduli],
        "message": bk.message,
    }


def _serialize_jacobians_meta(spec: Any, jacs: Any, static_rank: int) -> dict[str, Any]:
    return {
        "dimensions": {
            "n_equations": len(spec.equations),
            "n_endogenous": len(spec.endogenous),
            "n_exogenous": len(spec.exogenous),
            "A": list(jacs.A.shape),
            "B": list(jacs.B.shape),
            "C": list(jacs.C.shape),
            "D": list(jacs.D.shape),
            "J_lag": list(jacs.J_lag.shape),
            "J_curr": list(jacs.J_curr.shape),
            "J_lead": list(jacs.J_lead.shape),
            "J_exo": list(jacs.J_exo.shape),
        },
        "ranks": {
            "A": _matrix_rank(jacs.A),
            "B": _matrix_rank(jacs.B),
            "C": _matrix_rank(jacs.C),
            "D": _matrix_rank(jacs.D),
            "static": static_rank,
        },
    }


def analyze_source(
    source: str,
    shock: str | None = None,
    horizon: int = 24,
    shock_size: float = 0.01,
    persistence: float = 0.0,
    use_newton: bool = True,
    param_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Parse a DSGE DSL string and return incidence, Newton steady-state, Jacobian, BK, and IRF data."""
    base_spec = parse_model(source)
    spec = apply_param_overrides(base_spec, param_overrides)
    incidence = extract_incidence_matrix(spec)

    newton_sol = solve_steady_state(spec) if use_newton else None
    eval_values = newton_sol.values if newton_sol is not None else dict(spec.initval)
    ss_report = check_steady_state(spec, values=eval_values)
    jacs = ss_report.jacobians
    bk_report = blanchard_kahn_check(spec, values=eval_values, jacs=jacs)

    chosen_shock = shock
    if not chosen_shock and spec.exogenous:
        chosen_shock = spec.exogenous[0]

    irf_payload: dict[str, Any] | None = None
    if chosen_shock:
        irf = generate_ar1_irf(
            spec,
            shock_name=chosen_shock,
            horizon=horizon,
            shock_size=shock_size,
            persistence=persistence,
            values=eval_values,
            jacs=jacs,
        )
        irf_payload = {
            "shock": irf.shock,
            "horizon": irf.horizon,
            "shock_size": irf.shock_size,
            "persistence": irf.persistence,
            "is_baseline_preview": irf.is_baseline_preview,
            "note": irf.note,
            "variables": list(irf.variables),
            "series": irf.responses,
            "arrays": irf.responses,
        }

    if newton_sol is None:
        newton_payload = {
            "converged": ss_report.passed,
            "iterations": 0,
            "tol": ss_report.tol,
            "max_abs_residual": ss_report.max_abs_residual,
            "l2_norm": ss_report.l2_norm,
            "values": dict(eval_values),
            "residuals": [float(r) for r in ss_report.residuals],
            "message": "Evaluated directly at initval (Newton solver skipped)",
        }
    else:
        newton_payload = _serialize_newton_solution(newton_sol)

    incidence_dict = incidence.to_dict()
    jacobians_meta = _serialize_jacobians_meta(spec, jacs, ss_report.static_jacobian_rank)

    return {
        "model": {
            "endogenous": list(spec.endogenous),
            "exogenous": list(spec.exogenous),
            "parameters": list(spec.parameters),
            "param_values": dict(spec.param_values),
            "base_param_values": dict(base_spec.param_values),
            "initval": dict(spec.initval),
            "incidence": incidence_dict,
            "equations": [
                {
                    "index": d.index,
                    "raw_text": d.raw_text,
                    "formatted": d.formatted,
                    "residual": d.residual,
                }
                for d in ss_report.equation_diagnostics
            ],
            "ast_formatted": [format_equation(eq) for eq in spec.equations],
        },
        "incidence_matrix": incidence_dict,
        "steady_state": {
            "passed": ss_report.passed,
            "tol": ss_report.tol,
            "max_abs_residual": ss_report.max_abs_residual,
            "l2_norm": ss_report.l2_norm,
            "residuals": [float(r) for r in ss_report.residuals],
            "curr_jacobian_rank": ss_report.curr_jacobian_rank,
            "static_jacobian_rank": ss_report.static_jacobian_rank,
            "solution": dict(eval_values),
            "converged": newton_payload["converged"],
            "iterations": newton_payload["iterations"],
            "message": newton_payload["message"],
            "jacobian_shapes": jacobians_meta["dimensions"],
        },
        "newton_steady_state": newton_payload,
        "jacobians": jacobians_meta,
        "blanchard_kahn": _serialize_blanchard_kahn(bk_report),
        "irf": irf_payload,
    }


def export_irf_source(
    source: str,
    fmt: str = "csv",
    shock: str | None = None,
    horizon: int = 24,
    shock_size: float = 0.01,
    persistence: float = 0.0,
    use_newton: bool = True,
    param_overrides: dict[str, float] | None = None,
) -> tuple[str, str, str]:
    """Compute an IRF and return (content_type, filename, serialized_body) for CSV or JSON export."""
    fmt_clean = fmt.strip().lower()
    if fmt_clean not in ("csv", "json"):
        raise EvaluationError(f"Unsupported export format '{fmt}'; expected 'csv' or 'json'")

    base_spec = parse_model(source)
    spec = apply_param_overrides(base_spec, param_overrides)
    if not spec.exogenous:
        raise EvaluationError("Model declares no exogenous shocks for IRF export")

    chosen_shock = shock if shock else spec.exogenous[0]
    newton_sol = solve_steady_state(spec) if use_newton else None
    eval_values = newton_sol.values if newton_sol is not None else dict(spec.initval)
    irf = generate_ar1_irf(
        spec,
        shock_name=chosen_shock,
        horizon=horizon,
        shock_size=shock_size,
        persistence=persistence,
        values=eval_values,
    )
    safe_shock = re.sub(r"[^A-Za-z0-9_-]+", "_", irf.shock)
    if fmt_clean == "csv":
        return (
            "text/csv; charset=utf-8",
            f"irf_{safe_shock}_h{irf.horizon}.csv",
            format_irf_csv(irf),
        )
    return (
        "application/json; charset=utf-8",
        f"irf_{safe_shock}_h{irf.horizon}.json",
        format_irf_json(irf),
    )


_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DSGE Model Compiler — Interactive IDE</title>
<style>
  :root {
    --bg: #090d13;
    --panel: #10161f;
    --panel-alt: #161f2b;
    --panel-elev: #1c2736;
    --border: #253244;
    --border-bright: #364962;
    --text: #e6edf3;
    --text-dim: #9aa9bc;
    --muted: #6c7d94;
    --accent: #38bdf8;
    --accent-dim: rgba(56, 189, 248, 0.14);
    --ok: #22c55e;
    --ok-dim: rgba(34, 197, 94, 0.16);
    --warn: #f59e0b;
    --warn-dim: rgba(245, 158, 11, 0.16);
    --err: #ef4444;
    --err-dim: rgba(239, 68, 68, 0.16);
    --violet: #a78bfa;
    --violet-dim: rgba(167, 139, 250, 0.16);
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    height: 100%;
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
  }
  body {
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  @media (max-width: 1024px) {
    body { overflow: auto; height: auto; }
  }

  /* Top IDE Header */
  header.ide-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 10px 18px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-icon {
    width: 28px;
    height: 28px;
    border-radius: 6px;
    background: var(--accent-dim);
    border: 1px solid rgba(56, 189, 248, 0.35);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }
  .brand-titles h1 {
    margin: 0;
    font-size: 0.96rem;
    font-weight: 650;
    letter-spacing: 0.01em;
    color: var(--text);
  }
  .brand-titles .sub {
    font-size: 0.72rem;
    color: var(--muted);
  }
  .header-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  label.ctrl {
    font-size: 0.78rem;
    color: var(--text-dim);
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  select, input[type="number"], input[type="text"], button {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 0.8rem;
    font-family: inherit;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  select:focus, input:focus, button:focus-visible {
    outline: none;
    border-color: var(--accent);
  }
  input[type="number"] { width: 78px; font-family: var(--mono); }
  button {
    cursor: pointer;
    font-weight: 500;
  }
  button:hover { border-color: var(--border-bright); background: var(--panel-elev); }
  button.primary {
    background: var(--accent);
    color: #04131f;
    border-color: var(--accent);
    font-weight: 650;
    padding: 6px 13px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  button.primary:hover { filter: brightness(1.08); background: var(--accent); }
  button.primary:disabled { opacity: 0.6; cursor: wait; }

  .toggle-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 9px;
    border-radius: 6px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    font-size: 0.76rem;
    color: var(--text-dim);
    cursor: pointer;
    user-select: none;
  }
  .toggle-pill input { margin: 0; accent-color: var(--accent); }

  /* Status Badges */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 0.72rem;
    font-weight: 650;
    letter-spacing: 0.02em;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text-dim);
    white-space: nowrap;
  }
  .badge.ok { background: var(--ok-dim); color: #86efac; border-color: rgba(34, 197, 94, 0.55); }
  .badge.warn { background: var(--warn-dim); color: #fcd34d; border-color: rgba(245, 158, 11, 0.55); }
  .badge.fail { background: var(--err-dim); color: #fca5a5; border-color: rgba(239, 68, 68, 0.55); }
  .badge.info { background: var(--accent-dim); color: #7dd3fc; border-color: rgba(56, 189, 248, 0.45); }
  .badge.violet { background: var(--violet-dim); color: #ddd6fe; border-color: rgba(167, 139, 250, 0.5); }

  /* Split-Pane IDE Workspace */
  main.ide-split {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: minmax(360px, 41%) minmax(0, 59%);
    background: var(--bg);
  }
  @media (max-width: 1024px) {
    main.ide-split {
      grid-template-columns: 1fr;
      min-height: auto;
    }
  }

  /* Left Pane: Editor + Diagnostic Gutter */
  section.editor-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    border-right: 1px solid var(--border);
    background: var(--panel);
  }
  @media (max-width: 1024px) {
    section.editor-pane {
      border-right: none;
      border-bottom: 1px solid var(--border);
      min-height: 460px;
    }
  }
  .pane-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--panel-alt);
    flex-shrink: 0;
  }
  .pane-title {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .symbol-counts {
    font-family: var(--mono);
    font-size: 0.73rem;
    color: var(--muted);
  }
  .editor-shell {
    position: relative;
    flex: 1;
    min-height: 260px;
    display: flex;
    background: #0b1017;
    overflow: hidden;
  }
  .editor-gutter {
    width: 64px;
    flex-shrink: 0;
    background: #0d131c;
    border-right: 1px solid var(--border);
    padding: 12px 0;
    overflow: hidden;
    user-select: none;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 20px;
  }
  .gutter-row {
    height: 20px;
    padding: 0 7px 0 6px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: var(--muted);
    cursor: pointer;
  }
  .gutter-row:hover { background: rgba(56, 189, 248, 0.08); }
  .gutter-row.is-active { background: rgba(56, 189, 248, 0.12); color: var(--text); }
  .gutter-row.is-error {
    background: rgba(239, 68, 68, 0.2);
    color: #fca5a5;
    font-weight: 700;
  }
  .gutter-num {
    font-size: 11.5px;
    text-align: right;
    min-width: 24px;
  }
  .gutter-mark {
    width: 16px;
    height: 16px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 10px;
    border-radius: 4px;
  }
  .gutter-mark.eq-ok { color: var(--ok); }
  .gutter-mark.eq-warn { color: var(--warn); }
  .gutter-mark.err {
    background: var(--err);
    color: #fff;
    font-weight: 700;
    font-size: 10px;
  }

  textarea#sourceEditor {
    flex: 1;
    width: 100%;
    height: 100%;
    margin: 0;
    border: none;
    outline: none;
    resize: none;
    background: transparent;
    color: #dbe7f3;
    padding: 12px 14px;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 20px;
    tab-size: 4;
    white-space: pre;
    overflow: auto;
  }

  /* Inline AST / Parse Diagnostic Strip */
  .diagnostic-panel {
    border-top: 1px solid var(--border);
    background: var(--panel-alt);
    padding: 9px 14px;
    font-size: 0.78rem;
    flex-shrink: 0;
    max-height: 155px;
    overflow-y: auto;
  }
  .diagnostic-panel.is-error {
    background: rgba(239, 68, 68, 0.12);
    border-top-color: rgba(239, 68, 68, 0.55);
  }
  .diag-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-weight: 600;
  }
  .diag-code {
    margin-top: 6px;
    padding: 6px 9px;
    border-radius: 5px;
    background: #0a0f16;
    border: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 0.75rem;
    white-space: pre;
    overflow-x: auto;
    color: #fecaca;
  }
  .diag-ast {
    margin-top: 4px;
    color: var(--text-dim);
    font-family: var(--mono);
    font-size: 0.74rem;
    word-break: break-word;
  }

  /* Right Pane: Tabbed Inspection Workspace */
  section.inspector-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
    min-width: 0;
    background: var(--bg);
  }
  .summary-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 9px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }
  .strip-badges {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
  }
  .strip-metrics {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
    font-size: 0.76rem;
    color: var(--text-dim);
  }
  .strip-metrics strong {
    font-family: var(--mono);
    color: var(--text);
    font-weight: 600;
  }

  .tab-bar {
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 0 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
    overflow-x: auto;
  }
  .tab-btn {
    background: transparent;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0;
    padding: 10px 14px;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--muted);
    cursor: pointer;
    white-space: nowrap;
  }
  .tab-btn:hover { color: var(--text); background: rgba(255, 255, 255, 0.03); }
  .tab-btn.active {
    color: var(--accent);
    border-bottom-color: var(--accent);
  }

  .tab-panels {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 16px;
  }
  .tab-panel { display: none; flex-direction: column; gap: 14px; }
  .tab-panel.active { display: flex; }

  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .card-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .card-head h2 {
    margin: 0;
    font-size: 0.88rem;
    font-weight: 650;
    color: var(--text);
  }

  /* IRF Controls & Multi-Chart Grid */
  .irf-toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding: 10px 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .slider-group {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.78rem;
    color: var(--text-dim);
  }
  input[type="range"] {
    width: 135px;
    accent-color: var(--accent);
    cursor: pointer;
    padding: 0;
    border: none;
    background: transparent;
  }
  .mono-pill {
    font-family: var(--mono);
    font-size: 0.76rem;
    padding: 2px 7px;
    border-radius: 5px;
    background: var(--panel-elev);
    border: 1px solid var(--border);
    color: var(--accent);
  }
  .note-banner {
    font-size: 0.76rem;
    color: #fde68a;
    background: rgba(245, 158, 11, 0.1);
    border: 1px solid rgba(245, 158, 11, 0.35);
    border-radius: 6px;
    padding: 7px 10px;
  }
  .chips {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    font-size: 0.75rem;
    font-family: var(--mono);
    cursor: pointer;
    user-select: none;
    color: var(--text);
  }
  .chip:hover { border-color: var(--border-bright); }
  .chip.inactive { opacity: 0.38; }
  .swatch { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

  .irf-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 12px;
  }
  .irf-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    transition: border-color 0.15s ease;
  }
  .irf-card:hover { border-color: var(--border-bright); }
  .irf-card-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
  }
  .irf-var-title {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--mono);
    font-size: 0.84rem;
    font-weight: 650;
  }
  .irf-var-meta {
    font-family: var(--mono);
    font-size: 0.71rem;
    color: var(--muted);
  }
  svg.irf-mini-svg {
    width: 100%;
    height: 175px;
    background: #0b1017;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: block;
    cursor: crosshair;
  }

  /* Floating Tooltip */
  .irf-tooltip {
    position: fixed;
    z-index: 999;
    pointer-events: none;
    display: none;
    min-width: 195px;
    max-width: 280px;
    background: rgba(12, 18, 27, 0.96);
    border: 1px solid var(--border-bright);
    border-radius: 7px;
    padding: 8px 10px;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.55);
    font-size: 0.75rem;
    color: var(--text);
  }
  .irf-tooltip.visible { display: block; }
  .tt-head {
    font-family: var(--mono);
    font-weight: 700;
    color: var(--accent);
    border-bottom: 1px solid var(--border);
    padding-bottom: 4px;
    margin-bottom: 5px;
    display: flex;
    justify-content: space-between;
  }
  .tt-row {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-family: var(--mono);
    font-size: 0.72rem;
    padding: 1px 0;
  }
  .tt-row.focus { color: #fff; font-weight: 700; }

  /* Tables & Grids */
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 9px;
  }
  .metric-box {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
  }
  .metric-box .k { font-size: 0.71rem; color: var(--muted); }
  .metric-box .v {
    font-family: var(--mono);
    font-size: 0.9rem;
    font-weight: 650;
    margin-top: 2px;
  }
  .two-col {
    display: grid;
    grid-template-columns: minmax(0, 1.35fr) minmax(240px, 0.85fr);
    gap: 12px;
  }
  @media (max-width: 860px) {
    .two-col { grid-template-columns: 1fr; }
  }
  .table-wrap { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.77rem;
  }
  th, td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }
  th {
    color: var(--muted);
    font-weight: 600;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  td.mono, th.mono { font-family: var(--mono); }
  .mod-bar-wrap {
    width: 78px;
    height: 6px;
    background: #0b1017;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border);
    display: inline-block;
    vertical-align: middle;
    margin-right: 6px;
  }
  .mod-bar-fill { height: 100%; border-radius: 999px; }

  svg.unit-circle-svg {
    width: 100%;
    max-width: 280px;
    height: 240px;
    background: #0b1017;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: block;
    margin: 0 auto;
  }

  /* Dependency Graph & Incidence Matrix */
  .graph-legend {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    font-size: 0.74rem;
    color: var(--text-dim);
  }
  .legend-item { display: inline-flex; align-items: center; gap: 5px; }
  .legend-line { width: 18px; height: 2px; display: inline-block; }
  .legend-line.dashed {
    background: repeating-linear-gradient(90deg, var(--warn) 0 4px, transparent 4px 7px);
  }
  svg#depGraphSvg {
    width: 100%;
    height: 430px;
    background: #0b1017;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: block;
  }
  .graph-node { cursor: pointer; transition: opacity 0.15s ease; }
  .graph-edge { transition: opacity 0.15s ease; }
  .graph-dim { opacity: 0.14; }
  .graph-inspector {
    padding: 9px 12px;
    border-radius: 6px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    font-size: 0.77rem;
    color: var(--text-dim);
  }
  .inc-cell {
    text-align: center;
    font-family: var(--mono);
    font-size: 0.71rem;
    white-space: nowrap;
  }
  .inc-tag {
    display: inline-block;
    padding: 1px 4px;
    border-radius: 3px;
    margin: 1px;
    font-weight: 600;
  }
  .inc-lag { background: rgba(56, 189, 248, 0.18); color: #7dd3fc; }
  .inc-curr { background: rgba(34, 197, 94, 0.18); color: #86efac; }
  .inc-lead { background: rgba(245, 158, 11, 0.2); color: #fcd34d; }
  .inc-exo { background: rgba(167, 139, 250, 0.2); color: #ddd6fe; }

  .empty-state {
    padding: 24px;
    text-align: center;
    color: var(--muted);
    font-size: 0.82rem;
    border: 1px dashed var(--border);
    border-radius: 6px;
  }

  /* Parameter Sliders Panel */
  .param-sliders-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 11px 13px;
    margin-bottom: 12px;
    display: flex;
    flex-direction: column;
    gap: 9px;
  }
  .param-sliders-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .param-sliders-head-left {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text);
  }
  .param-picker-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .param-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 8px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-alt);
    color: var(--text-dim);
    font-family: var(--mono);
    font-size: 0.74rem;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.12s ease, background 0.12s ease, opacity 0.12s ease;
  }
  .param-chip:hover { border-color: var(--border-bright); color: var(--text); }
  .param-chip.selected {
    background: var(--accent-dim);
    border-color: rgba(56, 189, 248, 0.55);
    color: #7dd3fc;
    font-weight: 600;
  }
  .param-chip.disabled {
    opacity: 0.42;
    cursor: not-allowed;
  }
  .param-sliders-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
  }
  .param-slider-item {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .param-slider-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }
  .param-slider-name {
    font-family: var(--mono);
    font-size: 0.78rem;
    font-weight: 650;
    color: var(--text);
  }
  .param-slider-controls {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .param-slider-remove {
    padding: 1px 6px;
    font-size: 0.74rem;
    line-height: 1.2;
    color: var(--muted);
    border-color: transparent;
    background: transparent;
  }
  .param-slider-remove:hover {
    color: #fca5a5;
    border-color: rgba(239, 68, 68, 0.45);
    background: var(--err-dim);
  }
  .param-slider-item input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    margin: 2px 0;
  }
  .param-slider-foot {
    display: flex;
    justify-content: space-between;
    font-family: var(--mono);
    font-size: 0.69rem;
    color: var(--muted);
  }

  /* Save As Modal */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(4, 8, 14, 0.72);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 16px;
    z-index: 900;
  }
  .modal-backdrop.open { display: flex; }
  .modal-dialog {
    width: 100%;
    max-width: 420px;
    background: var(--panel);
    border: 1px solid var(--border-bright);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.55);
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .modal-dialog h3 {
    margin: 0;
    font-size: 0.94rem;
    font-weight: 650;
    color: var(--text);
  }
  .modal-dialog p {
    margin: 0;
    font-size: 0.78rem;
    color: var(--text-dim);
  }
  .modal-dialog input[type="text"] {
    width: 100%;
    font-family: var(--mono);
    padding: 7px 10px;
  }
  .save-feedback {
    font-size: 0.77rem;
    font-family: var(--mono);
    min-height: 1.1em;
    color: var(--text-dim);
  }
  .save-feedback.error { color: #fca5a5; }
  .save-feedback.ok { color: #86efac; }
  .modal-actions {
    display: flex;
    justify-content: flex-end;
    gap: 8px;
  }

  @media (max-width: 640px) {
    header.ide-header { padding: 10px 12px; }
    .header-controls { width: 100%; gap: 8px; }
    .irf-toolbar { padding: 8px 10px; gap: 8px; }
    .param-sliders-grid { grid-template-columns: 1fr; }
    main.ide-split { grid-template-columns: minmax(0, 1fr); }
    section.editor-pane { min-width: 0; }
    section.inspector-pane { min-width: 0; }
  }
</style>
</head>
<body>
<header class="ide-header">
  <div class="brand">
    <span class="brand-icon" aria-hidden="true">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M3 12h3l3-7 4 14 3-7h5" />
      </svg>
    </span>
    <div class="brand-titles">
      <h1>DSGE Model Compiler</h1>
      <div class="sub">AST Diagnostics &middot; Newton Steady State &middot; Blanchard-Kahn &middot; IRFs</div>
    </div>
  </div>
  <div class="header-controls">
    <label class="ctrl">Model
      <select id="modelSelect"></select>
    </label>
    <button id="saveAsBtn" type="button" title="Save current DSL model to library">Save As</button>
    <label class="toggle-pill" title="Automatically re-compile 450ms after editing">
      <input id="autoCompileToggle" type="checkbox" checked />
      <span>Auto-compile</span>
    </label>
    <span id="compileStatusPill" class="badge info">READY</span>
    <button id="analyzeBtn" class="primary" title="Compile &amp; Analyze (Ctrl+Enter)">Compile &amp; Run</button>
  </div>
</header>

<main class="ide-split">
  <!-- Left Pane: DSL Equation Editor with Line Numbers & AST/Parse Diagnostic Gutter -->
  <section class="editor-pane" aria-label="DSGE DSL Editor">
    <div class="pane-bar">
      <span class="pane-title">
        <span>DSL Equation Editor (.dsge)</span>
      </span>
      <span id="symbolCounts" class="symbol-counts">0 var | 0 exo | 0 param</span>
    </div>
    <div class="editor-shell">
      <div id="editorGutter" class="editor-gutter" aria-hidden="true"></div>
      <textarea id="sourceEditor" spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off"></textarea>
    </div>
    <div id="diagnosticPanel" class="diagnostic-panel">
      <div class="diag-header">
        <span id="diagTitle">Waiting for model compilation...</span>
        <span id="diagMeta" class="symbol-counts">Ctrl+Enter to compile</span>
      </div>
      <div id="diagBody" class="diag-ast"></div>
    </div>
  </section>

  <!-- Right Pane: Tabbed Inspection Workspace -->
  <section class="inspector-pane" aria-label="Model Inspection Workspace">
    <div class="summary-strip">
      <div class="strip-badges">
        <span id="ssBadge" class="badge">SS: PENDING</span>
        <span id="bkBadge" class="badge">BK: PENDING</span>
      </div>
      <div class="strip-metrics" id="stripMetrics">
        <span>Max |Res|: <strong>-</strong></span>
        <span>Newton: <strong>-</strong></span>
        <span>Roots (S/U/Fwd): <strong>-</strong></span>
      </div>
    </div>

    <div class="tab-bar" role="tablist" aria-label="Inspection Views">
      <button class="tab-btn active" role="tab" aria-selected="true" data-tab="irfs">IRFs</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="ss-bk">Steady State &amp; BK</button>
      <button class="tab-btn" role="tab" aria-selected="false" data-tab="incidence">Incidence &amp; Graph</button>
    </div>

    <div class="tab-panels">
      <!-- Tab 1: Interactive IRF Multi-Chart Grid -->
      <div id="tab-irfs" class="tab-panel active" role="tabpanel">
        <div class="irf-toolbar">
          <label class="ctrl">Shock
            <select id="shockSelect"></select>
          </label>
          <div class="slider-group">
            <label for="horizonSlider">Horizon</label>
            <input id="horizonSlider" type="range" min="10" max="80" step="1" value="24" />
            <span id="horizonValue" class="mono-pill">24 Q</span>
          </div>
          <label class="ctrl">Shock Size
            <input id="shockSizeInput" type="number" step="0.005" value="0.01" />
          </label>
          <label class="ctrl">AR(1) &rho;
            <input id="persistenceInput" type="number" min="0" max="0.99" step="0.05" value="0.0" />
          </label>
          <button id="showAllVarsBtn" type="button">Show All</button>
          <button id="exportCsvBtn" type="button" title="Download IRF table as CSV">Export CSV</button>
          <button id="exportJsonBtn" type="button" title="Download IRF payload as JSON">Export JSON</button>
        </div>

        <div id="paramSlidersCard" class="param-sliders-card" aria-label="Live Parameter Sliders">
          <div class="param-sliders-head">
            <div class="param-sliders-head-left">
              <span>Parameter Sliders</span>
              <span id="sliderCountBadge" class="badge info">0 / 4</span>
            </div>
            <button id="resetSlidersBtn" type="button">Reset Params</button>
          </div>
          <div id="paramPickerChips" class="param-picker-row"></div>
          <div id="paramSlidersGrid" class="param-sliders-grid"></div>
        </div>

        <div id="irfBanner" class="note-banner">Select or compile a model to inspect impulse responses.</div>
        <div id="varChips" class="chips"></div>
        <div id="irfGrid" class="irf-grid"></div>
      </div>

      <!-- Tab 2: Steady State & Blanchard-Kahn -->
      <div id="tab-ss-bk" class="tab-panel" role="tabpanel">
        <div class="card">
          <div class="card-head">
            <h2>Blanchard-Kahn Stability &amp; Generalized Eigenvalues</h2>
            <span id="bkDetailBadge" class="badge">PENDING</span>
          </div>
          <div id="bkMessage" class="symbol-counts"></div>
          <div class="metrics-grid" id="bkMetricsGrid"></div>
          <div class="two-col">
            <div class="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Re(&lambda;)</th>
                    <th>Im(&lambda;)</th>
                    <th>|&lambda;|</th>
                    <th>Classification</th>
                  </tr>
                </thead>
                <tbody id="bkRootsBody"></tbody>
              </table>
            </div>
            <div>
              <svg id="bkUnitCircleSvg" class="unit-circle-svg" viewBox="0 0 260 220" aria-label="Eigenvalue Unit Circle"></svg>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <h2>Newton Steady-State &amp; Variable Summary</h2>
            <span id="newtonMetaBadge" class="badge">PENDING</span>
          </div>
          <div class="metrics-grid" id="ssMetricsGrid"></div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Variable</th>
                  <th>Dynamic Role</th>
                  <th>Initval</th>
                  <th>Newton Steady State</th>
                  <th>&Delta; (SS &minus; Init)</th>
                </tr>
              </thead>
              <tbody id="ssVarsBody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <h2>Model Parameters</h2>
            <span id="paramCountNote" class="symbol-counts"></span>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Parameter</th>
                  <th>Assigned Value</th>
                </tr>
              </thead>
              <tbody id="paramsBody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card-head">
            <h2>Equation Residuals &amp; Canonical AST</h2>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Source / Canonical AST</th>
                  <th>Residual</th>
                </tr>
              </thead>
              <tbody id="eqTableBody"></tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Tab 3: Incidence Matrix & Directed Dependency Graph -->
      <div id="tab-incidence" class="tab-panel" role="tabpanel">
        <div class="card">
          <div class="card-head">
            <h2>Directed Variable-Dependency Graph (from Lead/Lag Incidence)</h2>
            <div class="header-controls">
              <label class="toggle-pill">
                <input id="toggleCurrEdges" type="checkbox" checked />
                <span>Contemp (0) links</span>
              </label>
              <button id="resetGraphBtn" type="button">Reset Selection</button>
            </div>
          </div>
          <div class="graph-legend">
            <span class="legend-item"><span class="legend-line" style="background:var(--violet)"></span>Exogenous Shock</span>
            <span class="legend-item"><span class="legend-line" style="background:var(--accent)"></span>Lag (-1) &rarr; (0)</span>
            <span class="legend-item"><span class="legend-line dashed"></span>Lead (+1) &rarr; (0)</span>
            <span class="legend-item"><span class="legend-line" style="background:#64748b"></span>Contemp (0)</span>
          </div>
          <svg id="depGraphSvg" viewBox="0 0 860 430" aria-label="Directed Variable Dependency Graph"></svg>
          <div id="graphInspector" class="graph-inspector">Hover or click any node in the graph to inspect its lead/lag dependencies and equations.</div>
        </div>

        <div class="card">
          <div class="card-head">
            <h2>Lead/Lag Incidence Matrix (-1, 0, +1)</h2>
            <span class="symbol-counts">Columns: Endogenous Variables &amp; Exogenous Shocks</span>
          </div>
          <div id="incidenceMatrixContainer" class="table-wrap"></div>
        </div>
      </div>
    </div>
  </section>
</main>

<div id="irfTooltip" class="irf-tooltip" role="status" aria-live="polite"></div>

<div id="saveModelModal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="saveModalTitle">
  <div class="modal-dialog">
    <h3 id="saveModalTitle">Save Model to Library</h3>
    <p>Enter a filename for this <code>.dsge</code> specification. The DSL will be validated before saving.</p>
    <input id="saveModelNameInput" type="text" placeholder="e.g. custom_rbc.dsge" autocomplete="off" />
    <div id="saveModelFeedback" class="save-feedback" role="alert"></div>
    <div class="modal-actions">
      <button id="cancelSaveModelBtn" type="button">Cancel</button>
      <button id="confirmSaveModelBtn" type="button" class="primary">Save Model</button>
    </div>
  </div>
</div>

<script>
const PALETTE = [
  "#38bdf8", "#22c55e", "#f59e0b", "#f472b6",
  "#a78bfa", "#fb7185", "#34d399", "#facc15"
];

let modelsCache = [];
let lastAnalysis = null;
let lastError = null;
let hiddenVars = new Set();
let activeLine = 1;
let autoCompileTimer = null;
let horizonTimer = null;
let selectedGraphNode = null;
let cachedGraphData = null;
const MAX_PARAM_SLIDERS = 4;
let selectedSliderParams = [];
let paramOverrides = {};
let baseParamValues = {};
let sliderTimer = null;
let sliderStructureKey = "";

const modelSelect = document.getElementById("modelSelect");
const saveAsBtn = document.getElementById("saveAsBtn");
const saveModelModal = document.getElementById("saveModelModal");
const saveModelNameInput = document.getElementById("saveModelNameInput");
const saveModelFeedback = document.getElementById("saveModelFeedback");
const cancelSaveModelBtn = document.getElementById("cancelSaveModelBtn");
const confirmSaveModelBtn = document.getElementById("confirmSaveModelBtn");
const exportCsvBtn = document.getElementById("exportCsvBtn");
const exportJsonBtn = document.getElementById("exportJsonBtn");
const sliderCountBadge = document.getElementById("sliderCountBadge");
const resetSlidersBtn = document.getElementById("resetSlidersBtn");
const paramPickerChips = document.getElementById("paramPickerChips");
const paramSlidersGrid = document.getElementById("paramSlidersGrid");
const autoCompileToggle = document.getElementById("autoCompileToggle");
const compileStatusPill = document.getElementById("compileStatusPill");
const analyzeBtn = document.getElementById("analyzeBtn");
const sourceEditor = document.getElementById("sourceEditor");
const editorGutter = document.getElementById("editorGutter");
const symbolCounts = document.getElementById("symbolCounts");
const diagnosticPanel = document.getElementById("diagnosticPanel");
const diagTitle = document.getElementById("diagTitle");
const diagMeta = document.getElementById("diagMeta");
const diagBody = document.getElementById("diagBody");

const ssBadge = document.getElementById("ssBadge");
const bkBadge = document.getElementById("bkBadge");
const stripMetrics = document.getElementById("stripMetrics");

const shockSelect = document.getElementById("shockSelect");
const horizonSlider = document.getElementById("horizonSlider");
const horizonValue = document.getElementById("horizonValue");
const shockSizeInput = document.getElementById("shockSizeInput");
const persistenceInput = document.getElementById("persistenceInput");
const showAllVarsBtn = document.getElementById("showAllVarsBtn");
const irfBanner = document.getElementById("irfBanner");
const varChips = document.getElementById("varChips");
const irfGrid = document.getElementById("irfGrid");
const irfTooltip = document.getElementById("irfTooltip");

const bkDetailBadge = document.getElementById("bkDetailBadge");
const bkMessage = document.getElementById("bkMessage");
const bkMetricsGrid = document.getElementById("bkMetricsGrid");
const bkRootsBody = document.getElementById("bkRootsBody");
const bkUnitCircleSvg = document.getElementById("bkUnitCircleSvg");
const newtonMetaBadge = document.getElementById("newtonMetaBadge");
const ssMetricsGrid = document.getElementById("ssMetricsGrid");
const ssVarsBody = document.getElementById("ssVarsBody");
const paramCountNote = document.getElementById("paramCountNote");
const paramsBody = document.getElementById("paramsBody");
const eqTableBody = document.getElementById("eqTableBody");

const toggleCurrEdges = document.getElementById("toggleCurrEdges");
const resetGraphBtn = document.getElementById("resetGraphBtn");
const depGraphSvg = document.getElementById("depGraphSvg");
const graphInspector = document.getElementById("graphInspector");
const incidenceMatrixContainer = document.getElementById("incidenceMatrixContainer");

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtSci(val) {
  if (!Number.isFinite(val)) return String(val);
  if (val === 0) return "0.00e+0";
  return Math.abs(val) < 1e-3 || Math.abs(val) >= 1e4
    ? val.toExponential(2)
    : val.toFixed(6);
}

function fmtNum(val, digits = 5) {
  if (!Number.isFinite(val)) return "NaN";
  if (Math.abs(val) > 0 && Math.abs(val) < 1e-4) return val.toExponential(2);
  return val.toFixed(digits);
}

/* ---------- Tabs ---------- */
for (const btn of document.querySelectorAll(".tab-btn")) {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    for (const b of document.querySelectorAll(".tab-btn")) {
      const active = b.dataset.tab === target;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const panel of document.querySelectorAll(".tab-panel")) {
      panel.classList.toggle("active", panel.id === `tab-${target}`);
    }
  });
}

/* ---------- Editor Gutter & Inline AST/Parse Diagnostics ---------- */
function stripLineComment(line) {
  let out = "";
  for (let i = 0; i < line.length; i++) {
    if (line[i] === "#") break;
    if (line[i] === "/" && line[i + 1] === "/") break;
    out += line[i];
  }
  return out;
}

function mapModelEquationLines(source) {
  const lines = source.split(/\r?\n/);
  const map = new Map();
  let inModel = false;
  let eqIdx = 0;
  let stmtStartLine = null;
  let hasContent = false;

  for (let idx = 0; idx < lines.length; idx++) {
    const lineNo = idx + 1;
    const clean = stripLineComment(lines[idx]).trim();
    if (!clean) continue;

    if (!inModel) {
      if (/\bmodel\s*;/.test(clean) || clean === "model") {
        inModel = true;
        stmtStartLine = null;
        hasContent = false;
      }
      continue;
    }

    if (/^end\s*;?/.test(clean)) {
      inModel = false;
      break;
    }

    const parts = clean.split(";");
    for (let p = 0; p < parts.length; p++) {
      const seg = parts[p].trim();
      if (seg) {
        if (stmtStartLine === null) stmtStartLine = lineNo;
        hasContent = true;
      }
      if (p < parts.length - 1 && hasContent) {
        map.set(stmtStartLine || lineNo, eqIdx);
        eqIdx += 1;
        stmtStartLine = null;
        hasContent = false;
      }
    }
  }
  return map;
}

function getCursorLine() {
  const pos = sourceEditor.selectionStart || 0;
  return sourceEditor.value.slice(0, pos).split(/\r?\n/).length;
}

function renderGutter() {
  const source = sourceEditor.value;
  const lines = source.split(/\r?\n/);
  const errLine = lastError && Number.isInteger(lastError.line) ? lastError.line : null;
  const eqLineMap = !lastError && lastAnalysis ? mapModelEquationLines(source) : new Map();
  const eqs = lastAnalysis && lastAnalysis.model ? lastAnalysis.model.equations : [];
  const tol = lastAnalysis && lastAnalysis.steady_state ? lastAnalysis.steady_state.tol : 1e-8;

  const html = [];
  for (let i = 0; i < lines.length; i++) {
    const lineNo = i + 1;
    const isErr = errLine === lineNo;
    const isActive = activeLine === lineNo;
    let markHtml = `<span class="gutter-mark"></span>`;
    let title = `Line ${lineNo}`;

    if (isErr) {
      markHtml = `<span class="gutter-mark err">!</span>`;
      title = `Line ${lineNo}, Col ${lastError.column || 1}: ${lastError.message || lastError.error}`;
    } else if (eqLineMap.has(lineNo)) {
      const eqIdx = eqLineMap.get(lineNo);
      const eqInfo = eqs[eqIdx];
      if (eqInfo) {
        const ok = Math.abs(eqInfo.residual) <= tol;
        markHtml = `<span class="gutter-mark ${ok ? "eq-ok" : "eq-warn"}">${ok ? "&#9679;" : "&#9650;"}</span>`;
        title = `Eq ${eqIdx + 1} | AST: ${eqInfo.formatted} | Res: ${fmtSci(eqInfo.residual)}`;
      }
    }

    const cls = ["gutter-row", isErr ? "is-error" : "", isActive ? "is-active" : ""].filter(Boolean).join(" ");
    html.push(
      `<div class="${cls}" data-line="${lineNo}" title="${escapeHtml(title)}">` +
      `<span class="gutter-num">${lineNo}</span>${markHtml}</div>`
    );
  }
  editorGutter.innerHTML = html.join("");
  editorGutter.scrollTop = sourceEditor.scrollTop;

  for (const row of editorGutter.querySelectorAll(".gutter-row")) {
    row.addEventListener("click", () => {
      const targetLine = Number(row.dataset.line);
      focusEditorLine(targetLine);
    });
  }
}

function focusEditorLine(lineNo) {
  const lines = sourceEditor.value.split(/\r?\n/);
  let offset = 0;
  for (let i = 0; i < Math.min(lineNo - 1, lines.length); i++) {
    offset += lines[i].length + 1;
  }
  sourceEditor.focus();
  sourceEditor.setSelectionRange(offset, offset);
  activeLine = lineNo;
  renderGutter();
  renderDiagnosticBar();
}

function renderDiagnosticBar() {
  if (lastError) {
    diagnosticPanel.classList.add("is-error");
    const hasLine = Number.isInteger(lastError.line);
    diagTitle.textContent = hasLine
      ? `Syntax / Semantic Error at Line ${lastError.line}, Col ${lastError.column || 1}`
      : "Evaluation / Model Error";
    diagMeta.textContent = "Fix source and re-compile";

    const msg = escapeHtml(lastError.message || lastError.error || "Unknown error");
    let codeSnippet = "";
    if (hasLine) {
      const lines = sourceEditor.value.split(/\r?\n/);
      const rawLine = lines[lastError.line - 1] ?? "";
      const col = Math.max(1, Number(lastError.column) || 1);
      const caret = " ".repeat(Math.max(0, col - 1)) + "^";
      codeSnippet = `<div class="diag-code">${escapeHtml(rawLine)}\n${caret}</div>`;
    }
    diagBody.innerHTML = `<div>${msg}</div>${codeSnippet}`;
    return;
  }

  diagnosticPanel.classList.remove("is-error");
  if (!lastAnalysis) {
    diagTitle.textContent = "Waiting for model compilation...";
    diagMeta.textContent = "Ctrl+Enter to compile";
    diagBody.textContent = "";
    return;
  }

  const eqMap = mapModelEquationLines(sourceEditor.value);
  const eqs = lastAnalysis.model.equations || [];
  if (eqMap.has(activeLine)) {
    const eqIdx = eqMap.get(activeLine);
    const eqInfo = eqs[eqIdx];
    if (eqInfo) {
      diagTitle.textContent = `Line ${activeLine} — Equation #${eqIdx + 1} AST`;
      diagMeta.textContent = `Residual: ${fmtSci(eqInfo.residual)}`;
      diagBody.textContent = eqInfo.formatted;
      return;
    }
  }

  const ss = lastAnalysis.steady_state;
  const bk = lastAnalysis.blanchard_kahn;
  diagTitle.textContent = `Compiled ${eqs.length} equation(s) cleanly`;
  diagMeta.textContent = `SS ${ss.passed ? "PASS" : "WARN"} | BK ${bk.status.toUpperCase()}`;
  diagBody.textContent = "Click a gutter marker or equation line to inspect its canonical AST & residual.";
}

/* ---------- Summary Strip & Steady State / BK Views ---------- */
function getVariableRoles(incidence) {
  const vars = incidence.variables || [];
  const lagSum = (incidence.summary && incidence.summary["-1"]) || [];
  const leadSum = (incidence.summary && incidence.summary["+1"]) || [];
  const roles = {};
  vars.forEach((v, idx) => {
    const hasLag = Boolean(lagSum[idx]);
    const hasLead = Boolean(leadSum[idx]);
    if (hasLag && hasLead) roles[v] = "Mixed (-1, +1)";
    else if (hasLag) roles[v] = "Predetermined (-1)";
    else if (hasLead) roles[v] = "Forward (+1)";
    else roles[v] = "Static (0)";
  });
  return roles;
}

function renderSummaryAndSteadyState(data) {
  const m = data.model;
  const ss = data.steady_state;
  const nss = data.newton_steady_state;
  const bk = data.blanchard_kahn;
  const jacs = data.jacobians;

  symbolCounts.textContent =
    `${m.endogenous.length} var | ${m.exogenous.length} exo | ${m.parameters.length} param | ${m.equations.length} eq`;

  ssBadge.textContent = ss.passed ? "SS: PASS" : "SS: ABOVE TOL";
  ssBadge.className = "badge " + (ss.passed ? "ok" : "fail");

  const bkCls = bk.satisfied ? "ok" : (bk.status === "indeterminate" ? "warn" : "fail");
  bkBadge.textContent = `BK: ${bk.status.toUpperCase()}`;
  bkBadge.className = "badge " + bkCls;

  stripMetrics.innerHTML =
    `<span>Max |Res|: <strong>${fmtSci(ss.max_abs_residual)}</strong></span>` +
    `<span>Newton: <strong>${nss.iterations} it (${nss.converged ? "ok" : "no"})</strong></span>` +
    `<span>Roots (S/U/Fwd): <strong>${bk.n_stable}/${bk.n_unstable}/${bk.n_forward}</strong></span>` +
    `<span>Jac A,B,C: <strong>${jacs.dimensions.B.join("x")}</strong></span>`;

  /* BK Card */
  bkDetailBadge.textContent = bk.satisfied ? `DETERMINATE` : bk.status.toUpperCase();
  bkDetailBadge.className = "badge " + bkCls;
  bkMessage.textContent = bk.message;

  const bkMetrics = [
    ["Stable (|λ| ≤ 1)", String(bk.n_stable)],
    ["Unstable Finite", String(bk.n_unstable_finite)],
    ["Infinite Roots", String(bk.n_infinite)],
    ["Forward Vars (+1)", String(bk.n_forward)],
    ["Predetermined (-1)", String(bk.n_predetermined)],
    ["Static Vars (0)", String(bk.n_static)],
    ["Dynamic Order", String(bk.n_dynamic)],
    ["Static / Curr Rank", `${jacs.ranks.static} / ${ss.curr_jacobian_rank}`],
  ];
  bkMetricsGrid.innerHTML = bkMetrics.map(([k, v]) =>
    `<div class="metric-box"><div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div></div>`
  ).join("");

  renderBKRoots(bk);

  /* Newton SS Card */
  newtonMetaBadge.textContent = nss.converged
    ? `CONVERGED (${nss.iterations} ITERS)`
    : "NOT CONVERGED";
  newtonMetaBadge.className = "badge " + (nss.converged ? "ok" : "fail");

  const ssMetrics = [
    ["Max |Residual|", fmtSci(nss.max_abs_residual)],
    ["L2 Norm", fmtSci(nss.l2_norm)],
    ["Tolerance", fmtSci(nss.tol)],
    ["Iterations", String(nss.iterations)],
    ["Rank(B)", String(jacs.ranks.B)],
    ["Rank(A) / Rank(C)", `${jacs.ranks.A} / ${jacs.ranks.C}`],
  ];
  ssMetricsGrid.innerHTML = ssMetrics.map(([k, v]) =>
    `<div class="metric-box"><div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div></div>`
  ).join("");

  const roles = getVariableRoles(data.incidence_matrix || {});
  ssVarsBody.innerHTML = m.endogenous.map(v => {
    const initVal = m.initval[v];
    const ssVal = nss.values[v];
    const delta = (Number.isFinite(ssVal) && Number.isFinite(initVal)) ? (ssVal - initVal) : NaN;
    const role = roles[v] || "-";
    const roleBadge = role.startsWith("Forward")
      ? "warn"
      : role.startsWith("Predetermined")
        ? "info"
        : role.startsWith("Mixed")
          ? "violet"
          : "";
    return `<tr>
      <td class="mono"><strong>${escapeHtml(v)}</strong></td>
      <td><span class="badge ${roleBadge}">${escapeHtml(role)}</span></td>
      <td class="mono">${fmtNum(initVal, 6)}</td>
      <td class="mono">${fmtNum(ssVal, 6)}</td>
      <td class="mono" style="color:var(--text-dim)">${fmtSci(delta)}</td>
    </tr>`;
  }).join("") || `<tr><td colspan="5" style="color:var(--muted)">No endogenous variables declared.</td></tr>`;

  /* Parameters Table */
  paramCountNote.textContent = `${m.parameters.length} parameter(s)`;
  paramsBody.innerHTML = m.parameters.map(p => {
    const pval = m.param_values[p];
    return `<tr>
      <td class="mono">${escapeHtml(p)}</td>
      <td class="mono">${Number.isFinite(pval) ? pval : "Unassigned"}</td>
    </tr>`;
  }).join("") || `<tr><td colspan="2" style="color:var(--muted)">No parameters declared.</td></tr>`;

  /* Equations Table */
  eqTableBody.innerHTML = m.equations.map(eq => {
    const ok = Math.abs(eq.residual) <= ss.tol;
    return `<tr>
      <td class="mono">${eq.index + 1}</td>
      <td class="mono">
        <div>${escapeHtml(eq.raw_text)}</div>
        <div style="color:var(--muted);font-size:0.72rem;margin-top:2px;">AST: ${escapeHtml(eq.formatted)}</div>
      </td>
      <td class="mono" style="color:${ok ? "#86efac" : "#fca5a5"}">${fmtSci(eq.residual)}</td>
    </tr>`;
  }).join("");
}

function renderBKRoots(bk) {
  const eigs = bk.eigenvalues || [];
  const tol = bk.tol || 1e-7;
  const maxMod = Math.max(1.5, ...eigs.map(e => e.abs || 0));

  const rows = eigs.map((z, idx) => {
    const mod = z.abs;
    const isUnit = Math.abs(mod - 1.0) <= tol;
    const isStable = mod <= 1.0 + tol;
    const cls = isUnit ? "warn" : (isStable ? "ok" : "fail");
    const label = isUnit ? "Unit / Margin" : (isStable ? "Stable (|λ| ≤ 1)" : "Unstable (|λ| > 1)");
    const barPct = Math.min(100, (mod / maxMod) * 100).toFixed(1);
    const barColor = isStable ? "var(--ok)" : "var(--err)";
    return `<tr>
      <td class="mono">${idx + 1}</td>
      <td class="mono">${fmtNum(z.real, 5)}</td>
      <td class="mono">${z.imag >= 0 ? "+" : ""}${fmtNum(z.imag, 5)}i</td>
      <td class="mono">
        <span class="mod-bar-wrap"><span class="mod-bar-fill" style="width:${barPct}%;background:${barColor}"></span></span>
        ${fmtNum(mod, 5)}
      </td>
      <td><span class="badge ${cls}">${label}</span></td>
    </tr>`;
  });

  for (let i = 0; i < (bk.n_infinite || 0); i++) {
    rows.push(`<tr>
      <td class="mono">${eigs.length + i + 1}</td>
      <td class="mono">&infin;</td>
      <td class="mono">0</td>
      <td class="mono">&infin;</td>
      <td><span class="badge fail">Infinite (Unstable)</span></td>
    </tr>`);
  }

  bkRootsBody.innerHTML = rows.join("") ||
    `<tr><td colspan="5" style="color:var(--muted)">No finite dynamic eigenvalues (static system).</td></tr>`;

  /* Argand Unit Circle SVG */
  const W = 260, H = 220;
  const cx = W / 2, cy = H / 2;
  const maxExtent = Math.max(1.35, ...eigs.map(e => Math.max(Math.abs(e.real), Math.abs(e.imag)) * 1.15));
  const scale = Math.min(W, H) * 0.42 / maxExtent;
  const rUnit = scale * 1.0;

  const parts = [];
  parts.push(`<line x1="12" y1="${cy}" x2="${W - 12}" y2="${cy}" stroke="#253244" stroke-width="1" />`);
  parts.push(`<line x1="${cx}" y1="12" x2="${cx}" y2="${H - 12}" stroke="#253244" stroke-width="1" />`);
  parts.push(`<circle cx="${cx}" cy="${cy}" r="${rUnit.toFixed(2)}" fill="rgba(56,189,248,0.04)" stroke="#38bdf8" stroke-dasharray="4 3" stroke-width="1.3" />`);
  parts.push(`<text x="${(cx + rUnit + 4).toFixed(1)}" y="${cy - 4}" fill="#6c7d94" font-size="9" font-family="monospace">|z|=1</text>`);

  eigs.forEach((z, idx) => {
    const px = cx + z.real * scale;
    const py = cy - z.imag * scale;
    const isStable = z.abs <= 1.0 + tol;
    const color = isStable ? "#22c55e" : "#ef4444";
    const title = `Root ${idx + 1}: ${z.real.toFixed(4)} ${z.imag >= 0 ? "+" : ""}${z.imag.toFixed(4)}i (|λ|=${z.abs.toFixed(4)})`;
    parts.push(
      `<circle cx="${px.toFixed(2)}" cy="${py.toFixed(2)}" r="4.5" fill="${color}" stroke="#090d13" stroke-width="1.2">` +
      `<title>${escapeHtml(title)}</title></circle>`
    );
  });

  parts.push(`<text x="10" y="16" fill="#9aa9bc" font-size="10" font-family="sans-serif">Argand Unit Circle</text>`);
  bkUnitCircleSvg.innerHTML = parts.join("");
}

/* ---------- Interactive IRF Multi-Chart Grid & Hover Crosshair Tooltips ---------- */
function syncShockSelect(exogenous, currentShock) {
  const prev = currentShock || shockSelect.value;
  shockSelect.innerHTML = exogenous.map(e =>
    `<option value="${escapeHtml(e)}">${escapeHtml(e)}</option>`
  ).join("");
  if (exogenous.includes(prev)) {
    shockSelect.value = prev;
  }
}

function renderIRFGrid(data) {
  const irf = data.irf;
  const ssValues = (data.newton_steady_state && data.newton_steady_state.values) || {};

  if (!irf) {
    irfBanner.textContent = "No exogenous shock declared in this model. Declare `varexo ...;` to simulate IRFs.";
    varChips.innerHTML = "";
    irfGrid.innerHTML = `<div class="empty-state">No exogenous shocks available for IRF simulation.</div>`;
    return;
  }

  irfBanner.textContent = `${irf.note} Shock: ${irf.shock} (size=${irf.shock_size}, ρ=${irf.persistence}, horizon=${irf.horizon}Q).`;

  varChips.innerHTML = irf.variables.map((v, idx) => {
    const color = PALETTE[idx % PALETTE.length];
    const inactive = hiddenVars.has(v) ? " inactive" : "";
    return `<span class="chip${inactive}" data-var="${escapeHtml(v)}">
      <span class="swatch" style="background:${color}"></span>${escapeHtml(v)}
    </span>`;
  }).join("");

  for (const chip of varChips.querySelectorAll(".chip")) {
    chip.addEventListener("click", () => {
      const v = chip.dataset.var;
      if (hiddenVars.has(v)) hiddenVars.delete(v);
      else hiddenVars.add(v);
      renderIRFGrid(lastAnalysis);
    });
  }

  const activeVars = irf.variables.filter(v => !hiddenVars.has(v));
  if (activeVars.length === 0) {
    irfGrid.innerHTML = `<div class="empty-state">All variables hidden. Click variable chips or "Show All" to display charts.</div>`;
    return;
  }

  const W = 360, H = 175;
  const padL = 54, padR = 14, padT = 14, padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const horizon = Math.max(1, irf.horizon);

  const cardsHtml = activeVars.map(v => {
    const idx = irf.variables.indexOf(v);
    const color = PALETTE[idx % PALETTE.length];
    const series = irf.series[v] || [];

    let minY = 0, maxY = 0;
    let peakVal = 0, peakT = 0;
    series.forEach((val, t) => {
      if (!Number.isFinite(val)) return;
      if (val < minY) minY = val;
      if (val > maxY) maxY = val;
      if (Math.abs(val) > Math.abs(peakVal)) {
        peakVal = val;
        peakT = t;
      }
    });

    if (minY === maxY) {
      minY -= 0.005;
      maxY += 0.005;
    } else {
      const span = maxY - minY;
      minY -= span * 0.12;
      maxY += span * 0.12;
    }

    const xPos = t => padL + (t / horizon) * plotW;
    const yPos = y => padT + ((maxY - y) / (maxY - minY)) * plotH;
    const zeroY = Math.max(padT, Math.min(H - padB, yPos(0)));

    const svgParts = [];
    for (let g = 0; g <= 2; g++) {
      const yVal = minY + (g / 2) * (maxY - minY);
      const y = yPos(yVal);
      svgParts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#1b2533" stroke-width="1"/>`);
      svgParts.push(`<text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" fill="#6c7d94" font-size="9.5" font-family="monospace" text-anchor="end">${fmtSci(yVal)}</text>`);
    }

    const trueZeroY = yPos(0);
    if (trueZeroY >= padT && trueZeroY <= H - padB) {
      svgParts.push(`<line x1="${padL}" y1="${trueZeroY.toFixed(1)}" x2="${W - padR}" y2="${trueZeroY.toFixed(1)}" stroke="#475569" stroke-dasharray="3 3" stroke-width="1"/>`);
    }

    const xTicks = [0, Math.floor(horizon / 2), horizon];
    for (const t of xTicks) {
      svgParts.push(`<text x="${xPos(t).toFixed(1)}" y="${H - 8}" fill="#6c7d94" font-size="9.5" font-family="monospace" text-anchor="middle">t=${t}</text>`);
    }

    const pts = series.map((val, t) => `${xPos(t).toFixed(2)},${yPos(val).toFixed(2)}`);
    if (pts.length > 0) {
      const polyPts = [`${xPos(0).toFixed(2)},${zeroY.toFixed(2)}`, ...pts, `${xPos(series.length - 1).toFixed(2)},${zeroY.toFixed(2)}`].join(" ");
      svgParts.push(`<polygon points="${polyPts}" fill="${color}" fill-opacity="0.12" />`);
      svgParts.push(`<polyline fill="none" stroke="${color}" stroke-width="2.1" stroke-linejoin="round" points="${pts.join(" ")}" />`);
    }

    /* Crosshair & Hover Dot */
    svgParts.push(`<line class="irf-crosshair" x1="0" y1="${padT}" x2="0" y2="${H - padB}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="2 2" style="display:none"/>`);
    svgParts.push(`<circle class="irf-hover-dot" cx="0" cy="0" r="4" fill="${color}" stroke="#090d13" stroke-width="1.5" style="display:none"/>`);
    svgParts.push(`<rect class="irf-hit" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" />`);

    const ssVal = ssValues[v];
    const ssLabel = Number.isFinite(ssVal) ? `SS ${fmtNum(ssVal, 4)}` : "";
    const peakLabel = `Peak ${peakVal >= 0 ? "+" : ""}${fmtSci(peakVal)} (t=${peakT})`;

    return `<div class="irf-card">
      <div class="irf-card-head">
        <span class="irf-var-title"><span class="swatch" style="background:${color}"></span>${escapeHtml(v)}</span>
        <span class="irf-var-meta">${escapeHtml(ssLabel)}</span>
      </div>
      <div class="irf-var-meta" style="margin-top:-3px;">${escapeHtml(peakLabel)}</div>
      <svg class="irf-mini-svg" viewBox="0 0 ${W} ${H}" data-var="${escapeHtml(v)}" data-min="${minY}" data-max="${maxY}">
        ${svgParts.join("")}
      </svg>
    </div>`;
  }).join("");

  irfGrid.innerHTML = cardsHtml;

  const svgs = Array.from(irfGrid.querySelectorAll("svg.irf-mini-svg"));
  const updateHover = (clientX, clientY, t, focusVar) => {
    svgs.forEach(svg => {
      const v = svg.dataset.var;
      const series = irf.series[v] || [];
      const minY = Number(svg.dataset.min);
      const maxY = Number(svg.dataset.max);
      const val = series[t];
      const cx = padL + (t / horizon) * plotW;
      const cy = padT + ((maxY - val) / (maxY - minY)) * plotH;

      const line = svg.querySelector(".irf-crosshair");
      const dot = svg.querySelector(".irf-hover-dot");
      if (line) {
        line.setAttribute("x1", cx.toFixed(2));
        line.setAttribute("x2", cx.toFixed(2));
        line.style.display = "block";
      }
      if (dot && Number.isFinite(cy)) {
        dot.setAttribute("cx", cx.toFixed(2));
        dot.setAttribute("cy", cy.toFixed(2));
        dot.style.display = "block";
      }
    });

    const rows = activeVars.slice(0, 8).map(v => {
      const idx = irf.variables.indexOf(v);
      const color = PALETTE[idx % PALETTE.length];
      const val = (irf.series[v] || [])[t];
      const isFocus = v === focusVar ? " focus" : "";
      return `<div class="tt-row${isFocus}">
        <span><span class="swatch" style="background:${color};margin-right:5px;"></span>${escapeHtml(v)}</span>
        <span>${val >= 0 ? "+" : ""}${fmtSci(val)}</span>
      </div>`;
    }).join("");

    irfTooltip.innerHTML =
      `<div class="tt-head"><span>Quarter t = ${t}</span><span>Shock: ${escapeHtml(irf.shock)}</span></div>${rows}`;
    irfTooltip.classList.add("visible");

    const rect = irfTooltip.getBoundingClientRect();
    let left = clientX + 14;
    let top = clientY + 14;
    if (left + rect.width > window.innerWidth - 10) left = clientX - rect.width - 14;
    if (top + rect.height > window.innerHeight - 10) top = clientY - rect.height - 14;
    irfTooltip.style.left = `${Math.max(8, left)}px`;
    irfTooltip.style.top = `${Math.max(8, top)}px`;
  };

  const clearHover = () => {
    svgs.forEach(svg => {
      const line = svg.querySelector(".irf-crosshair");
      const dot = svg.querySelector(".irf-hover-dot");
      if (line) line.style.display = "none";
      if (dot) dot.style.display = "none";
    });
    irfTooltip.classList.remove("visible");
  };

  svgs.forEach(svg => {
    svg.addEventListener("mousemove", evt => {
      const box = svg.getBoundingClientRect();
      const relX = ((evt.clientX - box.left) / box.width) * W;
      const frac = Math.max(0, Math.min(1, (relX - padL) / plotW));
      const t = Math.round(frac * horizon);
      updateHover(evt.clientX, evt.clientY, t, svg.dataset.var);
    });
    svg.addEventListener("mouseleave", clearHover);
  });
}

/* ---------- Incidence Matrix & SVG Directed Variable-Dependency Graph ---------- */
function buildGraphFromIncidence(incidence) {
  const vars = incidence.variables || [];
  const exos = incidence.exogenous || [];
  const eqs = incidence.equations || [];
  const roles = getVariableRoles(incidence);

  const nodes = [];
  const nodeMap = new Map();

  exos.forEach(e => {
    const node = { id: `exo:${e}`, label: e, kind: "exo", role: "Exogenous Shock", equations: new Set() };
    nodes.push(node);
    nodeMap.set(node.id, node);
  });

  vars.forEach(v => {
    const node = { id: `var:${v}`, label: v, kind: "endo", role: roles[v] || "Static (0)", equations: new Set() };
    nodes.push(node);
    nodeMap.set(node.id, node);
  });

  const edgeMap = new Map();
  const addEdge = (from, to, type, eqNum) => {
    const key = `${from}->${to}:${type}`;
    if (!edgeMap.has(key)) {
      edgeMap.set(key, { from, to, type, eqs: new Set() });
    }
    edgeMap.get(key).eqs.add(eqNum);
  };

  eqs.forEach(eq => {
    const eqNum = eq.equation + 1;
    const lagVars = eq.lag || [];
    const currVars = eq.curr || [];
    const leadVars = eq.lead || [];
    const exoVars = eq.exo || [];

    const targets = currVars.length > 0 ? currVars : [...new Set([...lagVars, ...leadVars])];
    [...lagVars, ...currVars, ...leadVars].forEach(v => {
      const n = nodeMap.get(`var:${v}`);
      if (n) n.equations.add(eqNum);
    });
    exoVars.forEach(e => {
      const n = nodeMap.get(`exo:${e}`);
      if (n) n.equations.add(eqNum);
    });

    exoVars.forEach(e => {
      targets.forEach(t => addEdge(`exo:${e}`, `var:${t}`, "exo", eqNum));
    });

    lagVars.forEach(u => {
      targets.forEach(v => addEdge(`var:${u}`, `var:${v}`, "lag", eqNum));
    });

    leadVars.forEach(u => {
      targets.forEach(v => addEdge(`var:${u}`, `var:${v}`, "lead", eqNum));
    });

    for (let i = 0; i < currVars.length; i++) {
      for (let j = i + 1; j < currVars.length; j++) {
        addEdge(`var:${currVars[i]}`, `var:${currVars[j]}`, "curr", eqNum);
      }
    }
  });

  const edges = Array.from(edgeMap.values()).map(e => ({ ...e, eqs: Array.from(e.eqs) }));

  /* Deterministic layered + spring-relaxed layout */
  const W = 860, H = 430;
  const exoNodes = nodes.filter(n => n.kind === "exo");
  const endoNodes = nodes.filter(n => n.kind === "endo");

  exoNodes.forEach((n, idx) => {
    n.x = 95;
    n.y = ((idx + 1) / (exoNodes.length + 1)) * (H - 80) + 40;
    n.fixedX = true;
  });

  const cx = exoNodes.length > 0 ? 505 : 430;
  const cy = H / 2;
  const rx = exoNodes.length > 0 ? 250 : 300;
  const ry = 152;
  endoNodes.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / Math.max(1, endoNodes.length) - Math.PI / 2;
    n.x = cx + rx * Math.cos(angle);
    n.y = cy + ry * Math.sin(angle);
  });

  /* Mild deterministic repulsion + attraction for non-overlapping readability */
  for (let iter = 0; iter < 90; iter++) {
    for (let i = 0; i < endoNodes.length; i++) {
      const a = endoNodes[i];
      let fx = (cx - a.x) * 0.015;
      let fy = (cy - a.y) * 0.015;

      for (let j = 0; j < nodes.length; j++) {
        const b = nodes[j];
        if (a === b) continue;
        const dx = a.x - b.x;
        const dy = a.y - b.y;
        const distSq = dx * dx + dy * dy + 1;
        if (distSq < 19000) {
          const rep = 4200 / distSq;
          fx += (dx / Math.sqrt(distSq)) * rep;
          fy += (dy / Math.sqrt(distSq)) * rep;
        }
      }

      a.x = Math.max(210, Math.min(W - 75, a.x + fx * 0.35));
      a.y = Math.max(52, Math.min(H - 48, a.y + fy * 0.35));
    }
  }

  return { nodes, nodeMap, edges };
}

function renderDependencyGraph(incidence) {
  cachedGraphData = buildGraphFromIncidence(incidence);
  const { nodes, nodeMap, edges } = cachedGraphData;
  const showCurr = toggleCurrEdges.checked;

  if (nodes.length === 0) {
    depGraphSvg.innerHTML = `<text x="430" y="215" fill="#6c7d94" font-size="13" text-anchor="middle">No variables or shocks declared.</text>`;
    return;
  }

  const visibleEdges = edges.filter(e => showCurr || e.type !== "curr");
  const defs = `
    <defs>
      <marker id="arr-exo" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#a78bfa" />
      </marker>
      <marker id="arr-lag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#38bdf8" />
      </marker>
      <marker id="arr-lead" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#f59e0b" />
      </marker>
    </defs>
  `;

  const edgeColors = { exo: "#a78bfa", lag: "#38bdf8", lead: "#f59e0b", curr: "#64748b" };

  const edgeSvg = visibleEdges.map(e => {
    const a = nodeMap.get(e.from);
    const b = nodeMap.get(e.to);
    if (!a || !b) return "";

    const color = edgeColors[e.type];
    const isDashed = e.type === "lead" ? ' stroke-dasharray="5 3"' : "";
    const marker = e.type === "curr" ? "" : ` marker-end="url(#arr-${e.type})"`;
    const isDim = selectedGraphNode && e.from !== selectedGraphNode && e.to !== selectedGraphNode;
    const cls = `graph-edge${isDim ? " graph-dim" : ""}`;
    const tip = `${a.label} -> ${b.label} (${e.type}, Eq ${e.eqs.join(",")})`;

    if (e.from === e.to) {
      const r = 24;
      const offset = e.type === "lead" ? -1 : 1;
      const sx = a.x - 10;
      const sy = a.y - 18;
      const ex = a.x + 12;
      const ey = a.y - 18;
      const cy = a.y - (56 + (offset > 0 ? 14 : 0));
      return `<path class="${cls}" d="M ${sx} ${sy} C ${a.x - r} ${cy}, ${a.x + r} ${cy}, ${ex} ${ey}" fill="none" stroke="${color}" stroke-width="1.6"${isDashed}${marker}><title>${escapeHtml(tip)}</title></path>`;
    }

    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist;
    const uy = dy / dist;
    const padA = a.kind === "exo" ? 28 : 24;
    const padB = b.kind === "exo" ? 28 : 26;
    const sx = a.x + ux * padA;
    const sy = a.y + uy * padA;
    const ex = b.x - ux * padB;
    const ey = b.y - uy * padB;

    const curveSign = e.type === "lead" ? -1 : (e.type === "lag" ? 1 : 0.35);
    const curveAmt = Math.min(34, dist * 0.14) * curveSign;
    const mx = (sx + ex) / 2 - uy * curveAmt;
    const my = (sy + ey) / 2 + ux * curveAmt;

    return `<path class="${cls}" d="M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${mx.toFixed(1)} ${my.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}" fill="none" stroke="${color}" stroke-width="${e.type === "curr" ? 1.15 : 1.7}" stroke-opacity="${e.type === "curr" ? 0.45 : 0.9}"${isDashed}${marker}><title>${escapeHtml(tip)}</title></path>`;
  }).join("");

  const connectedIds = new Set();
  if (selectedGraphNode) {
    connectedIds.add(selectedGraphNode);
    visibleEdges.forEach(e => {
      if (e.from === selectedGraphNode) connectedIds.add(e.to);
      if (e.to === selectedGraphNode) connectedIds.add(e.from);
    });
  }

  const nodeSvg = nodes.map(n => {
    const isDim = selectedGraphNode && !connectedIds.has(n.id);
    const isSelected = selectedGraphNode === n.id;
    let fill = "#162130", stroke = "#64748b";
    if (n.kind === "exo") { fill = "#231942"; stroke = "#a78bfa"; }
    else if (n.role.startsWith("Forward")) { fill = "#2b2010"; stroke = "#f59e0b"; }
    else if (n.role.startsWith("Predetermined")) { fill = "#0f2436"; stroke = "#38bdf8"; }
    else if (n.role.startsWith("Mixed")) { fill = "#221b38"; stroke = "#c084fc"; }
    else { fill = "#132620"; stroke = "#22c55e"; }

    const cls = `graph-node${isDim ? " graph-dim" : ""}`;
    const sw = isSelected ? 3 : 1.7;

    if (n.kind === "exo") {
      return `<g class="${cls}" data-node="${escapeHtml(n.id)}">
        <rect x="${(n.x - 30).toFixed(1)}" y="${(n.y - 14).toFixed(1)}" width="60" height="28" rx="14" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
        <text x="${n.x.toFixed(1)}" y="${(n.y + 4).toFixed(1)}" fill="#ede9fe" font-size="11.5" font-family="monospace" font-weight="700" text-anchor="middle">${escapeHtml(n.label)}</text>
      </g>`;
    }

    return `<g class="${cls}" data-node="${escapeHtml(n.id)}">
      <circle cx="${n.x.toFixed(1)}" cy="${n.y.toFixed(1)}" r="21" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" />
      <text x="${n.x.toFixed(1)}" y="${(n.y + 4).toFixed(1)}" fill="#e6edf3" font-size="12" font-family="monospace" font-weight="700" text-anchor="middle">${escapeHtml(n.label)}</text>
    </g>`;
  }).join("");

  depGraphSvg.innerHTML = defs + edgeSvg + nodeSvg;

  for (const g of depGraphSvg.querySelectorAll(".graph-node")) {
    g.addEventListener("click", () => {
      const id = g.dataset.node;
      selectedGraphNode = selectedGraphNode === id ? null : id;
      renderDependencyGraph(incidence);
      updateGraphInspector(id);
    });
  }
  updateGraphInspector(selectedGraphNode);
}

function updateGraphInspector(nodeId) {
  if (!cachedGraphData || !nodeId) {
    graphInspector.textContent = "Hover or click any node in the graph to inspect its lead/lag dependencies and equations.";
    return;
  }
  const node = cachedGraphData.nodeMap.get(nodeId);
  if (!node) return;
  const incoming = cachedGraphData.edges
    .filter(e => e.to === nodeId)
    .map(e => `${cachedGraphData.nodeMap.get(e.from)?.label} (${e.type})`);
  const outgoing = cachedGraphData.edges
    .filter(e => e.from === nodeId)
    .map(e => `${cachedGraphData.nodeMap.get(e.to)?.label} (${e.type})`);
  const eqList = Array.from(node.equations).sort((a, b) => a - b).join(", ") || "-";

  graphInspector.innerHTML =
    `<strong>${escapeHtml(node.label)}</strong> &middot; <span class="badge info">${escapeHtml(node.role)}</span> ` +
    `&middot; Equations: <span class="mono">${escapeHtml(eqList)}</span><br/>` +
    `<span style="color:var(--muted)">Incoming:</span> <span class="mono">${escapeHtml(incoming.join(", ") || "none")}</span> &nbsp;|&nbsp; ` +
    `<span style="color:var(--muted)">Outgoing:</span> <span class="mono">${escapeHtml(outgoing.join(", ") || "none")}</span>`;
}

function renderIncidenceTable(incidence) {
  const vars = incidence.variables || [];
  const exos = incidence.exogenous || [];
  const lag = incidence.lag || [];
  const curr = incidence.curr || [];
  const lead = incidence.lead || [];
  const exo = incidence.exo || [];

  if (vars.length === 0 && exos.length === 0) {
    incidenceMatrixContainer.innerHTML = `<div class="empty-state">No incidence data available.</div>`;
    return;
  }

  const headCols = [
    ...vars.map(v => `<th class="inc-cell">${escapeHtml(v)}</th>`),
    ...exos.map(e => `<th class="inc-cell" style="color:var(--violet)">${escapeHtml(e)}</th>`),
  ].join("");

  const nEq = Math.max(lag.length, curr.length, lead.length);
  const bodyRows = [];
  for (let i = 0; i < nEq; i++) {
    const varCells = vars.map((v, j) => {
      const tags = [];
      if (lag[i] && lag[i][j]) tags.push(`<span class="inc-tag inc-lag">-1</span>`);
      if (curr[i] && curr[i][j]) tags.push(`<span class="inc-tag inc-curr">0</span>`);
      if (lead[i] && lead[i][j]) tags.push(`<span class="inc-tag inc-lead">+1</span>`);
      return `<td class="inc-cell">${tags.join("") || '<span style="color:#2b3a4f">&middot;</span>'}</td>`;
    }).join("");
    const exoCells = exos.map((e, k) => {
      const has = exo[i] && exo[i][k];
      return `<td class="inc-cell">${has ? '<span class="inc-tag inc-exo">exo</span>' : '<span style="color:#2b3a4f">&middot;</span>'}</td>`;
    }).join("");
    bodyRows.push(`<tr><td class="mono">Eq ${i + 1}</td>${varCells}${exoCells}</tr>`);
  }

  const summary = incidence.summary || {};
  const sumCells = [
    ...vars.map((v, j) => {
      const tags = [];
      if (summary["-1"] && summary["-1"][j]) tags.push(`<span class="inc-tag inc-lag">-1</span>`);
      if (summary["0"] && summary["0"][j]) tags.push(`<span class="inc-tag inc-curr">0</span>`);
      if (summary["+1"] && summary["+1"][j]) tags.push(`<span class="inc-tag inc-lead">+1</span>`);
      return `<td class="inc-cell">${tags.join("") || "-"}</td>`;
    }),
    ...exos.map(() => `<td class="inc-cell"><span class="inc-tag inc-exo">exo</span></td>`),
  ].join("");

  incidenceMatrixContainer.innerHTML = `<table>
    <thead><tr><th>Equation</th>${headCols}</tr></thead>
    <tbody>
      ${bodyRows.join("")}
      <tr style="background:var(--panel-alt);font-weight:600;">
        <td class="mono">Summary</td>${sumCells}
      </tr>
    </tbody>
  </table>`;
}

/* ---------- Parameter Sliders (Up to 4 Live Parameters) ---------- */
function computeSliderRange(baseVal) {
  if (!Number.isFinite(baseVal) || baseVal === 0) {
    return { min: -1, max: 1, step: 0.01 };
  }
  if (baseVal > 0 && baseVal < 1) {
    if (baseVal >= 0.9) {
      const min = Math.max(0.05, Number((baseVal - 0.15).toFixed(4)));
      const max = Math.min(0.999, Number((baseVal + 0.009).toFixed(4)));
      return { min, max, step: 0.001 };
    }
    const min = Math.max(0.0005, Number((baseVal * 0.25).toFixed(5)));
    const max = Math.min(0.99, Number((baseVal * 1.75).toFixed(5)));
    const step = Number(Math.max(0.0001, (max - min) / 100).toPrecision(2));
    return { min, max, step };
  }
  if (baseVal >= 1) {
    const min = Number((baseVal * 0.5).toFixed(4));
    const max = Number((baseVal * 2.0).toFixed(4));
    const step = Number(Math.max(0.001, (max - min) / 100).toPrecision(2));
    return { min, max, step };
  }
  const min = Number((baseVal * 2.0).toFixed(4));
  const max = Number((baseVal * 0.5).toFixed(4));
  const step = Number(Math.max(0.001, (max - min) / 100).toPrecision(2));
  return { min, max, step };
}

function fmtSliderVal(val) {
  if (!Number.isFinite(val)) return "-";
  if (Math.abs(val) > 0 && Math.abs(val) < 1e-3) return val.toExponential(2);
  return Number(val.toPrecision(5)).toString();
}

function syncParamSliders(model, forceRebuild = false) {
  const params = (model && model.parameters) || [];
  const baseVals = (model && (model.base_param_values || model.param_values)) || {};
  baseParamValues = { ...baseVals };

  // Drop selected/overridden parameters that no longer exist in the model
  const paramSet = new Set(params);
  selectedSliderParams = selectedSliderParams.filter(p => paramSet.has(p));
  for (const key of Object.keys(paramOverrides)) {
    if (!paramSet.has(key)) delete paramOverrides[key];
  }

  // Default-select up to 2 numeric parameters when none are active yet
  if (selectedSliderParams.length === 0 && params.length > 0 && sliderStructureKey === "") {
    for (const p of params) {
      if (Number.isFinite(baseParamValues[p])) {
        selectedSliderParams.push(p);
        if (selectedSliderParams.length >= 2) break;
      }
    }
  }

  sliderCountBadge.textContent = `${selectedSliderParams.length} / ${MAX_PARAM_SLIDERS}`;

  const atLimit = selectedSliderParams.length >= MAX_PARAM_SLIDERS;
  paramPickerChips.innerHTML = params.map(p => {
    const isSel = selectedSliderParams.includes(p);
    const isDisabled = !isSel && atLimit;
    const cls = ["param-chip", isSel ? "selected" : "", isDisabled ? "disabled" : ""].filter(Boolean).join(" ");
    return `<button type="button" class="${cls}" data-param="${escapeHtml(p)}" aria-pressed="${isSel}" ${isDisabled ? 'disabled title="Maximum of 4 parameters selected"' : ""}>${escapeHtml(p)}</button>`;
  }).join("") || `<span class="symbol-counts">No parameters declared in model.</span>`;

  for (const chip of paramPickerChips.querySelectorAll(".param-chip")) {
    chip.addEventListener("click", () => {
      const p = chip.dataset.param;
      const idx = selectedSliderParams.indexOf(p);
      if (idx >= 0) {
        selectedSliderParams.splice(idx, 1);
        delete paramOverrides[p];
        sliderStructureKey = "";
        syncParamSliders(lastAnalysis ? lastAnalysis.model : model, true);
        runAnalyze();
      } else if (selectedSliderParams.length < MAX_PARAM_SLIDERS) {
        selectedSliderParams.push(p);
        sliderStructureKey = "";
        syncParamSliders(lastAnalysis ? lastAnalysis.model : model, true);
      }
    });
  }

  const nextKey = selectedSliderParams.map(p => `${p}:${baseParamValues[p]}`).join("|");
  if (!forceRebuild && nextKey === sliderStructureKey) {
    // Update live value pills without replacing active <input type="range"> DOM nodes
    for (const p of selectedSliderParams) {
      const pill = paramSlidersGrid.querySelector(`[data-slider-val="${CSS.escape(p)}"]`);
      const effVal = Object.prototype.hasOwnProperty.call(paramOverrides, p) ? paramOverrides[p] : baseParamValues[p];
      if (pill) pill.textContent = fmtSliderVal(effVal);
    }
    return;
  }
  sliderStructureKey = nextKey;

  if (selectedSliderParams.length === 0) {
    paramSlidersGrid.innerHTML = `<div class="symbol-counts">Pick up to ${MAX_PARAM_SLIDERS} parameters above to explore live steady-state and IRF sensitivity.</div>`;
    return;
  }

  paramSlidersGrid.innerHTML = selectedSliderParams.map(p => {
    const baseVal = Number(baseParamValues[p]);
    const effVal = Object.prototype.hasOwnProperty.call(paramOverrides, p) ? Number(paramOverrides[p]) : baseVal;
    const range = computeSliderRange(baseVal);
    const min = Math.min(range.min, effVal);
    const max = Math.max(range.max, effVal);
    return `<div class="param-slider-item" data-param-card="${escapeHtml(p)}">
      <div class="param-slider-top">
        <span class="param-slider-name">${escapeHtml(p)}</span>
        <div class="param-slider-controls">
          <span class="mono-pill" data-slider-val="${escapeHtml(p)}">${escapeHtml(fmtSliderVal(effVal))}</span>
          <button type="button" class="param-slider-remove" data-remove-param="${escapeHtml(p)}" title="Remove slider">&times;</button>
        </div>
      </div>
      <input type="range" data-param-slider="${escapeHtml(p)}" min="${min}" max="${max}" step="${range.step}" value="${effVal}" aria-label="Slider for ${escapeHtml(p)}" />
      <div class="param-slider-foot">
        <span>${fmtSliderVal(min)}</span>
        <span>base ${fmtSliderVal(baseVal)}</span>
        <span>${fmtSliderVal(max)}</span>
      </div>
    </div>`;
  }).join("");

  for (const input of paramSlidersGrid.querySelectorAll("input[data-param-slider]")) {
    const p = input.dataset.paramSlider;
    input.addEventListener("input", () => {
      const val = Number(input.value);
      paramOverrides[p] = val;
      const pill = paramSlidersGrid.querySelector(`[data-slider-val="${CSS.escape(p)}"]`);
      if (pill) pill.textContent = fmtSliderVal(val);
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(runAnalyze, 110);
    });
    input.addEventListener("change", () => {
      paramOverrides[p] = Number(input.value);
      clearTimeout(sliderTimer);
      runAnalyze();
    });
  }

  for (const btn of paramSlidersGrid.querySelectorAll("button[data-remove-param]")) {
    btn.addEventListener("click", () => {
      const p = btn.dataset.removeParam;
      selectedSliderParams = selectedSliderParams.filter(item => item !== p);
      delete paramOverrides[p];
      sliderStructureKey = "";
      syncParamSliders(lastAnalysis ? lastAnalysis.model : model, true);
      runAnalyze();
    });
  }
}

/* ---------- IRF Export (CSV / JSON) ---------- */
async function exportIRF(format) {
  const rawShockSize = Number(shockSizeInput.value);
  const shockSize = Number.isFinite(rawShockSize) ? rawShockSize : 0.01;
  const rawPersistence = Number(persistenceInput.value);
  const persistence = Number.isFinite(rawPersistence) ? rawPersistence : 0.0;

  const payload = {
    source: sourceEditor.value,
    shock: shockSelect.value || null,
    horizon: Number(horizonSlider.value) || 24,
    shock_size: shockSize,
    persistence: persistence,
    format: format,
    param_overrides: paramOverrides,
  };

  try {
    const resp = await fetch("/api/irf/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      const errData = await resp.json();
      lastError = errData;
      renderGutter();
      renderDiagnosticBar();
      return;
    }
    const blob = await resp.blob();
    const disp = resp.headers.get("Content-Disposition") || "";
    const match = disp.match(/filename="([^"]+)"/);
    const filename = match ? match[1] : `irf.${format}`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    lastError = { error: "Export failed: " + err.message, message: err.message };
    renderDiagnosticBar();
  }
}

/* ---------- Save As Model Library Modal ---------- */
function openSaveModal() {
  const current = modelsCache[Number(modelSelect.value)];
  saveModelNameInput.value = current ? current.name.replace(/\.dsge$/, "_custom.dsge") : "custom_model.dsge";
  saveModelFeedback.textContent = "";
  saveModelFeedback.className = "save-feedback";
  saveModelModal.classList.add("open");
  saveModelNameInput.focus();
  saveModelNameInput.select();
}

function closeSaveModal() {
  saveModelModal.classList.remove("open");
}

async function handleSaveModel() {
  const name = saveModelNameInput.value.trim();
  if (!name) {
    saveModelFeedback.textContent = "Please enter a model filename.";
    saveModelFeedback.className = "save-feedback error";
    return;
  }
  confirmSaveModelBtn.disabled = true;
  saveModelFeedback.textContent = "Validating and saving...";
  saveModelFeedback.className = "save-feedback";

  try {
    const resp = await fetch("/api/models", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, source: sourceEditor.value }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      saveModelFeedback.textContent = data.error || data.message || "Failed to save model.";
      saveModelFeedback.className = "save-feedback error";
      lastError = data;
      renderGutter();
      renderDiagnosticBar();
      return;
    }
    modelsCache = data.models || modelsCache;
    modelSelect.innerHTML = modelsCache.map((m, idx) =>
      `<option value="${idx}">${escapeHtml(m.name)}</option>`
    ).join("");
    const savedIdx = modelsCache.findIndex(m => m.name === data.name);
    if (savedIdx >= 0) {
      modelSelect.value = String(savedIdx);
    }
    saveModelFeedback.textContent = `Saved ${data.name} to library.`;
    saveModelFeedback.className = "save-feedback ok";
    setTimeout(closeSaveModal, 450);
  } catch (err) {
    saveModelFeedback.textContent = "Network error: " + err.message;
    saveModelFeedback.className = "save-feedback error";
  } finally {
    confirmSaveModelBtn.disabled = false;
  }
}

/* ---------- API Compile / Analyze Lifecycle ---------- */
async function runAnalyze() {
  compileStatusPill.textContent = "COMPILING...";
  compileStatusPill.className = "badge info";
  analyzeBtn.disabled = true;

  const rawShockSize = Number(shockSizeInput.value);
  const shockSize = Number.isFinite(rawShockSize) ? rawShockSize : 0.01;
  const rawPersistence = Number(persistenceInput.value);
  const persistence = Number.isFinite(rawPersistence) ? rawPersistence : 0.0;

  const payload = {
    source: sourceEditor.value,
    shock: shockSelect.value || null,
    horizon: Number(horizonSlider.value) || 24,
    shock_size: shockSize,
    persistence: persistence,
    param_overrides: paramOverrides,
  };

  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      lastError = data;
      compileStatusPill.textContent = Number.isInteger(data.line)
        ? `ERROR L${data.line}:${data.column || 1}`
        : "ERROR";
      compileStatusPill.className = "badge fail";
      renderGutter();
      renderDiagnosticBar();
      return;
    }

    lastError = null;
    lastAnalysis = data;
    compileStatusPill.textContent = "COMPILED";
    compileStatusPill.className = "badge ok";

    syncShockSelect(data.model.exogenous, data.irf ? data.irf.shock : null);
    syncParamSliders(data.model);
    renderGutter();
    renderDiagnosticBar();
    renderSummaryAndSteadyState(data);
    renderIRFGrid(data);
    renderDependencyGraph(data.incidence_matrix || {});
    renderIncidenceTable(data.incidence_matrix || {});
  } catch (err) {
    lastError = { error: "Request error: " + err.message, message: err.message };
    compileStatusPill.textContent = "NETWORK ERR";
    compileStatusPill.className = "badge fail";
    renderGutter();
    renderDiagnosticBar();
  } finally {
    analyzeBtn.disabled = false;
  }
}

async function init() {
  try {
    const resp = await fetch("/api/models");
    const data = await resp.json();
    modelsCache = data.models || [];
    modelSelect.innerHTML = modelsCache.map((m, idx) =>
      `<option value="${idx}">${escapeHtml(m.name)}</option>`
    ).join("");

    if (modelsCache.length > 0) {
      sourceEditor.value = modelsCache[0].source;
      renderGutter();
      await runAnalyze();
    }
  } catch (err) {
    lastError = { error: "Failed to load models: " + err.message, message: err.message };
    renderDiagnosticBar();
  }
}

/* ---------- Event Wiring ---------- */
modelSelect.addEventListener("change", () => {
  const item = modelsCache[Number(modelSelect.value)];
  if (item) {
    hiddenVars.clear();
    selectedGraphNode = null;
    selectedSliderParams = [];
    paramOverrides = {};
    sliderStructureKey = "";
    shockSelect.innerHTML = "";
    sourceEditor.value = item.source;
    activeLine = 1;
    renderGutter();
    runAnalyze();
  }
});

saveAsBtn.addEventListener("click", openSaveModal);
cancelSaveModelBtn.addEventListener("click", closeSaveModal);
confirmSaveModelBtn.addEventListener("click", handleSaveModel);
saveModelModal.addEventListener("click", evt => {
  if (evt.target === saveModelModal) closeSaveModal();
});
saveModelNameInput.addEventListener("keydown", evt => {
  if (evt.key === "Enter") {
    evt.preventDefault();
    handleSaveModel();
  } else if (evt.key === "Escape") {
    closeSaveModal();
  }
});

exportCsvBtn.addEventListener("click", () => exportIRF("csv"));
exportJsonBtn.addEventListener("click", () => exportIRF("json"));

resetSlidersBtn.addEventListener("click", () => {
  paramOverrides = {};
  sliderStructureKey = "";
  if (lastAnalysis && lastAnalysis.model) {
    syncParamSliders(lastAnalysis.model, true);
  }
  runAnalyze();
});

sourceEditor.addEventListener("scroll", () => {
  editorGutter.scrollTop = sourceEditor.scrollTop;
});

sourceEditor.addEventListener("input", () => {
  activeLine = getCursorLine();
  renderGutter();
  if (autoCompileToggle.checked) {
    clearTimeout(autoCompileTimer);
    autoCompileTimer = setTimeout(runAnalyze, 450);
  }
});

["click", "keyup"].forEach(ev => {
  sourceEditor.addEventListener(ev, () => {
    const line = getCursorLine();
    if (line !== activeLine) {
      activeLine = line;
      renderGutter();
      renderDiagnosticBar();
    }
  });
});

sourceEditor.addEventListener("keydown", evt => {
  if ((evt.ctrlKey || evt.metaKey) && evt.key === "Enter") {
    evt.preventDefault();
    clearTimeout(autoCompileTimer);
    runAnalyze();
    return;
  }
  if (evt.key === "Tab") {
    evt.preventDefault();
    const start = sourceEditor.selectionStart;
    const end = sourceEditor.selectionEnd;
    sourceEditor.value = sourceEditor.value.slice(0, start) + "    " + sourceEditor.value.slice(end);
    sourceEditor.selectionStart = sourceEditor.selectionEnd = start + 4;
    renderGutter();
  }
});

horizonSlider.addEventListener("input", () => {
  horizonValue.textContent = `${horizonSlider.value} Q`;
  clearTimeout(horizonTimer);
  horizonTimer = setTimeout(runAnalyze, 120);
});
horizonSlider.addEventListener("change", () => {
  clearTimeout(horizonTimer);
  runAnalyze();
});

shockSelect.addEventListener("change", runAnalyze);
shockSizeInput.addEventListener("change", runAnalyze);
persistenceInput.addEventListener("change", runAnalyze);
analyzeBtn.addEventListener("click", () => {
  clearTimeout(autoCompileTimer);
  runAnalyze();
});

showAllVarsBtn.addEventListener("click", () => {
  hiddenVars.clear();
  if (lastAnalysis) renderIRFGrid(lastAnalysis);
});

toggleCurrEdges.addEventListener("change", () => {
  if (lastAnalysis) renderDependencyGraph(lastAnalysis.incidence_matrix || {});
});

resetGraphBtn.addEventListener("click", () => {
  selectedGraphNode = null;
  if (lastAnalysis) renderDependencyGraph(lastAnalysis.incidence_matrix || {});
});

init();
</script>
</body>
</html>
"""


class DSGEHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the DSGE preview UI and JSON API."""

    models_dir: Path = _default_models_dir()

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_download(self, status: int, content_type: str, filename: str, text_body: str) -> None:
        body = text_body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            self._send_html(HTTPStatus.OK, _INDEX_HTML)
            return

        if self.path == "/api/models":
            models = _load_models(self.models_dir)
            self._send_json(HTTPStatus.OK, {"models": models})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {self.path}"})

    def _read_json_payload(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length header"})
            return None

        raw_body = self.rfile.read(length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return None

        if not isinstance(payload, dict) or not isinstance(payload.get("source"), str):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Request JSON must include a string 'source' field"},
            )
            return None
        return payload

    def _run_with_model_errors(self, fn: Any) -> None:
        try:
            result = fn()
        except (LexerError, ParseError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error": str(exc),
                    "message": exc.message,
                    "line": exc.line,
                    "column": exc.column,
                },
            )
            return
        except EvaluationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.OK, result)

    def _parse_param_overrides(self, payload: dict[str, Any]) -> dict[str, float] | None:
        raw = payload.get("param_overrides")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("'param_overrides' must be an object mapping parameter names to numbers")
        return {str(k): float(v) for k, v in raw.items()}

    def do_POST(self) -> None:
        if self.path not in (
            "/api/analyze",
            "/api/incidence",
            "/api/steady-state",
            "/api/models",
            "/api/irf/export",
        ):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {self.path}"})
            return

        payload = self._read_json_payload()
        if payload is None:
            return
        source = payload["source"]

        if self.path == "/api/models":
            raw_name = payload.get("name")
            if not isinstance(raw_name, str) or not raw_name.strip():
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Request JSON must include a non-empty string 'name' field"},
                )
                return

            def _handle_save() -> dict[str, Any]:
                try:
                    return save_model_source(self.models_dir, raw_name, source)
                except ValueError as exc:
                    raise EvaluationError(str(exc)) from exc

            self._run_with_model_errors(_handle_save)
            return

        if self.path == "/api/irf/export":
            shock = payload.get("shock")
            horizon = payload.get("horizon", 24)
            shock_size = payload.get("shock_size", 0.01)
            persistence = payload.get("persistence", 0.0)
            use_newton = bool(payload.get("use_newton", True))
            fmt = payload.get("format", "csv")
            if not isinstance(fmt, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "'format' must be 'csv' or 'json'"})
                return
            try:
                horizon_int = int(horizon)
                shock_size_float = float(shock_size)
                persistence_float = float(persistence)
                param_overrides = self._parse_param_overrides(payload)
            except (TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid export option: {exc}"})
                return

            try:
                content_type, filename, body_text = export_irf_source(
                    source=source,
                    fmt=fmt,
                    shock=shock if isinstance(shock, str) and shock else None,
                    horizon=horizon_int,
                    shock_size=shock_size_float,
                    persistence=persistence_float,
                    use_newton=use_newton,
                    param_overrides=param_overrides,
                )
            except (LexerError, ParseError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": str(exc),
                        "message": exc.message,
                        "line": exc.line,
                        "column": exc.column,
                    },
                )
                return
            except EvaluationError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_download(HTTPStatus.OK, content_type, filename, body_text)
            return

        if self.path == "/api/incidence":
            def _handle_incidence() -> dict[str, Any]:
                spec = parse_model(source)
                return {
                    "endogenous": list(spec.endogenous),
                    "exogenous": list(spec.exogenous),
                    "incidence_matrix": extract_incidence_matrix(spec).to_dict(),
                }

            self._run_with_model_errors(_handle_incidence)
            return

        if self.path == "/api/steady-state":
            initial_guess = payload.get("initial_guess")
            if initial_guess is not None and not isinstance(initial_guess, dict):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "'initial_guess' must be an object mapping variable names to numbers"},
                )
                return
            try:
                parsed_guess = (
                    {str(k): float(v) for k, v in initial_guess.items()}
                    if initial_guess is not None
                    else None
                )
                tol = float(payload.get("tol", 1e-10))
                max_iter = int(payload.get("max_iter", 100))
                damping = float(payload.get("damping", 1.0))
            except (TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid solver option: {exc}"})
                return

            def _handle_steady_state() -> dict[str, Any]:
                spec = parse_model(source)
                sol = solve_steady_state(
                    spec,
                    initial_guess=parsed_guess,
                    tol=tol,
                    max_iter=max_iter,
                    damping=damping,
                )
                ss_report = check_steady_state(spec, values=sol.values)
                jacs = ss_report.jacobians
                bk = blanchard_kahn_check(spec, values=sol.values, jacs=jacs)
                return {
                    "newton_steady_state": _serialize_newton_solution(sol),
                    "jacobians": _serialize_jacobians_meta(
                        spec, jacs, ss_report.static_jacobian_rank
                    ),
                    "blanchard_kahn": _serialize_blanchard_kahn(bk),
                }

            self._run_with_model_errors(_handle_steady_state)
            return

        shock = payload.get("shock")
        horizon = payload.get("horizon", 24)
        shock_size = payload.get("shock_size", 0.01)
        persistence = payload.get("persistence", 0.0)
        use_newton = bool(payload.get("use_newton", True))

        try:
            horizon_int = int(horizon)
            shock_size_float = float(shock_size)
            persistence_float = float(persistence)
            param_overrides = self._parse_param_overrides(payload)
        except (TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid numeric option: {exc}"})
            return

        self._run_with_model_errors(
            lambda: analyze_source(
                source=source,
                shock=shock if isinstance(shock, str) and shock else None,
                horizon=horizon_int,
                shock_size=shock_size_float,
                persistence=persistence_float,
                use_newton=use_newton,
                param_overrides=param_overrides,
            )
        )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8081,
    models_dir: Path | str | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance for the DSGE preview UI."""
    resolved_dir = Path(models_dir) if models_dir is not None else _default_models_dir()

    class ConfiguredHandler(DSGEHandler):
        pass

    ConfiguredHandler.models_dir = resolved_dir
    return ThreadingHTTPServer((host, port), ConfiguredHandler)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for launching the local DSGE equation & IRF preview server."""
    parser = argparse.ArgumentParser(
        description="Run the local DSGE model compiler Chrome preview server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8081, help="Bind port (default: 8081)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Optional directory containing .dsge model files",
    )
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, models_dir=args.models_dir)
    actual_host, actual_port = server.server_address
    url = f"http://{actual_host}:{actual_port}/"
    print(f"DSGE preview server listening on {url}")

    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
