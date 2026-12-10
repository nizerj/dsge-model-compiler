"""Local HTTP server and self-contained Chrome UI for DSGE AST, steady-state, and IRF preview."""

from __future__ import annotations

import argparse
import json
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
    blanchard_kahn_check,
    check_steady_state,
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
) -> dict[str, Any]:
    """Parse a DSGE DSL string and return incidence, Newton steady-state, Jacobian, BK, and IRF data."""
    spec = parse_model(source)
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


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DSGE Model Compiler — Equation &amp; IRF Preview</title>
<style>
  :root {
    --bg: #0f1419;
    --panel: #171f27;
    --panel-alt: #1d2731;
    --border: #2a3744;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 20px;
    border-bottom: 1px solid var(--border);
    background: var(--panel);
  }
  header h1 {
    margin: 0;
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.01em;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  label {
    font-size: 0.82rem;
    color: var(--muted);
    display: flex;
    align-items: center;
    gap: 6px;
  }
  select, input, button {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 0.85rem;
  }
  input[type="number"] { width: 82px; }
  button.primary {
    background: var(--accent);
    color: #06131f;
    border-color: var(--accent);
    font-weight: 600;
    cursor: pointer;
  }
  button.primary:hover { filter: brightness(1.08); }
  main {
    display: grid;
    grid-template-columns: minmax(340px, 42%) minmax(420px, 58%);
    gap: 16px;
    padding: 16px 20px;
    min-height: calc(100vh - 64px);
  }
  @media (max-width: 980px) {
    main { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .card h2 {
    margin: 0;
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--text);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  textarea {
    width: 100%;
    min-height: 440px;
    flex: 1;
    background: #0b0f14;
    color: #dbe7f3;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 12px;
    font-family: var(--mono);
    font-size: 0.82rem;
    line-height: 1.5;
    resize: vertical;
  }
  .error-box {
    display: none;
    padding: 10px 12px;
    border-radius: 6px;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid var(--err);
    color: #fecaca;
    font-family: var(--mono);
    font-size: 0.8rem;
  }
  .error-box.visible { display: block; }
  .metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
  }
  .metric {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 9px 11px;
  }
  .metric .k { font-size: 0.75rem; color: var(--muted); }
  .metric .v { font-size: 0.95rem; font-weight: 600; font-family: var(--mono); margin-top: 2px; }
  .badge {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .badge.ok { background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid var(--ok); }
  .badge.fail { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid var(--err); }
  .note-banner {
    font-size: 0.78rem;
    color: #fde68a;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.4);
    border-radius: 6px;
    padding: 8px 10px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
  }
  th, td {
    text-align: left;
    padding: 7px 8px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }
  th { color: var(--muted); font-weight: 600; }
  td.mono { font-family: var(--mono); word-break: break-word; }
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
    font-size: 0.78rem;
    font-family: var(--mono);
    cursor: pointer;
    user-select: none;
  }
  .chip.inactive { opacity: 0.42; }
  .swatch { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  svg.irf-svg {
    width: 100%;
    height: 290px;
    background: #0b0f14;
    border: 1px solid var(--border);
    border-radius: 6px;
    display: block;
  }
  .right-col { display: flex; flex-direction: column; gap: 16px; }
</style>
</head>
<body>
<header>
  <h1>DSGE Model Compiler &mdash; AST, Steady-State &amp; IRF Preview</h1>
  <div class="controls">
    <label>Model
      <select id="modelSelect"></select>
    </label>
    <label>Shock
      <select id="shockSelect"></select>
    </label>
    <label>Horizon
      <input id="horizonInput" type="number" min="4" max="120" value="24" />
    </label>
    <label>Shock Size
      <input id="shockSizeInput" type="number" step="0.005" value="0.01" />
    </label>
    <button id="analyzeBtn" class="primary">Analyze Model</button>
  </div>
</header>

<main>
  <section class="card">
    <h2>
      <span>DSGE Model Source (.dsge)</span>
      <span id="symbolCounts" style="font-size:0.78rem;color:var(--muted);font-weight:400;"></span>
    </h2>
    <div id="errorBox" class="error-box"></div>
    <textarea id="sourceEditor" spellcheck="false"></textarea>
  </section>

  <section class="right-col">
    <div class="card">
      <h2>
        <span>Steady-State, Jacobian &amp; Blanchard-Kahn Diagnostics</span>
        <span style="display:flex;gap:6px;align-items:center;">
          <span id="bkBadge" class="badge ok">BK PENDING</span>
          <span id="ssBadge" class="badge ok">PENDING</span>
        </span>
      </h2>
      <div class="metrics" id="metricsGrid"></div>
    </div>

    <div class="card">
      <h2><span>Baseline IRF Preview</span></h2>
      <div id="irfBanner" class="note-banner"></div>
      <div id="varChips" class="chips"></div>
      <svg id="irfChart" class="irf-svg" viewBox="0 0 720 290" preserveAspectRatio="none"></svg>
    </div>

    <div class="card">
      <h2><span>Newton Steady-State &amp; Lead/Lag Incidence</span></h2>
      <div id="ssValuesChips" class="chips"></div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Source / Canonical AST / Incidence (-1, 0, +1)</th>
              <th>Residual</th>
            </tr>
          </thead>
          <tbody id="eqTableBody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
const PALETTE = [
  "#38bdf8", "#22c55e", "#f59e0b", "#f472b6",
  "#a78bfa", "#fb7185", "#34d399", "#facc15"
];

let modelsCache = [];
let lastAnalysis = null;
let hiddenVars = new Set();

const modelSelect = document.getElementById("modelSelect");
const shockSelect = document.getElementById("shockSelect");
const horizonInput = document.getElementById("horizonInput");
const shockSizeInput = document.getElementById("shockSizeInput");
const analyzeBtn = document.getElementById("analyzeBtn");
const sourceEditor = document.getElementById("sourceEditor");
const errorBox = document.getElementById("errorBox");
const ssBadge = document.getElementById("ssBadge");
const bkBadge = document.getElementById("bkBadge");
const ssValuesChips = document.getElementById("ssValuesChips");
const metricsGrid = document.getElementById("metricsGrid");
const eqTableBody = document.getElementById("eqTableBody");
const irfBanner = document.getElementById("irfBanner");
const varChips = document.getElementById("varChips");
const irfChart = document.getElementById("irfChart");
const symbolCounts = document.getElementById("symbolCounts");

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.add("visible");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.remove("visible");
}

function fmtSci(val) {
  if (val === 0) return "0.00e+0";
  return Math.abs(val) < 1e-3 || Math.abs(val) >= 1e4
    ? val.toExponential(2)
    : val.toFixed(6);
}

function renderMetrics(data) {
  const ss = data.steady_state;
  const nss = data.newton_steady_state;
  const bk = data.blanchard_kahn;
  const jacs = data.jacobians;

  ssBadge.textContent = ss.passed ? "STEADY STATE OK" : "RESIDUAL ABOVE TOL";
  ssBadge.className = "badge " + (ss.passed ? "ok" : "fail");

  bkBadge.textContent = `BK: ${bk.status.toUpperCase()}`;
  bkBadge.className = "badge " + (bk.satisfied ? "ok" : "fail");

  const m = data.model;
  symbolCounts.textContent =
    `${m.endogenous.length} var | ${m.exogenous.length} exo | ${m.parameters.length} param`;

  const cards = [
    ["Max |Residual|", fmtSci(ss.max_abs_residual)],
    ["Newton Iters", `${nss.iterations} (${nss.converged ? "ok" : "no"})`],
    ["BK Stable / Unstable", `${bk.n_stable} / ${bk.n_unstable} (fwd ${bk.n_forward})`],
    ["A (t+1) Shape", jacs.dimensions.A.join(" x ")],
    ["B (t) / C (t-1)", `${jacs.dimensions.B.join("x")} / ${jacs.dimensions.C.join("x")}`],
    ["D (exo) Shape", jacs.dimensions.D.join(" x ")],
  ];
  metricsGrid.innerHTML = cards.map(([k, v]) =>
    `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`
  ).join("");

  ssValuesChips.innerHTML = m.endogenous.map(v => {
    const val = nss.values[v];
    return `<span class="chip">${escapeHtml(v)} = ${Number.isFinite(val) ? val.toFixed(6) : "NaN"}</span>`;
  }).join("");
}

function renderEquations(data) {
  const eqInc = (data.incidence_matrix && data.incidence_matrix.equations) || [];
  eqTableBody.innerHTML = data.model.equations.map(eq => {
    const inc = eqInc[eq.index] || {};
    const lagStr = (inc.lag || []).join(", ") || "-";
    const currStr = (inc.curr || []).join(", ") || "-";
    const leadStr = (inc.lead || []).join(", ") || "-";
    return `
    <tr>
      <td>${eq.index + 1}</td>
      <td class="mono">
        <div>${escapeHtml(eq.raw_text)}</div>
        <div style="color:var(--muted);font-size:0.74rem;">AST: ${escapeHtml(eq.formatted)}</div>
        <div style="color:var(--accent);font-size:0.72rem;">(-1): ${escapeHtml(lagStr)} | (0): ${escapeHtml(currStr)} | (+1): ${escapeHtml(leadStr)}</div>
      </td>
      <td class="mono">${fmtSci(eq.residual)}</td>
    </tr>
  `;
  }).join("");
}

function escapeHtml(text) {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderIRF(data) {
  const irf = data.irf;
  if (!irf) {
    irfBanner.textContent = "No exogenous shock declared in this model.";
    varChips.innerHTML = "";
    irfChart.innerHTML = "";
    return;
  }
  irfBanner.textContent = irf.note;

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
      renderIRF(lastAnalysis);
    });
  }

  const activeVars = irf.variables.filter(v => !hiddenVars.has(v));
  const width = 720, height = 290;
  const padL = 62, padR = 18, padT = 18, padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  let minY = 0, maxY = 0;
  for (const v of activeVars) {
    for (const val of irf.series[v]) {
      if (Number.isFinite(val)) {
        if (val < minY) minY = val;
        if (val > maxY) maxY = val;
      }
    }
  }
  if (minY === maxY) {
    minY -= 0.01;
    maxY += 0.01;
  } else {
    const span = maxY - minY;
    minY -= span * 0.08;
    maxY += span * 0.08;
  }

  const xPos = t => padL + (irf.horizon === 0 ? 0 : (t / irf.horizon) * plotW);
  const yPos = y => padT + ((maxY - y) / (maxY - minY)) * plotH;

  const parts = [];
  for (let g = 0; g <= 4; g++) {
    const yVal = minY + (g / 4) * (maxY - minY);
    const y = yPos(yVal);
    parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#1e293b" stroke-width="1"/>`);
    parts.push(`<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" fill="#8b9bb0" font-size="11" font-family="monospace" text-anchor="end">${fmtSci(yVal)}</text>`);
  }

  const zeroY = yPos(0);
  if (zeroY >= padT && zeroY <= height - padB) {
    parts.push(`<line x1="${padL}" y1="${zeroY.toFixed(1)}" x2="${width - padR}" y2="${zeroY.toFixed(1)}" stroke="#475569" stroke-dasharray="4 3" stroke-width="1.2"/>`);
  }

  const step = Math.max(1, Math.floor(irf.horizon / 6));
  for (let t = 0; t <= irf.horizon; t += step) {
    const x = xPos(t);
    parts.push(`<text x="${x.toFixed(1)}" y="${height - 10}" fill="#8b9bb0" font-size="11" font-family="monospace" text-anchor="middle">t=${t}</text>`);
  }

  irf.variables.forEach((v, idx) => {
    if (hiddenVars.has(v)) return;
    const color = PALETTE[idx % PALETTE.length];
    const pts = irf.series[v].map((yVal, t) => `${xPos(t).toFixed(2)},${yPos(yVal).toFixed(2)}`).join(" ");
    parts.push(`<polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}" />`);
  });

  irfChart.innerHTML = parts.join("");
}

function syncShockSelect(exogenous, currentShock) {
  const prev = currentShock || shockSelect.value;
  shockSelect.innerHTML = exogenous.map(e =>
    `<option value="${escapeHtml(e)}">${escapeHtml(e)}</option>`
  ).join("");
  if (exogenous.includes(prev)) {
    shockSelect.value = prev;
  }
}

async function runAnalyze() {
  clearError();
  const payload = {
    source: sourceEditor.value,
    shock: shockSelect.value || null,
    horizon: Number(horizonInput.value) || 24,
    shock_size: Number(shockSizeInput.value) || 0.01,
  };
  try {
    const resp = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showError(data.error || "Analysis failed");
      return;
    }
    lastAnalysis = data;
    syncShockSelect(data.model.exogenous, data.irf ? data.irf.shock : null);
    renderMetrics(data);
    renderEquations(data);
    renderIRF(data);
  } catch (err) {
    showError("Request error: " + err.message);
  }
}

async function init() {
  const resp = await fetch("/api/models");
  const data = await resp.json();
  modelsCache = data.models || [];
  modelSelect.innerHTML = modelsCache.map((m, idx) =>
    `<option value="${idx}">${escapeHtml(m.name)}</option>`
  ).join("");

  if (modelsCache.length > 0) {
    sourceEditor.value = modelsCache[0].source;
    await runAnalyze();
  }
}

modelSelect.addEventListener("change", () => {
  const item = modelsCache[Number(modelSelect.value)];
  if (item) {
    hiddenVars.clear();
    shockSelect.innerHTML = "";
    sourceEditor.value = item.source;
    runAnalyze();
  }
});

shockSelect.addEventListener("change", runAnalyze);
analyzeBtn.addEventListener("click", runAnalyze);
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

    def do_POST(self) -> None:
        if self.path not in ("/api/analyze", "/api/incidence", "/api/steady-state"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {self.path}"})
            return

        payload = self._read_json_payload()
        if payload is None:
            return
        source = payload["source"]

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
