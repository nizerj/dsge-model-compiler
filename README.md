# dsge-model-compiler

A Python compiler and diagnostic toolkit for Dynamic Stochastic General Equilibrium (DSGE) models written in a Dynare-style domain-specific language (`.dsge`).

## Overview

Macroeconomic DSGE models specify a nonlinear expectational difference system of the form

```text
E_t [ F(x_{t-1}, x_t, x_{t+1}, e_t; theta) ] = 0
```

where `x_t` is an `n`-dimensional vector of endogenous variables, `e_t` is an `m`-dimensional vector of exogenous innovations, and `theta` is a vector of calibrated structural parameters. `dsge-model-compiler` parses `.dsge` model specifications into typed immutable ASTs, validates declarations and equation counts, checks steady-state residuals and finite-difference Jacobian blocks, and serves a local Chrome preview UI for inspecting equations and baseline impulse-response previews.

## DSL Grammar

A `.dsge` model file consists of top-level declarations, parameter assignments, a `model;` block, and an optional `initval;` block:

```text
model_file   := (decl | param_assign)* model_block initval_block?
decl         := ("var" | "varexo" | "parameters") ident (","? ident)* ";"
param_assign := ident "=" const_expr ";"
model_block  := "model" ";" (expr "=" expr ";")* "end" ";"
initval_block:= "initval" ";" (ident "=" const_expr ";")* "end" ";"

expr         := add_expr
add_expr     := mul_expr (("+" | "-") mul_expr)*
mul_expr     := unary_expr (("*" | "/") unary_expr)*
unary_expr   := ("+" | "-") unary_expr | pow_expr
pow_expr     := primary ("^" unary_expr)?          // right-associative
primary      := NUMBER
              | "(" expr ")"
              | ("exp" | "log" | "sqrt") "(" expr ")"
              | ident ("(" ("+" | "-")? INT ")")?  // lead/lag time shift
```

Line comments start with `//` or `#`. Scientific notation (for example, `1e-5` or `2.5E+3`) is supported for numeric literals.

## Implemented Baseline

The current repository delivers the compiler front-end, numerical diagnostics, sample models, preview server, and unit test suite:

- **Lexer (`src/dsge_compiler/lexer.py`)**: Tokenizes keywords (`var`, `varexo`, `parameters`, `model`, `initval`, `end`), identifiers, integers/floats/scientific notation, operators (`+`, `-`, `*`, `/`, `^`, `=`), delimiters (`(`, `)`, `,`, `;`), and comments (`//`, `#`) with 1-based line and column tracking (`LexerError`).
- **Typed AST & Pretty-Printer (`src/dsge_compiler/ast_nodes.py`)**: Immutable dataclasses (`NumberLit`, `VarRef`, `ParamRef`, `UnaryOp`, `BinaryOp`, `CallExpr`, `Equation`, `ModelSpec`) and canonical formatting helpers (`format_expr`, `format_equation`, `format_model`).
- **Recursive-Descent Parser (`src/dsge_compiler/parser.py`)**: `parse_model(source: str) -> ModelSpec` enforcing operator precedence, right-associative exponentiation, built-in function arity, variable time shifts (`x(+1)`, `x(-1)`, `x(0)`), duplicate declaration checks, undeclared symbol checks, and equation-to-endogenous-variable count matching (`ParseError`).
- **Numerical Evaluator & Jacobian Checker (`src/dsge_compiler/evaluator.py`)**:
  - `eval_expr` and `evaluate_residuals` for steady-state and dynamic residual evaluation (`lhs - rhs`).
  - `solve_steady_state` damped Newton-Raphson solver, `finite_diff_jacobian` central finite-difference blocks `(A, B, C, D)` / `(J_lag, J_curr, J_lead, J_exo)`, and `blanchard_kahn_check` generalized-eigenvalue stability diagnostics.
  - `check_steady_state` summarizing residual norms, per-equation residuals, and Jacobian ranks.
  - `apply_param_overrides` for live parameter sensitivity re-solving without mutating the DSL source.
  - `preview_irf` / `generate_ar1_irf` generating a baseline diagnostic impact/AR(1) preview from contemporaneous and lag Jacobians (explicitly labeled as a pre-QZ/Klein baseline preview), plus `format_irf_csv` and `format_irf_json` serializers.
- **Local Chrome Preview UI (`src/dsge_compiler/server.py`)**: Self-contained `http.server` app (`GET /`, `GET /api/models`, `POST /api/models`, `POST /api/analyze`, `POST /api/incidence`, `POST /api/steady-state`, `POST /api/irf/export`) rendering an interactive DSL editor, model library dropdown with validated "Save As" persistence, live parameter sliders (pick up to 4 parameters with automatic steady-state re-solve and IRF redraw), JSON/CSV IRF export, AST equation table, steady-state & Blanchard-Kahn diagnostics, lead/lag incidence graph, and SVG IRF preview plots with zero external network or CDN dependencies.
- **Reference Models (`models/`)**:
  - `models/rbc.dsge`: Classic 8-equation Real Business Cycle model with exact analytical steady-state values (`< 1e-10` residual).
  - `models/nk3.dsge`: Classic 3-equation New Keynesian model with dynamic IS, NKPC, Taylor rule, and AR(1) demand, cost-push, and monetary policy shocks around an exact zero-inflation steady state (`< 1e-10` residual).
  - `models/open_economy_nk.dsge`: Small Open Economy New Keynesian (SOE-NK) model with domestic/CPI inflation, terms of trade, real exchange rate, CPI-targeting Taylor rule, and foreign/monetary/domestic shocks (`< 1e-10` residual, BK determinate).
  - `models/fiscal_rbc.dsge`: Nonlinear Real Business Cycle model with AR(1) government spending and distortionary labor income taxation (`< 1e-10` residual, BK determinate).
- **Test Suite (`tests/`)**: Pytest-compatible coverage for lexing, parsing, AST evaluation, analytical Jacobian accuracy, Newton steady-state convergence across all 4 models, Blanchard-Kahn diagnostics, IRF CSV/JSON export shapes, parameter overrides, and live HTTP server endpoints (including invalid-DSL rejection on `POST /api/models`).

## Running Tests and the Preview Server

Run the test suite from the repository root:

```bash
pytest -v
```

Launch the local HTTP/Chrome preview server (binds to `127.0.0.1:8081` by default):

```bash
PYTHONPATH=src python3 -m dsge_compiler.server
```

Useful CLI flags:

```bash
PYTHONPATH=src python3 -m dsge_compiler.server --host 127.0.0.1 --port 8081 --no-browser
```
