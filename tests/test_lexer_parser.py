"""Unit tests for DSGE DSL lexer, AST formatting, and recursive-descent parser."""

from __future__ import annotations

import pytest

from dsge_compiler.ast_nodes import (
    BinaryOp,
    CallExpr,
    NumberLit,
    ParamRef,
    UnaryOp,
    VarRef,
    format_expr,
    format_model,
)
from dsge_compiler.evaluator import eval_expr
from dsge_compiler.lexer import LexerError, TokenKind, tokenize
from dsge_compiler.parser import ParseError, parse_model


def test_tokenize_keywords_scientific_notation_and_comments() -> None:
    src = """
    // leading comment
    var y c; # inline hash comment
    parameters beta alpha;
    beta = 1e-2;
    alpha = 2.5E+1;
    // trailing comment
    """
    tokens = tokenize(src)
    kinds_vals = [(t.kind, t.value) for t in tokens if t.kind != TokenKind.EOF]
    assert (TokenKind.KEYWORD, "var") in kinds_vals
    assert (TokenKind.IDENT, "y") in kinds_vals
    assert (TokenKind.KEYWORD, "parameters") in kinds_vals
    assert (TokenKind.NUMBER, "1e-2") in kinds_vals
    assert (TokenKind.NUMBER, "2.5E+1") in kinds_vals


def test_lexer_error_reports_line_and_column() -> None:
    src = "var x;\nx = 1.0 @ 2.0;"
    with pytest.raises(LexerError) as exc_info:
        tokenize(src)
    assert exc_info.value.line == 2
    assert exc_info.value.column == 9


def test_lexer_malformed_scientific_notation() -> None:
    with pytest.raises(LexerError) as exc_info:
        tokenize("alpha = 1.5e+;")
    assert exc_info.value.line == 1


def test_operator_precedence_and_right_associative_power() -> None:
    src = """
    var x;
    parameters a b c;
    a = 2;
    b = 3;
    c = 2;
    model;
        x = a + b * c ^ 2 ^ 1;
    end;
    """
    spec = parse_model(src)
    rhs = spec.equations[0].rhs
    # Expected: a + (b * (c ^ (2 ^ 1)))
    assert isinstance(rhs, BinaryOp) and rhs.op == "+"
    assert rhs.left == ParamRef("a")
    assert isinstance(rhs.right, BinaryOp) and rhs.right.op == "*"
    pow_outer = rhs.right.right
    assert isinstance(pow_outer, BinaryOp) and pow_outer.op == "^"
    assert pow_outer.left == ParamRef("c")
    assert isinstance(pow_outer.right, BinaryOp) and pow_outer.right.op == "^"

    # Right-associative check: 2^3^2 == 2^(3^2) == 512, not (2^3)^2 == 64
    src_pow = """
    var x;
    model;
        x = 2^3^2;
    end;
    """
    spec_pow = parse_model(src_pow)
    assert eval_expr(spec_pow.equations[0].rhs, {}) == 512.0


def test_unary_minus_and_power_precedence() -> None:
    src = """
    var x y;
    model;
        x = -2^2;
        y = (-2)^2;
    end;
    """
    spec = parse_model(src)
    eq1_rhs = spec.equations[0].rhs
    eq2_rhs = spec.equations[1].rhs
    assert isinstance(eq1_rhs, UnaryOp) and eq1_rhs.op == "-"
    assert eval_expr(eq1_rhs, {}) == -4.0
    assert eval_expr(eq2_rhs, {}) == 4.0


def test_lead_lag_and_builtin_functions() -> None:
    src = """
    var x k;
    varexo e;
    parameters rho;
    rho = 0.9;
    model;
        x = exp(log(k(-1)) + sqrt(4.0)) + x(0);
        k = rho * k(+1) + e;
    end;
    """
    spec = parse_model(src)
    assert len(spec.equations) == 2
    eq0_rhs = spec.equations[0].rhs
    assert isinstance(eq0_rhs, BinaryOp)
    assert isinstance(eq0_rhs.left, CallExpr) and eq0_rhs.left.func == "exp"
    assert eq0_rhs.right == VarRef("x", 0)
    eq1_rhs = spec.equations[1].rhs
    assert isinstance(eq1_rhs, BinaryOp)
    assert isinstance(eq1_rhs.left, BinaryOp)
    assert eq1_rhs.left.right == VarRef("k", 1)


def test_undeclared_symbol_raises_parse_error_with_location() -> None:
    src = """
    var x;
    model;
        x = y + 1;
    end;
    """
    with pytest.raises(ParseError) as exc_info:
        parse_model(src)
    assert exc_info.value.line == 4
    assert exc_info.value.column == 13
    assert "y" in str(exc_info.value)


def test_duplicate_declaration_raises_parse_error() -> None:
    src = """
    var x y;
    varexo y;
    model;
        x = 0;
        y = 0;
    end;
    """
    with pytest.raises(ParseError) as exc_info:
        parse_model(src)
    assert "Duplicate" in str(exc_info.value)


def test_equation_count_mismatch_raises_parse_error() -> None:
    src = """
    var x y;
    model;
        x = y;
    end;
    """
    with pytest.raises(ParseError) as exc_info:
        parse_model(src)
    assert "mismatch" in str(exc_info.value).lower()
    assert exc_info.value.line >= 1


def test_ast_pretty_print_round_trip() -> None:
    src = """
    var x y;
    varexo e;
    parameters alpha;
    alpha = 0.5;
    model;
        x = (x(-1) + y(+1)) * alpha;
        y = exp(alpha * x) + e;
    end;
    initval;
        x = 0.0;
        y = 1.0;
    end;
    """
    spec = parse_model(src)
    formatted = format_model(spec)
    reparsed = parse_model(formatted)
    assert reparsed.endogenous == spec.endogenous
    assert reparsed.exogenous == spec.exogenous
    assert reparsed.param_values == spec.param_values
    assert [format_expr(eq.rhs) for eq in reparsed.equations] == [
        format_expr(eq.rhs) for eq in spec.equations
    ]
