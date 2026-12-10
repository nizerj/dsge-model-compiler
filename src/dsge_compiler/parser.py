"""Recursive-descent parser for the Dynare-style DSGE model DSL."""

from __future__ import annotations

import math
from typing import Callable

from .ast_nodes import (
    BinaryOp,
    CallExpr,
    Equation,
    Expr,
    ModelSpec,
    NumberLit,
    ParamRef,
    UnaryOp,
    VarRef,
)
from .lexer import Token, TokenKind, tokenize

BUILTIN_FUNCTIONS: dict[str, int] = {
    "exp": 1,
    "log": 1,
    "sqrt": 1,
    "pow": 2,
}

_CONST_FUNCS: dict[str, Callable[[float], float]] = {
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
}


class ParseError(Exception):
    """Raised when the parser detects invalid grammar or semantic declarations."""

    def __init__(self, message: str, line: int, column: int) -> None:
        self.message = message
        self.line = line
        self.column = column
        super().__init__(f"Line {line}, column {column}: {message}")


def _eval_constant_expr(
    node: Expr,
    param_values: dict[str, float],
    line: int,
    column: int,
) -> float:
    """Evaluate a parameter or initval RHS expression at parse time."""
    if isinstance(node, NumberLit):
        return node.value
    if isinstance(node, ParamRef):
        if node.name not in param_values:
            raise ParseError(
                f"Parameter '{node.name}' referenced before assignment",
                line,
                column,
            )
        return param_values[node.name]
    if isinstance(node, VarRef):
        raise ParseError(
            f"Variable '{node.name}' cannot appear in a constant assignment",
            line,
            column,
        )
    if isinstance(node, UnaryOp):
        val = _eval_constant_expr(node.operand, param_values, line, column)
        return val if node.op == "+" else -val
    if isinstance(node, BinaryOp):
        left = _eval_constant_expr(node.left, param_values, line, column)
        right = _eval_constant_expr(node.right, param_values, line, column)
        if node.op == "+":
            return left + right
        if node.op == "-":
            return left - right
        if node.op == "*":
            return left * right
        if node.op == "/":
            if right == 0.0:
                raise ParseError("Division by zero in constant expression", line, column)
            return left / right
        if node.op == "^":
            try:
                return float(left**right)
            except (OverflowError, ValueError, ZeroDivisionError) as exc:
                raise ParseError(f"Invalid power operation: {exc}", line, column) from exc
    if isinstance(node, CallExpr):
        args = [
            _eval_constant_expr(arg, param_values, line, column)
            for arg in node.args
        ]
        if node.func == "pow":
            base, exponent = args
            if base == 0.0 and exponent < 0.0:
                raise ParseError("Zero raised to a negative power in pow()", line, column)
            if base < 0.0 and not float(exponent).is_integer():
                raise ParseError(
                    f"Negative base ({base}) raised to non-integer exponent ({exponent}) in pow()",
                    line,
                    column,
                )
            try:
                return float(base**exponent)
            except (OverflowError, ValueError, ZeroDivisionError) as exc:
                raise ParseError(f"Domain error in pow(): {exc}", line, column) from exc
        fn = _CONST_FUNCS[node.func]
        try:
            return float(fn(args[0]))
        except (OverflowError, ValueError) as exc:
            raise ParseError(
                f"Domain error in {node.func}(): {exc}",
                line,
                column,
            ) from exc
    raise ParseError(f"Unsupported expression node {type(node).__name__}", line, column)


class _Parser:
    """Stateful recursive-descent parser over a DSGE token stream."""

    def __init__(self, tokens: list[Token], source: str) -> None:
        self._tokens = tokens
        self._source = source
        self._pos = 0

        self._endogenous: list[str] = []
        self._exogenous: list[str] = []
        self._parameters: list[str] = []
        self._endogenous_set: set[str] = set()
        self._exogenous_set: set[str] = set()
        self._parameter_set: set[str] = set()

        self._param_values: dict[str, float] = {}
        self._equations: list[Equation] = []
        self._initval: dict[str, float] = {}
        self._saw_model = False
        self._saw_initval = False

    def _current(self) -> Token:
        return self._tokens[self._pos]

    def _peek(self, offset: int = 1) -> Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if self._pos < len(self._tokens) - 1:
            self._pos += 1
        return tok

    def _expect(self, kind: TokenKind, message: str | None = None) -> Token:
        tok = self._current()
        if tok.kind != kind:
            detail = message or f"Expected {kind.name}, got '{tok.value or tok.kind.name}'"
            raise ParseError(detail, tok.line, tok.column)
        return self._advance()

    def _expect_keyword(self, kw: str) -> Token:
        tok = self._current()
        if tok.kind != TokenKind.KEYWORD or tok.value != kw:
            raise ParseError(
                f"Expected keyword '{kw}', got '{tok.value or tok.kind.name}'",
                tok.line,
                tok.column,
            )
        return self._advance()

    def _all_declared(self) -> set[str]:
        return self._endogenous_set | self._exogenous_set | self._parameter_set

    def _register_symbol(self, tok: Token, target_list: list[str], target_set: set[str], category: str) -> None:
        name = tok.value
        if name in BUILTIN_FUNCTIONS:
            raise ParseError(
                f"Identifier '{name}' conflicts with built-in function",
                tok.line,
                tok.column,
            )
        if name in target_set or name in self._all_declared():
            raise ParseError(
                f"Duplicate declaration of {category} '{name}'",
                tok.line,
                tok.column,
            )
        target_list.append(name)
        target_set.add(name)

    def _parse_declaration_list(self, target_list: list[str], target_set: set[str], category: str) -> None:
        self._advance()  # consume var / varexo / parameters keyword
        count = 0
        while self._current().kind != TokenKind.SEMI:
            tok = self._current()
            if tok.kind == TokenKind.EOF:
                raise ParseError(
                    f"Unterminated '{category}' declaration; expected ';'",
                    tok.line,
                    tok.column,
                )
            if tok.kind == TokenKind.IDENT:
                self._register_symbol(self._advance(), target_list, target_set, category)
                count += 1
                if self._current().kind == TokenKind.COMMA:
                    self._advance()
                continue
            raise ParseError(
                f"Expected identifier in '{category}' declaration, got '{tok.value}'",
                tok.line,
                tok.column,
            )
        if count == 0:
            tok = self._current()
            raise ParseError(
                f"Empty '{category}' declaration list",
                tok.line,
                tok.column,
            )
        self._expect(TokenKind.SEMI)

    def _parse_param_assignment(self) -> None:
        name_tok = self._expect(TokenKind.IDENT)
        if name_tok.value not in self._parameter_set:
            if name_tok.value in self._endogenous_set or name_tok.value in self._exogenous_set:
                raise ParseError(
                    f"Cannot assign parameter value to variable '{name_tok.value}' outside initval",
                    name_tok.line,
                    name_tok.column,
                )
            raise ParseError(
                f"Undeclared parameter '{name_tok.value}'",
                name_tok.line,
                name_tok.column,
            )
        self._expect(TokenKind.EQ, f"Expected '=' after parameter '{name_tok.value}'")
        expr_tok = self._current()
        expr = self._parse_expr(allow_vars=False)
        self._expect(TokenKind.SEMI, "Expected ';' after parameter assignment")
        val = _eval_constant_expr(expr, self._param_values, expr_tok.line, expr_tok.column)
        self._param_values[name_tok.value] = val

    def _parse_model_block(self) -> None:
        kw_tok = self._expect_keyword("model")
        if self._saw_model:
            raise ParseError("Duplicate 'model' block", kw_tok.line, kw_tok.column)
        self._saw_model = True
        self._expect(TokenKind.SEMI, "Expected ';' after 'model'")

        while not (self._current().kind == TokenKind.KEYWORD and self._current().value == "end"):
            tok = self._current()
            if tok.kind == TokenKind.EOF:
                raise ParseError("Unterminated 'model' block; expected 'end;'", tok.line, tok.column)

            start_offset = tok.offset
            lhs = self._parse_expr(allow_vars=True)
            self._expect(TokenKind.EQ, "Expected '=' in model equation")
            rhs = self._parse_expr(allow_vars=True)
            semi_tok = self._expect(TokenKind.SEMI, "Expected ';' at end of model equation")
            raw_text = self._source[start_offset:semi_tok.offset].strip()
            self._equations.append(Equation(lhs=lhs, rhs=rhs, raw_text=raw_text))

        self._expect_keyword("end")
        self._expect(TokenKind.SEMI, "Expected ';' after 'end'")

    def _parse_initval_block(self) -> None:
        kw_tok = self._expect_keyword("initval")
        if self._saw_initval:
            raise ParseError("Duplicate 'initval' block", kw_tok.line, kw_tok.column)
        self._saw_initval = True
        self._expect(TokenKind.SEMI, "Expected ';' after 'initval'")

        while not (self._current().kind == TokenKind.KEYWORD and self._current().value == "end"):
            tok = self._current()
            if tok.kind == TokenKind.EOF:
                raise ParseError("Unterminated 'initval' block; expected 'end;'", tok.line, tok.column)

            var_tok = self._expect(TokenKind.IDENT, "Expected endogenous variable name in 'initval'")
            if var_tok.value not in self._endogenous_set:
                raise ParseError(
                    f"Undeclared or non-endogenous symbol '{var_tok.value}' in 'initval'",
                    var_tok.line,
                    var_tok.column,
                )
            self._expect(TokenKind.EQ, f"Expected '=' after '{var_tok.value}' in 'initval'")
            expr_tok = self._current()
            expr = self._parse_expr(allow_vars=False)
            self._expect(TokenKind.SEMI, "Expected ';' after 'initval' assignment")
            val = _eval_constant_expr(expr, self._param_values, expr_tok.line, expr_tok.column)
            self._initval[var_tok.value] = val

        self._expect_keyword("end")
        self._expect(TokenKind.SEMI, "Expected ';' after 'end'")

    def _parse_expr(self, *, allow_vars: bool) -> Expr:
        return self._parse_additive(allow_vars=allow_vars)

    def _parse_additive(self, *, allow_vars: bool) -> Expr:
        node = self._parse_multiplicative(allow_vars=allow_vars)
        while self._current().kind in (TokenKind.PLUS, TokenKind.MINUS):
            op_tok = self._advance()
            right = self._parse_multiplicative(allow_vars=allow_vars)
            op = "+" if op_tok.kind == TokenKind.PLUS else "-"
            node = BinaryOp(op=op, left=node, right=right)
        return node

    def _parse_multiplicative(self, *, allow_vars: bool) -> Expr:
        node = self._parse_unary(allow_vars=allow_vars)
        while self._current().kind in (TokenKind.STAR, TokenKind.SLASH):
            op_tok = self._advance()
            right = self._parse_unary(allow_vars=allow_vars)
            op = "*" if op_tok.kind == TokenKind.STAR else "/"
            node = BinaryOp(op=op, left=node, right=right)
        return node

    def _parse_unary(self, *, allow_vars: bool) -> Expr:
        tok = self._current()
        if tok.kind in (TokenKind.PLUS, TokenKind.MINUS):
            self._advance()
            operand = self._parse_unary(allow_vars=allow_vars)
            op = "+" if tok.kind == TokenKind.PLUS else "-"
            return UnaryOp(op=op, operand=operand)
        return self._parse_power(allow_vars=allow_vars)

    def _parse_power(self, *, allow_vars: bool) -> Expr:
        base = self._parse_primary(allow_vars=allow_vars)
        if self._current().kind == TokenKind.CARET:
            self._advance()
            exponent = self._parse_unary(allow_vars=allow_vars)
            return BinaryOp(op="^", left=base, right=exponent)
        return base

    def _parse_lead_lag(self) -> int:
        self._expect(TokenKind.LPAREN)
        sign = 1
        tok = self._current()
        if tok.kind == TokenKind.PLUS:
            self._advance()
        elif tok.kind == TokenKind.MINUS:
            sign = -1
            self._advance()

        num_tok = self._expect(TokenKind.NUMBER, "Expected integer lead/lag offset")
        if any(ch in num_tok.value for ch in (".", "e", "E")):
            raise ParseError(
                f"Lead/lag index must be an integer, got '{num_tok.value}'",
                num_tok.line,
                num_tok.column,
            )
        offset = sign * int(num_tok.value)
        self._expect(TokenKind.RPAREN, "Expected ')' after lead/lag offset")
        return offset

    def _parse_primary(self, *, allow_vars: bool) -> Expr:
        tok = self._current()

        if tok.kind == TokenKind.NUMBER:
            self._advance()
            return NumberLit(float(tok.value))

        if tok.kind == TokenKind.LPAREN:
            self._advance()
            expr = self._parse_expr(allow_vars=allow_vars)
            self._expect(TokenKind.RPAREN, "Expected closing ')'")
            return expr

        if tok.kind == TokenKind.IDENT:
            self._advance()
            name = tok.value

            if self._current().kind == TokenKind.LPAREN:
                if name in BUILTIN_FUNCTIONS:
                    self._advance()  # '('
                    args: list[Expr] = []
                    if self._current().kind != TokenKind.RPAREN:
                        args.append(self._parse_expr(allow_vars=allow_vars))
                        while self._current().kind == TokenKind.COMMA:
                            self._advance()
                            args.append(self._parse_expr(allow_vars=allow_vars))
                    self._expect(TokenKind.RPAREN, f"Expected ')' after arguments to '{name}'")
                    expected_arity = BUILTIN_FUNCTIONS[name]
                    if len(args) != expected_arity:
                        raise ParseError(
                            f"Function '{name}' expects {expected_arity} argument(s), got {len(args)}",
                            tok.line,
                            tok.column,
                        )
                    return CallExpr(func=name, args=tuple(args))

                if name in self._endogenous_set:
                    if not allow_vars:
                        raise ParseError(
                            f"Variable '{name}' cannot appear in a constant expression",
                            tok.line,
                            tok.column,
                        )
                    offset = self._parse_lead_lag()
                    return VarRef(name=name, lead_lag=offset)

                if name in self._exogenous_set:
                    if not allow_vars:
                        raise ParseError(
                            f"Exogenous variable '{name}' cannot appear in a constant expression",
                            tok.line,
                            tok.column,
                        )
                    offset = self._parse_lead_lag()
                    if offset != 0:
                        raise ParseError(
                            f"Exogenous variable '{name}' cannot have non-zero lead/lag ({offset})",
                            tok.line,
                            tok.column,
                        )
                    return VarRef(name=name, lead_lag=0)

                if name in self._parameter_set:
                    raise ParseError(
                        f"Parameter '{name}' cannot have a time index or function arguments",
                        tok.line,
                        tok.column,
                    )

                raise ParseError(
                    f"Undeclared symbol or unknown function '{name}'",
                    tok.line,
                    tok.column,
                )

            if name in self._endogenous_set or name in self._exogenous_set:
                if not allow_vars:
                    raise ParseError(
                        f"Variable '{name}' cannot appear in a constant expression",
                        tok.line,
                        tok.column,
                    )
                return VarRef(name=name, lead_lag=0)

            if name in self._parameter_set:
                return ParamRef(name=name)

            raise ParseError(f"Undeclared symbol '{name}'", tok.line, tok.column)

        raise ParseError(
            f"Unexpected token '{tok.value or tok.kind.name}' in expression",
            tok.line,
            tok.column,
        )

    def parse(self) -> ModelSpec:
        while self._current().kind != TokenKind.EOF:
            tok = self._current()
            if tok.kind == TokenKind.KEYWORD:
                if tok.value == "var":
                    self._parse_declaration_list(
                        self._endogenous, self._endogenous_set, "endogenous variable"
                    )
                elif tok.value == "varexo":
                    self._parse_declaration_list(
                        self._exogenous, self._exogenous_set, "exogenous variable"
                    )
                elif tok.value == "parameters":
                    self._parse_declaration_list(
                        self._parameters, self._parameter_set, "parameter"
                    )
                elif tok.value == "model":
                    self._parse_model_block()
                elif tok.value == "initval":
                    self._parse_initval_block()
                else:
                    raise ParseError(
                        f"Unexpected keyword '{tok.value}' at top level",
                        tok.line,
                        tok.column,
                    )
            elif tok.kind == TokenKind.IDENT:
                self._parse_param_assignment()
            else:
                raise ParseError(
                    f"Unexpected token '{tok.value or tok.kind.name}' at top level",
                    tok.line,
                    tok.column,
                )

        if not self._saw_model:
            eof_tok = self._current()
            raise ParseError("Missing 'model; ... end;' block", eof_tok.line, eof_tok.column)

        if len(self._equations) != len(self._endogenous):
            eof_tok = self._current()
            raise ParseError(
                f"Equation count mismatch: declared {len(self._endogenous)} endogenous "
                f"variable(s) but parsed {len(self._equations)} equation(s)",
                eof_tok.line,
                eof_tok.column,
            )

        complete_initval = {v: self._initval.get(v, 0.0) for v in self._endogenous}

        return ModelSpec(
            endogenous=tuple(self._endogenous),
            exogenous=tuple(self._exogenous),
            parameters=tuple(self._parameters),
            param_values=dict(self._param_values),
            equations=tuple(self._equations),
            initval=complete_initval,
        )


def parse_model(source: str) -> ModelSpec:
    """Lex, parse, and validate a DSGE DSL model string into a ModelSpec."""
    tokens = tokenize(source)
    parser = _Parser(tokens, source)
    return parser.parse()
