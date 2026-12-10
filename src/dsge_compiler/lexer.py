"""Lexical analyzer for the Dynare-style DSGE model DSL."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class TokenKind(Enum):
    """Token types produced by the DSGE lexer."""

    KEYWORD = auto()
    IDENT = auto()
    NUMBER = auto()
    PLUS = auto()
    MINUS = auto()
    STAR = auto()
    SLASH = auto()
    CARET = auto()
    EQ = auto()
    LPAREN = auto()
    RPAREN = auto()
    COMMA = auto()
    SEMI = auto()
    EOF = auto()


KEYWORDS: frozenset[str] = frozenset(
    {"var", "varexo", "parameters", "model", "initval", "end"}
)

BUILTIN_FUNCTIONS: frozenset[str] = frozenset({"exp", "log", "sqrt", "pow"})

_SINGLE_CHAR_TOKENS: dict[str, TokenKind] = {
    "+": TokenKind.PLUS,
    "-": TokenKind.MINUS,
    "*": TokenKind.STAR,
    "/": TokenKind.SLASH,
    "^": TokenKind.CARET,
    "=": TokenKind.EQ,
    "(": TokenKind.LPAREN,
    ")": TokenKind.RPAREN,
    ",": TokenKind.COMMA,
    ";": TokenKind.SEMI,
}


class LexerError(Exception):
    """Raised when the lexer encounters invalid syntax or an unexpected character."""

    def __init__(self, message: str, line: int, column: int) -> None:
        self.message = message
        self.line = line
        self.column = column
        super().__init__(f"Line {line}, column {column}: {message}")


@dataclass(frozen=True)
class Token:
    """Immutable lexical token with 1-based source coordinates."""

    kind: TokenKind
    value: str
    line: int
    column: int
    offset: int = 0
    end_offset: int = 0


def tokenize(source: str) -> list[Token]:
    """Convert DSGE DSL source text into a list of tokens ending with EOF."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = source[i]

        if ch in (" ", "\t", "\r"):
            i += 1
            col += 1
            continue

        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        if ch == "#" or (ch == "/" and i + 1 < n and source[i + 1] == "/"):
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        if ch.isdigit() or (ch == "." and i + 1 < n and source[i + 1].isdigit()):
            start_i = i
            start_col = col
            has_dot = False

            while i < n and source[i].isdigit():
                i += 1
                col += 1

            if i < n and source[i] == ".":
                has_dot = True
                i += 1
                col += 1
                while i < n and source[i].isdigit():
                    i += 1
                    col += 1

            if i < n and source[i] in ("e", "E"):
                exp_col = col
                i += 1
                col += 1
                if i < n and source[i] in ("+", "-"):
                    i += 1
                    col += 1
                if i >= n or not source[i].isdigit():
                    raise LexerError(
                        "Malformed scientific notation exponent",
                        line,
                        exp_col,
                    )
                while i < n and source[i].isdigit():
                    i += 1
                    col += 1

            if i < n and (source[i].isalpha() or source[i] == "_" or (source[i] == "." and not has_dot)):
                raise LexerError(
                    f"Invalid numeric literal character '{source[i]}'",
                    line,
                    col,
                )

            tokens.append(
                Token(
                    kind=TokenKind.NUMBER,
                    value=source[start_i:i],
                    line=line,
                    column=start_col,
                    offset=start_i,
                    end_offset=i,
                )
            )
            continue

        if ch.isalpha() or ch == "_":
            start_i = i
            start_col = col
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
                col += 1
            lexeme = source[start_i:i]
            kind = TokenKind.KEYWORD if lexeme in KEYWORDS else TokenKind.IDENT
            tokens.append(
                Token(
                    kind=kind,
                    value=lexeme,
                    line=line,
                    column=start_col,
                    offset=start_i,
                    end_offset=i,
                )
            )
            continue

        single_kind = _SINGLE_CHAR_TOKENS.get(ch)
        if single_kind is not None:
            tokens.append(
                Token(
                    kind=single_kind,
                    value=ch,
                    line=line,
                    column=col,
                    offset=i,
                    end_offset=i + 1,
                )
            )
            i += 1
            col += 1
            continue

        raise LexerError(f"Unexpected character '{ch}'", line, col)

    tokens.append(
        Token(
            kind=TokenKind.EOF,
            value="",
            line=line,
            column=col,
            offset=n,
            end_offset=n,
        )
    )
    return tokens
