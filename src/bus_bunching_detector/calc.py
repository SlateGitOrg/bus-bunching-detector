"""A mini evaluator for the subset of Tableau calculation syntax the workbook uses.

Supported: ``[Field]`` references, numbers, ``SUM(...)``, ``+ - * /``, parentheses, comparisons
(``= == <> != < <= > >=``) and ``IF ... THEN ... [ELSE ...] END``. A zero denominator or a
missing branch gives ``None`` (a Tableau null), which propagates through arithmetic.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

Node = tuple[Any, ...]

_TOKEN = re.compile(
    r"\s*(?:(?P<num>\d+\.?\d*(?:[eE][+-]?\d+)?)"
    r"|\[(?P<field>[^\]]+)\]"
    r"|(?P<word>[A-Za-z_]+)"
    r"|(?P<op><>|<=|>=|!=|==|[-+*/()<>=]))"
)
_COMPARE = {"=", "==", "<>", "!=", "<", "<=", ">", ">="}
_KEYWORDS = {"IF", "THEN", "ELSE", "END", "SUM"}


class CalcError(ValueError):
    """The formula is outside the supported subset or malformed."""


def tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise CalcError(f"unexpected character {text[pos:].strip()[:1]!r} in {text!r}")
        pos = m.end()
        if m.group("num") is not None:
            tokens.append(("num", m.group("num")))
        elif m.group("field") is not None:
            tokens.append(("field", m.group("field")))
        elif m.group("word") is not None:
            word = m.group("word").upper()
            if word not in _KEYWORDS:
                raise CalcError(f"unsupported function or keyword {m.group('word')!r}")
            tokens.append(("kw", word))
        else:
            tokens.append(("op", m.group("op")))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise CalcError("unexpected end of formula")
        self.pos += 1
        return tok

    def expect(self, kind: str, value: str) -> None:
        tok = self.take()
        if tok != (kind, value):
            raise CalcError(f"expected {value!r}, found {tok[1]!r}")

    def parse(self) -> Node:
        node = self.comparison()
        if self.peek() is not None:
            raise CalcError(f"unexpected {self.peek()[1]!r} after the expression")  # type: ignore[index]
        return node

    def comparison(self) -> Node:
        left = self.additive()
        tok = self.peek()
        if tok and tok[0] == "op" and tok[1] in _COMPARE:
            self.take()
            return ("cmp", tok[1], left, self.additive())
        return left

    def additive(self) -> Node:
        node = self.term()
        while (tok := self.peek()) and tok[0] == "op" and tok[1] in "+-":
            self.take()
            node = ("bin", tok[1], node, self.term())
        return node

    def term(self) -> Node:
        node = self.unary()
        while (tok := self.peek()) and tok[0] == "op" and tok[1] in "*/":
            self.take()
            node = ("bin", tok[1], node, self.unary())
        return node

    def unary(self) -> Node:
        tok = self.peek()
        if tok == ("op", "-"):
            self.take()
            return ("neg", self.unary())
        return self.primary()

    def primary(self) -> Node:
        kind, value = self.take()
        if kind == "num":
            return ("num", float(value))
        if kind == "field":
            return ("field", value)
        if (kind, value) == ("op", "("):
            node = self.comparison()
            self.expect("op", ")")
            return node
        if (kind, value) == ("kw", "SUM"):
            self.expect("op", "(")
            node = self.additive()
            self.expect("op", ")")
            return ("sum", node)
        if (kind, value) == ("kw", "IF"):
            cond = self.comparison()
            self.expect("kw", "THEN")
            then = self.comparison()
            other: Node | None = None
            if self.peek() == ("kw", "ELSE"):
                self.take()
                other = self.comparison()
            self.expect("kw", "END")
            return ("if", cond, then, other)
        raise CalcError(f"unexpected {value!r}")


def parse(formula: str) -> Node:
    return _Parser(tokenize(formula)).parse()


def field_refs(node: Node) -> set[str]:
    """Names of every ``[Field]`` the formula mentions."""
    if node[0] == "field":
        return {node[1]}
    found: set[str] = set()
    for child in node[1:]:
        if isinstance(child, tuple):
            found |= field_refs(child)
    return found


def _apply(op: str, a: Any, b: Any) -> Any:
    if a is None or b is None:
        return None
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if isinstance(b, np.ndarray):
            raise CalcError("division of row values inside SUM is not supported")
        return None if b == 0 else a / b
    return {
        "=": a == b,
        "==": a == b,
        "<>": a != b,
        "!=": a != b,
        "<": a < b,
        "<=": a <= b,
        ">": a > b,
        ">=": a >= b,
    }[op]


def evaluate(
    node: Node,
    columns: Mapping[str, np.ndarray],
    calc_lookup: Callable[[str], Node | None] = lambda name: None,
    _row: bool = False,
) -> Any:
    """Evaluate in aggregate context. ``columns`` maps column names to the group's row values."""
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "field":
        name = node[1]
        if name in columns:
            if not _row:
                raise CalcError(f"[{name}] is used outside an aggregate")
            return np.asarray(columns[name], dtype=float)
        target = calc_lookup(name)
        if target is None:
            raise CalcError(f"[{name}] is neither a column nor a calculation")
        return evaluate(target, columns, calc_lookup, _row)
    if kind == "neg":
        v = evaluate(node[1], columns, calc_lookup, _row)
        return None if v is None else -v
    if kind == "sum":
        return float(np.sum(evaluate(node[1], columns, calc_lookup, True)))
    if kind == "bin":
        return _apply(
            node[1],
            evaluate(node[2], columns, calc_lookup, _row),
            evaluate(node[3], columns, calc_lookup, _row),
        )
    if kind == "cmp":
        return _apply(
            node[1],
            evaluate(node[2], columns, calc_lookup, _row),
            evaluate(node[3], columns, calc_lookup, _row),
        )
    if kind == "if":
        cond = evaluate(node[1], columns, calc_lookup, _row)
        if cond is None:
            return None
        if cond:
            return evaluate(node[2], columns, calc_lookup, _row)
        return None if node[3] is None else evaluate(node[3], columns, calc_lookup, _row)
    raise CalcError(f"unknown node {kind}")
