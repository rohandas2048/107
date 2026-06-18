"""AST-based expression verifier that checks a user-submited expression.
Arithmetic uses :class:`fractions.Fraction` so division is exact.
"""

from __future__ import annotations
import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

__all__ = ["VerifyResult", "verify"]

#Allowed operations
_ALLOWED_BINOPS: dict[type[ast.operator], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
}

#AST nodes can appear throughout 
_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Expression,
    ast.BinOp,
    ast.Constant,
    ast.Load,
    *_ALLOWED_BINOPS.keys(),
)

@dataclass(frozen=True)
class VerifyResult:
    """Whether a submitted expression is valid. 

    Attributes:
        valid: if the expression is legal, uses the correct numbers, and has the correct value.
        value: the evaluated expression, or ``None`` if it could not be
            evaluated.
        error: why the expression is unreadable, or ``None`` if
            valid.
    """

    valid: bool
    value: Fraction | None = None
    error: str | None = None

def _is_int_constant(node: ast.AST) -> bool:
    """Returns True if ``node`` is an integer ``Constant`` (and not a ``bool``)."""
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
    )


def _collect_and_validate(node: ast.AST, leaves: list[int]) -> str | None:
    """Parses the tree, validates node types and returns error if any is found."""
    if not isinstance(node, _ALLOWED_NODES):
        return f"disallowed syntax: {type(node).__name__}"

    if isinstance(node, ast.Constant):
        if not _is_int_constant(node):
            return f"only integer literals are allowed, got {node.value!r}"
        leaves.append(node.value)
        return None

    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ALLOWED_BINOPS:
            return f"disallowed operator: {type(node.op).__name__}"
        left_err = _collect_and_validate(node.left, leaves)
        if left_err is not None:
            return left_err
        return _collect_and_validate(node.right, leaves)

    #Expression/operator nodes recurse into children
    for child in ast.iter_child_nodes(node):
        err = _collect_and_validate(child, leaves)
        if err is not None:
            return err
    return None


def _evaluate(node: ast.AST) -> Fraction:
    """Exactly evaluates a validated AST with :class:`Fraction`.

    Raises:
        ZeroDivisionError: If a division by zero is encountered.
    """
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        op = type(node.op)
        if op is ast.Add:
            return left + right
        if op is ast.Sub:
            return left - right
        if op is ast.Mult:
            return left * right
        # op is ast.Div
        if right == 0:
            raise ZeroDivisionError("division by zero")
        return left / right
    raise AssertionError(f"unexpected node during evaluation: {type(node).__name__}")


def verify(expr: str, numbers: list[int], target: int) -> VerifyResult:
    """Verifies a submitted arithmetic expression.

    Args:
        expr: The submitted arithmetic expression (e.g. ``"(8-2)*(7-3)"``).
        numbers: The input numbers that must be used exactly once each (as a multiset).
        target: The value which the expression must evaluate to.

    Returns:
        A :class:`VerifyResult` stating whether the expression is valid.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return VerifyResult(valid=False, error=f"could not parse expression: {exc.msg}")

    leaves: list[int] = []
    structure_error = _collect_and_validate(tree, leaves)
    if structure_error is not None:
        return VerifyResult(valid=False, error=structure_error)

    if Counter(leaves) != Counter(numbers):
        return VerifyResult(
            valid=False,
            error=(
                f"numbers used {sorted(leaves)} do not match the given "
                f"{sorted(numbers)}"
            ),
        )

    try:
        value = _evaluate(tree)
    except ZeroDivisionError:
        return VerifyResult(valid=False, error="division by zero")

    if value != target:
        return VerifyResult(
            valid=False, value=value, error=f"evaluates to {value}, not {target}"
        )

    return VerifyResult(valid=True, value=value)
