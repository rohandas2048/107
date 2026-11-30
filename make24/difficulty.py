"""Difficulty scoring for generated instances, from three signals on the solutions.

- **Depth**: how many sum/product levels are nested (:func:`make24.shapes.nesting_depth`).
  ``1 * 2 * 3 * 4`` is 1, ``(1 + 3) * (2 + 4)`` is 2, ``8 / (3 - 8 / 3)`` is 3.
- **Division**: non-trivial divisions (so excluding division of the form n/n or n/1).
- **Shape rarity**: how seldom the solution's shape solves hands with this many numbers
  (:func:`make24.shapes.shape_rarity`): 0 for the most common shape up to 1 for the rarest.
  Plain sums and products never count as rare.

The score is computed as follows:
    h_i     = DEPTH_BASE ** depth_i * (1 + DIVISION_WEIGHT * div_i) * (1 + RARITY_WEIGHT * rare_i)
    easiest = min(h_i)                                                per solution, then
    raw     = easiest / (1 + n_solutions)
    score   = raw / (1 + raw)                                         to squash to [0, 1]

So a puzzle is as easy as its easiest solution, and more solutions make it easier still.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction

from make24.shapes import nesting_depth, shape_rarity, solution_shape

__all__ = ["DifficultyParams", "difficulty_score"]

@dataclass(frozen=True)
class DifficultyParams:
    """Parameters for the scoring formula.

    Attributes:
        depth_base: base of exponent for tree depth weighting.
        division_weight: contribution of division to hardness.
        rarity_weight: contribution of a rare solution shape (rarity 1 multiplies by 1 + this).
    """

    depth_base: float = 1.5
    division_weight: float = 0.5
    rarity_weight: float = 0.5


def _solution_depth(solution: str) -> int:
    """Returns how many sum/product levels a solution nests (see :func:`nesting_depth`).

    Args:
        solution: A solution expression string.

    Returns:
        The nesting depth; a flat chain like ``1 * 2 * 3 * 4`` is 1, not 3.
    """
    return nesting_depth(solution)


def _eval(node: ast.AST) -> Fraction:
    """Exactly evaluates an arithmetic AST node to a :class:`~fractions.Fraction`."""
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp):
        operand = _eval(node.operand)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp):
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError(f"unsupported node: {ast.dump(node)}")


def _division_count(solution: str) -> int:
    """Returns the number of *non-trivial* divisions in a solution (not n/n or n/1)."""
    tree = ast.parse(solution, mode="eval")
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            try:
                num, den = _eval(node.left), _eval(node.right)
            except ZeroDivisionError:
                count += 1 #shouldn't matter
                continue
            if num == den or den == 1:
                continue
            count += 1
    return count


def _solution_hardness(solution: str, params: DifficultyParams, n: int | None = None) -> float:
    """Exponential in depth, scaled up by divisions and (given ``n``) by shape rarity."""
    depth = _solution_depth(solution)
    divisions = _division_count(solution)
    rarity = shape_rarity(n, solution_shape(solution)) if n is not None else 0.0
    return (
        params.depth_base**depth
        * (1 + params.division_weight * divisions)
        * (1 + params.rarity_weight * rarity)
    )


def difficulty_score(
    numbers: list[int],
    target: int,
    solutions: list[str],
    params: DifficultyParams | None = None,
) -> float:
    """Returns a difficulty score in ``[0, 1]``; higher is harder.

    ``target`` is unused (for now); ``numbers`` only supplies ``n`` for the shape rarity.

    Args:
        numbers: The input numbers.
        target: The target (unused for now).
        solutions: All solutions found by the solver.
        params: For tuning, defaults to :class:`DifficultyParams`.

    Returns:
        A difficulty float in ``[0, 1)``.
    """
    del target  # unused

    if not solutions:
        return 0.0

    params = params or DifficultyParams()
    n = len(numbers)
    easiest = min(_solution_hardness(sol, params, n) for sol in solutions)
    raw = easiest / (1 + len(solutions))
    return raw / (1 + raw)
