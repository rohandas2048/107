"""Difficulty scoring for generated instances with a temporary metric based on the two signals on the solutions.

- **Depth** of the solution tree/AST. See :func:`_solution_depth`.
- **Division** (expressions that use non-trivial division (so excluding division of the form n/n or n/1). 

The score is computed as follows:
    h_i     = DEPTH_BASE ** depth_i * (1 + DIVISION_WEIGHT * div_i)   per solution
    easiest = min(h_i)                                                
    raw     = easiest / (1 + n_solutions)                             
    score   = raw / (1 + raw)                                         to squash to [0, 1]
"""

from __future__ import annotations
import ast
from dataclasses import dataclass
from fractions import Fraction

__all__ = ["DifficultyParams", "difficulty_score"]

@dataclass(frozen=True)
class DifficultyParams:
    """Parameters for the scoring formula.

    Attributes:
        depth_base: base of exponent for tree depth weighting.
        division_weight: contribution of division to hardness.
    """

    depth_base: float = 1.5
    division_weight: float = 0.5


def _solution_depth(solution: str) -> int:
    """Returns the AST-depth of an expression string.

    Args:
        solution: A solution expression string.

    Returns:
        The depth of the solution's expression tree.
    """

    def depth(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return depth(node.body)
        if isinstance(node, ast.BinOp):
            return 1 + max(depth(node.left), depth(node.right))
        if isinstance(node, ast.UnaryOp):
            return depth(node.operand)
        return 0  # Constant / leaf

    return depth(ast.parse(solution, mode="eval"))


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
    """Returns the number of *non-trivial* division operators in a solution string, excluding divisions that feature or equal one."""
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


def _solution_hardness(solution: str, params: DifficultyParams) -> float:
    """Exponential hardness scale."""
    depth = _solution_depth(solution)
    divisions = _division_count(solution)
    return params.depth_base**depth * (1 + params.division_weight * divisions)


def difficulty_score(
    numbers: list[int],
    target: int,
    solutions: list[str],
    params: DifficultyParams | None = None,
) -> float:
    """Returns a difficulty score in ``[0, 1]``; higher is harder.

    Only depends on ``solutions``. ``numbers`` and ``target`` are unused (for now).

    Args:
        numbers: The input numbers (unused for now)
        target: The target (unused for now)
        solutions: All solutions found by the solver
        params: For tuning, defaults to :class:`DifficultyParams`.

    Returns:
        A diffulty float in ``[0, 1)``.
    """
    del numbers, target  #unused

    if not solutions:
        return 0.0

    params = params or DifficultyParams()
    easiest = min(_solution_hardness(sol, params) for sol in solutions)
    raw = easiest / (1 + len(solutions))
    return raw / (1 + raw)