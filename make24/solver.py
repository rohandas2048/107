"""Placeholder solver to be integrated
"""

from __future__ import annotations
__all__ = ["solve", "is_solvable"]

def solve(numbers: list[int], target: int) -> list[str]:
    """Return all distinct solutions, in the form of expressions evaluating to the target.

    Args:
        numbers: inputs to be combined
        target: value to reach

    Returns:
        a list of solutions (as expression strings)

    Raises:
        NotImplementedError because this is just a placeholder for now
    """
    raise NotImplementedError("solve() is not implemented yet")


def is_solvable(numbers: list[int], target: int) -> bool:
    """Return True if any solutions exist

    Args:
        numbers: inputs to be combined
        target: value to reach

    Returns:
        ``True`` if at least one working solution exists.

    Raises:
        NotImplementedError because this is just a placeholder for now
    """
    raise NotImplementedError("is_solvable() is not implemented yet")
