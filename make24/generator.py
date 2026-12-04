"""Generates solvable puzzles via rejection sampling, depending on :mod:`make24.solver`."""

from __future__ import annotations
import random
from make24 import solver

__all__ = ["generate"]

def generate(
    n: int = 5,
    target_lo: int = 107,
    target_hi: int = 107,
    lo: int = 1,
    hi: int = 13,
    max_attempts: int = 10000,
) -> tuple[list[int], int, list[str]]:
    """Randomly generates and returns a solvable instance ``(numbers, target, solutions)``.

    Args:
        n: number of inputs to draw.
        target_lo: lowest target value (inclusive).
        target_hi: highest target value (inclusive).
        lo: lowest input (inclusive).
        hi: highest input (inclusive).
        max_attempts: threshold to give up.

    Returns:
        A tuple of the input numbers (in increasing order), the target, and all solutions.

    Raises:
        ValueError: If ``n`` or the ranges are invalid.
        RuntimeError: If no solvable instance is found within ``max_attempts``.
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if lo > hi:
        raise ValueError(f"lo ({lo}) must be <= hi ({hi})")
    if target_lo > target_hi:
        raise ValueError(f"target_lo ({target_lo}) must be <= target_hi ({target_hi})")
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

    for _ in range(max_attempts):
        numbers = sorted(random.randint(lo, hi) for _ in range(n))  # shown in increasing order
        target = random.randint(target_lo, target_hi)
        solutions = solver.solve(numbers, target)
        if solutions:
            return numbers, target, solutions

    raise RuntimeError(
        f"no solvable instance for target in [{target_lo}, {target_hi}] with n={n} "
        f"in [{lo}, {hi}] after {max_attempts} attempts"
    )
