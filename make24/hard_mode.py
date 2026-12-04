"""Hard mode: generates instances in parallel, ranks by difficulty, gives the user harder problems.

Uses :mod:`make24.solver` for solving and :mod:`make24.difficulty` for scoring, returning the hardest solvable instance.
Parallelism is across states, rather than within a solver.
"""

from __future__ import annotations
import os
import random
from dataclasses import dataclass
from multiprocessing import Pool
from make24 import difficulty, solver

__all__ = ["HardModeResult", "find_hardest", "find_hardest_multi_target"]

@dataclass(frozen=True)
class HardModeResult:
    """The hardest found instance.

    Attributes:
        numbers: The hardest instance's inputs, in increasing order.
        target: The hardest instance's target.
        solutions: All solutions to the hardest instance.
        score: Its difficulty score.
        n_states: Number of generated/attempted states.
        n_solvable: Number of solvable states.
    """

    numbers: list[int]
    target: int
    solutions: list[str]
    score: float
    n_states: int
    n_solvable: int

@dataclass(frozen=True)
class _Scored:
    """Solved+scored state."""

    numbers: list[int]
    target: int
    solutions: list[str]
    score: float


def _resolve_workers(workers: int | None) -> int:
    """Worker count (at least 1)."""
    if workers is not None:
        if workers < 1:
            raise ValueError(f"workers must be >= 1, got {workers}")
        return workers
    return os.cpu_count() or 1


def _solve_and_score(params: tuple[int, int, int, int, int]) -> _Scored | None:
    """Samples, solves, and scores a (fixed target) state within a worker process. Returns ``None`` if the sampled state is unsolvable."""
    seed, n, target, lo, hi = params
    rng = random.Random(seed)
    numbers = sorted(rng.randint(lo, hi) for _ in range(n))  # shown in increasing order
    solutions = solver.solve(numbers, target)
    if not solutions:
        return None
    score = difficulty.difficulty_score(numbers, target, solutions)
    return _Scored(numbers=numbers, target=target, solutions=solutions, score=score)


def _solve_and_score_multi(params: tuple[int, int, int, int, int, int]) -> _Scored | None:
    """Samples, solves, and scores a (random target) state within a worker process. Returns ``None`` if the sampled state is unsolvable."""
    seed, n, target_lo, target_hi, lo, hi = params
    rng = random.Random(seed)
    target = rng.randint(target_lo, target_hi)
    numbers = sorted(rng.randint(lo, hi) for _ in range(n))  # shown in increasing order
    solutions = solver.solve(numbers, target)
    if not solutions:
        return None
    score = difficulty.difficulty_score(numbers, target, solutions)
    return _Scored(numbers=numbers, target=target, solutions=solutions, score=score)


def find_hardest(
    n_instances: int = 100,
    n: int = 6,
    target: int = 24,
    lo: int = 1,
    hi: int = 13,
    workers: int | None = None,
) -> HardModeResult:
    """Generates ``n_instances`` random states, solves and scores each of them, and returns the hardest.

    Args:
        n_instances: Number of states to generate.
        n: Number of inputs.
        target: Target of each state.
        lo: Lowest possible input (inclusive).
        hi: Highest possible input(inclusive).
        workers: Worker process count, defaulting to ``os.cpu_count()``.

    Returns:
        A :class:`HardModeResult` for the hardest solvable state.

    Raises:
        ValueError: If ``n_instances`` or ``workers`` are invalid.
        RuntimeError: If none of the sampled states were solvable.
    """
    if n_instances < 1:
        raise ValueError(f"n_instances must be >= 1, got {n_instances}")
    n_workers = _resolve_workers(workers)

    tasks = [(_seed(), n, target, lo, hi) for _ in range(n_instances)]
    with Pool(processes=n_workers) as pool:
        scored = pool.map(_solve_and_score, tasks)

    return _pick_hardest(scored, n_instances)


def find_hardest_multi_target(
    n_instances: int = 100,
    n: int = 6,
    target_lo: int = 100,
    target_hi: int = 200,
    lo: int = 1,
    hi: int = 13,
    workers: int | None = None,
) -> HardModeResult:
    """Random target version of :func:`find_hardest`.

    Args:
        n_instances: Number of states to generate.
        n: Number of inputs.
        target_lo: Lowest possible target (inclusive).
        target_hi: Highest possible target (inclusive).
        lo: Lowest possible input (inclusive).
        hi: Highest possible input(inclusive).
        workers: Worker process count, defaulting to ``os.cpu_count()``.

    Returns:
        A :class:`HardModeResult` for the hardest solvable state.

    Raises:
        ValueError: If ``n_instances`` or ``workers`` are invalid.
        RuntimeError: If none of the sampled states were solvable.
    """
    if n_instances < 1:
        raise ValueError(f"n_instances must be >= 1, got {n_instances}")
    n_workers = _resolve_workers(workers)

    tasks = [(_seed(), n, target_lo, target_hi, lo, hi) for _ in range(n_instances)]
    with Pool(processes=n_workers) as pool:
        scored = pool.map(_solve_and_score_multi, tasks)

    return _pick_hardest(scored, n_instances)


def _seed() -> int:
    """Generates a fresh seed for each worker."""
    return random.getrandbits(64)


def _pick_hardest(scored: list[_Scored | None], n_states: int) -> HardModeResult:
    """Returns the hardest solvable state as a :class:`HardModeResult`."""
    solvable = [s for s in scored if s is not None]
    if not solvable:
        raise RuntimeError(f"none of the {n_states} sampled states were solvable")
    hardest = max(solvable, key=lambda s: s.score)
    return HardModeResult(
        numbers=hardest.numbers,
        target=hardest.target,
        solutions=hardest.solutions,
        score=hardest.score,
        n_states=n_states,
        n_solvable=len(solvable),
    )
