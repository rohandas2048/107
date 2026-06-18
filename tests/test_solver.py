"""Tests for make24.solver."""

from __future__ import annotations
from make24 import solver

def test_classic_solvable():
    #1*2*3*4 = 24, and other solutions.
    solutions = solver.solve([1, 2, 3, 4], 24)
    assert solutions

def test_requires_exact_division():
    #8 / (3 - 8/3) = 24.
    assert solver.is_solvable([8, 3, 8, 3], 24)

def test_unsolvable_hand():
    #[1, 1, 1, 1] cannot reach 24.
    assert not solver.is_solvable([1, 1, 1, 1], 24)

def test_solutions_are_distinct():
    solutions = solver.solve([1, 2, 3, 4], 24)
    assert len(solutions) == len(set(solutions))
