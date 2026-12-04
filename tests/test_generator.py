"""Tests for make24.generator."""

from __future__ import annotations
from make24 import generator, solver

def test_generated_instance_is_solvable():
    numbers, target, solutions = generator.generate(n=4, target_lo=24, target_hi=24)
    assert len(numbers) == 4
    assert target == 24
    assert solutions
    assert solver.solve(numbers, 24)

def test_respects_range_and_count():
    numbers, _, _ = generator.generate(n=5, target_lo=24, target_hi=24, lo=2, hi=9)
    assert len(numbers) == 5
    assert all(2 <= x <= 9 for x in numbers)

def test_random_target_within_range():
    _, target, solutions = generator.generate(n=5, target_lo=100, target_hi=200)
    assert 100 <= target <= 200
    assert solutions
def test_numbers_come_back_sorted():
    for _ in range(20):
        numbers, _, _ = generator.generate(n=5, target_lo=24, target_hi=24)
        assert numbers == sorted(numbers)
