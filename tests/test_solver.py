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

def test_one_as_the_only_numerator():
    #5 * (5 - 1/5) = 24: the 1 is the numerator of 1/5, so it can't be pruned as "* 1".
    assert solver.solve([1, 5, 5, 5], 24) == ["(5 - 1 / 5) * 5"]
    assert solver.is_solvable([1, 3, 4, 6], 24)  # 6 / (1 - 3/4)

def test_spare_zero_and_one():
    #(4 - 1) * 12 + 0 * 1: a spare 0 and a spare 1 can't both sit at the root.
    assert solver.is_solvable([0, 1, 1, 12, 4], 36)
    assert solver.is_solvable([1, 0, 0, 5], 5)

def test_matches_brute_force():
    #Cross-check against a plain pick-two-and-combine search over sampled hands (0 included).
    import random
    from fractions import Fraction
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def reach(ms: tuple[Fraction, ...]) -> frozenset[Fraction]:
        if len(ms) == 1:
            return frozenset(ms)
        out: set[Fraction] = set()
        for mask in range(1, (1 << len(ms)) - 1, 2):  # element 0 always on the left
            a = tuple(sorted(x for i, x in enumerate(ms) if mask >> i & 1))
            b = tuple(sorted(x for i, x in enumerate(ms) if not mask >> i & 1))
            for x in reach(a):
                for y in reach(b):
                    out.update((x + y, x - y, y - x, x * y))
                    if y:
                        out.add(x / y)
                    if x:
                        out.add(y / x)
        return frozenset(out)

    rng = random.Random(24)
    for _ in range(300):
        hand = [rng.randint(0, 13) for _ in range(rng.choice([3, 4, 5]))]
        target = rng.choice([24, 36, 107, rng.randint(0, 60)])
        expected = Fraction(target) in reach(tuple(sorted(Fraction(x) for x in hand)))
        assert solver.is_solvable(hand, target) == expected, (hand, target)
