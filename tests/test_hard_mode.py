"""Tests for make24.hard_mode"""

from __future__ import annotations
from make24 import hard_mode

def test_produces_result():
    result = hard_mode.find_hardest(n_instances=8, n=4, target=24, workers=2)
    assert result.solutions
    assert 0.0 <= result.score <= 1.0
    assert result.n_states == 8
    assert 0 < result.n_solvable <= 8

def test_multi_target_range():
    result = hard_mode.find_hardest_multi_target(
        n_instances=8, n=5, target_lo=100, target_hi=200, workers=2
    )
    assert 100 <= result.target <= 200
def test_hardest_numbers_come_back_sorted():
    result = hard_mode.find_hardest(n_instances=12, n=4, target=24, workers=1)
    assert result.numbers == sorted(result.numbers)
    multi = hard_mode.find_hardest_multi_target(
        n_instances=12, n=4, target_lo=20, target_hi=40, workers=1
    )
    assert multi.numbers == sorted(multi.numbers)
