"""Tests for make24.difficulty and make24.shapes."""

from __future__ import annotations

import json

import pytest

from make24 import difficulty, shapes, solver
from make24.difficulty import DifficultyParams


@pytest.mark.parametrize(
    "expr,shape,depth",
    [
        ("1 * 2 * 3 * 4", "P(x,x,x,x)", 1),
        ("(1 + 3) * (2 + 4)", "P(S(x,x),S(x,x))", 2),
        ("(8 - 2) * (7 - 3)", "P(S(x,x),S(x,x))", 2),  # signs don't change the shape
        ("8 / (3 - 8 / 3)", "P(S(P(x,x),x),x)", 3),
        ("1 - (2 - 3)", "S(x,x,x)", 1),  # nested chains of one operation flatten
        ("2 * 7 * 9 + 5 - 3 * 8", "S(P(x,x),P(x,x,x),x)", 2),
        ("5", "x", 0),
    ],
)
def test_shape_and_nesting_depth(expr, shape, depth):
    assert shapes.solution_shape(expr) == shape
    assert shapes.nesting_depth(expr) == depth
    assert difficulty._solution_depth(expr) == depth


def test_flat_chains_are_not_deeper_than_nesting():
    # The old binary-AST depth called 1 * 2 * 3 * 4 deeper than (1 + 3) * (2 + 4).
    assert difficulty._solution_depth("1 * 2 * 3 * 4") < difficulty._solution_depth(
        "(1 + 3) * (2 + 4)"
    )


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_table_covers_every_shape_the_solver_can_make(n):
    table = json.loads(shapes.TABLE_PATH.read_text())["n"][str(n)]
    assert set(table["counts"]) == set(shapes.all_shapes(n))
    assert 0 < table["solvable"] <= table["sampled"]


def test_solver_shapes_match_its_solutions():
    for numbers, target in [([1, 2, 3, 4], 24), ([3, 7, 8, 2, 5], 107), ([1, 5, 5, 5], 24)]:
        found = {shapes.solution_shape(s) for s in solver.solve(numbers, target)}
        assert found == shapes.shapes_that_solve(numbers, target)
        assert found <= set(shapes.all_shapes(len(numbers)))


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_rarity_is_a_0_to_1_scale(n):
    values = {s: shapes.shape_rarity(n, s) for s in shapes.all_shapes(n)}
    assert all(0.0 <= v <= 1.0 for v in values.values())
    mixed = [v for s, v in values.items() if s.count("(") >= 2]
    assert min(mixed) == 0.0  # the most common mixed shape
    assert max(mixed) == 1.0  # the rarest


def test_single_operation_shapes_are_never_rare():
    # A plain product seldom hits the target, but there's nothing to find in it.
    assert shapes.shape_rarity(4, "P(x,x,x,x)") == 0.0
    assert shapes.shape_rarity(5, "S(x,x,x,x,x)") == 0.0


def test_rarity_without_data_is_zero():
    assert shapes.shape_rarity(12, "P(S(x,x),x)") == 0.0


def test_rarer_shapes_are_rarer():
    # For four numbers, a * b + c * d solves far fewer hands than (a * b + c) * d.
    assert shapes.shape_rarity(4, "S(P(x,x),P(x,x))") > shapes.shape_rarity(4, "P(S(P(x,x),x),x)")


def test_empty_solutions_score_zero():
    assert difficulty.difficulty_score([1, 1, 1, 1], 24, []) == 0.0


def test_score_is_in_range():
    for numbers, target in [([1, 2, 3, 4], 24), ([8, 3, 8, 3], 24), ([3, 7, 8, 2, 5], 107)]:
        score = difficulty.difficulty_score(numbers, target, solver.solve(numbers, target))
        assert 0.0 < score < 1.0


def test_rare_shape_scores_harder_than_common_shape():
    # Same depth (2), no division, one solution each; only the shape's rarity differs.
    rare = ["4 * 5 + 2 * 2"]  # S(P(x,x),P(x,x))
    common = ["(1 + 3) * (2 + 4)"]  # P(S(x,x),S(x,x))
    assert difficulty.difficulty_score([4, 5, 2, 2], 24, rare) > difficulty.difficulty_score(
        [1, 3, 2, 4], 24, common
    )
    no_rarity = DifficultyParams(rarity_weight=0.0)
    assert difficulty.difficulty_score(
        [4, 5, 2, 2], 24, rare, no_rarity
    ) == difficulty.difficulty_score([1, 3, 2, 4], 24, common, no_rarity)


def test_rarity_weight_scales_the_rarity_factor():
    sol = "4 * 5 + 2 * 2"
    r = shapes.shape_rarity(4, shapes.solution_shape(sol))
    base = difficulty._solution_hardness(sol, DifficultyParams(rarity_weight=0.0), 4)
    for w in (0.5, 1.0, 2.0):
        h = difficulty._solution_hardness(sol, DifficultyParams(rarity_weight=w), 4)
        assert h == pytest.approx(base * (1 + w * r))


def test_known_hard_puzzles_outscore_easy_ones():
    easy = difficulty.difficulty_score([1, 2, 3, 4], 24, solver.solve([1, 2, 3, 4], 24))
    for hard in ([8, 3, 8, 3], [1, 5, 5, 5], [1, 3, 4, 6]):
        assert difficulty.difficulty_score(hard, 24, solver.solve(hard, 24)) > easy
