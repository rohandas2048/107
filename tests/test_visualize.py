"""Tests for make24.visualize (the sampled solver trace behind the web "visualize" tab)."""

from __future__ import annotations

from fractions import Fraction

import pytest

from make24 import visualize


def _frac(s: str) -> Fraction:
    return Fraction(s)


def _check_frame(layout: dict, frame: dict) -> None:
    """Re-fold a frame from its leaves and confirm every displayed value is what it claims.

    Additive nodes show the absolute value, as the solver folds them (so a - b and b - a are
    one shape).
    """
    values = frame["values"]
    sizes = layout["sizes"]
    assert [len(row) for row in values] == sizes
    for lvl, op in enumerate(frame["ops"]):
        parents = layout["parents"][lvl]
        signs = frame["signs"][lvl]
        assert len(parents) == len(signs) == sizes[lvl]
        for p in range(sizes[lvl + 1]):
            kids = [j for j, par in enumerate(parents) if par == p]
            assert kids, "every node above the leaves has a child"
            if op == "add":
                acc = abs(sum((-1 if signs[j] else 1) * _frac(values[lvl][j]) for j in kids))
            else:
                acc = Fraction(1)
                for j in kids:
                    v = _frac(values[lvl][j])
                    acc = acc / v if signs[j] else acc * v
            assert acc == _frac(values[lvl + 1][p]), (lvl, p, frame)


def test_trace_shape_and_json_fields():
    trace = visualize.build_trace([3, 7, 8, 2], 24, panels=3, seed=0)
    assert trace["numbers"] == [3, 7, 8, 2]
    assert trace["target"] == 24
    assert trace["n"] == 4
    assert trace["panels"] == len(trace["workers"]) == 3
    for w, worker in enumerate(trace["workers"]):
        assert worker["id"] == w
        assert worker["frames"]
        for frame in worker["frames"]:
            assert 0 <= frame["tree"] < len(worker["trees"])
            assert len(frame["values"]) == len(frame["ops"]) + 1
            assert len(frame["values"][-1]) == 1  # one root


def test_leaves_are_the_input_numbers():
    numbers = [3, 7, 8, 2, 5]
    trace = visualize.build_trace(numbers, 107, seed=1)
    for worker in trace["workers"]:
        for frame in worker["frames"]:
            assert sorted(int(v) for v in frame["values"][0]) == sorted(numbers)


@pytest.mark.parametrize(
    "numbers,target", [([3, 7, 8, 2], 24), ([8, 3, 8, 3], 24), ([3, 7, 8, 2, 5, 9, 4], 107)]
)
def test_every_frame_folds_correctly(numbers, target):
    trace = visualize.build_trace(numbers, target, seed=2)
    for worker in trace["workers"]:
        for frame in worker["frames"]:
            _check_frame(worker["trees"][frame["tree"]], frame)


def test_hits_really_hit_and_misses_really_miss():
    trace = visualize.build_trace([3, 7, 8, 2, 5, 9, 4], 107, seed=3)
    frames = [f for w in trace["workers"] for f in w["frames"]]
    assert trace["solvable"]
    assert any(f["hit"] for f in frames)
    for f in frames:
        assert f["hit"] == (_frac(f["values"][-1][0]) == 107)


def test_unsolvable_hand_has_no_hits():
    trace = visualize.build_trace([1, 1, 1, 1], 24, seed=4)
    assert not trace["solvable"]
    assert not any(f["hit"] for w in trace["workers"] for f in w["frames"])


def test_the_tree_shapes_are_split_round_robin_like_the_solver():
    from make24.trees import get_tree_set

    n_trees = len(get_tree_set(5).trees)
    trace = visualize.build_trace([3, 7, 8, 2, 5], 24, panels=4, seed=5)
    counts = [w["tree_count"] for w in trace["workers"]]
    assert sum(counts) == n_trees
    assert max(counts) - min(counts) <= 1


def test_panels_are_capped_by_tree_count():
    trace = visualize.build_trace([4], 4, panels=10, seed=6)  # one number → one tree shape
    assert trace["panels"] == 1


def test_seed_makes_traces_reproducible():
    a = visualize.build_trace([3, 7, 8, 2, 5, 9], 107, panels=2, seed=7)
    b = visualize.build_trace([3, 7, 8, 2, 5, 9], 107, panels=2, seed=7)
    assert a == b


def test_layout_positions_are_in_the_unit_box():
    trace = visualize.build_trace(
        [3, 7, 8, 2, 5, 9, 4, 6], 107, panels=2, frames_per_worker=4, seed=8
    )
    for worker in trace["workers"]:
        for layout in worker["trees"]:
            for row in layout["xs"]:
                assert all(0 <= x <= 1 for x in row)
            assert len(layout["xs"][-1]) == 1


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        visualize.build_trace([], 24)
