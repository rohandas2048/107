"""Public entry points for the solver, wrapper based on the tree generator and solvers."""

from __future__ import annotations
from make24.tree_solver import (
    count_labelled_signed_trees,
    count_labelled_trees,
    is_solvable,
    solve,
    solve_range,
)

__all__ = [
    "solve",
    "is_solvable",
    "solve_range",
    "count_labelled_trees",
    "count_labelled_signed_trees",
]
