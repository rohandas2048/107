"""Animation traces for the "watch the solver work" web tab.

This module does **not** run a full solve (for ``n`` of 7–8 an exhaustive
:func:`make24.solver.solve` takes tens of seconds to minutes). Instead it produces a
*sampled* trace that mirrors how the real solver behaves, cheap enough to build in a
couple of seconds:

* The real solver (:func:`make24.tree_solver._solutions`) parallelizes by round-robining
  the canonical tree shapes across processes — worker ``w`` owns ``trees[w::W]``. We
  reproduce that split exactly, one *panel* per virtual worker, so the visualization
  reflects the genuine work partition.
* Each *frame* is one candidate evaluation: a tree shape, a leaf assignment (permutation
  of the input numbers), a start operator, and a per-layer sign mask. Layer values are
  folded with the real :func:`make24.tree_solver._fold_values`, so every number shown on
  the tree is the value the solver would actually compute there.
* Most frames use randomly sampled (valid) sign masks — these are the millions of misses
  the solver grinds through. A few *hit* frames per worker are found with the real
  :func:`make24.tree_solver._search` (short-circuited), so panels occasionally light up on
  a genuine solution.

The frontend animates each panel's frames quickly; you're not meant to read an individual
tree, just watch the search churn. See :mod:`make24.trees` for the tree encoding.
"""

from __future__ import annotations

import os
import random
from fractions import Fraction

from make24.tree_solver import (
    _SIGNS_CACHE,
    _fold_values,
    _satisfies_constraints,
    _search,
    _value_distinct_perms,
    is_solvable,
)
from make24.trees import Tree, get_tree_set

__all__ = ["build_trace"]

# Keep the panel grid readable even on many-core machines; the real solve still uses every
# core, this only bounds how many panels we draw.
_MAX_PANELS = 8


def _fmt(v: Fraction) -> str:
    """Render an exact value as ``"n"`` or ``"a/b"`` for display."""
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def _layout(tree: Tree) -> dict:
    """Compute drawable node positions and edges for one tree shape.

    Leaves (layer 0) are spread evenly across the top; every higher node is centered over
    the children that feed it, giving a clean top-down tree. ``parents[i][j]`` is the
    layer-``i+1`` node that layer-``i`` node ``j`` feeds into (an edge).
    """
    sizes = tree.sizes
    n = sizes[0]
    xs: list[list[float]] = [[(i / (n - 1) if n > 1 else 0.5) for i in range(n)]]
    for i in range(1, len(sizes)):
        parent_row = tree.parents[i - 1]
        groups: dict[int, list[int]] = {}
        for child, par in enumerate(parent_row):
            groups.setdefault(par, []).append(child)
        row = [
            (sum(xs[i - 1][k] for k in groups[j]) / len(groups[j]) if j in groups else 0.5)
            for j in range(sizes[i])
        ]
        xs.append(row)
    return {
        "xs": xs,
        "parents": [list(p) for p in tree.parents],
        "sizes": list(sizes),
    }


def _frame_values(
    tree: Tree, perm: tuple[int, ...], numbers: list[int], start_op: int, masks: tuple[int, ...]
) -> tuple[list[list[str]], list[str], list[list[int]]] | None:
    """Fold one candidate to per-layer display values; ``None`` on division by zero.

    Returns ``(values, ops, signs)`` where ``values[layer]`` aligns with the tree's nodes
    in that layer, ``ops[layer]`` is ``"add"``/``"mul"``, and ``signs[layer][j]`` is the
    sign bit (1 = subtract/divide) of node ``j``.
    """
    vals = [Fraction(numbers[perm[i]]) for i in range(tree.n)]
    values: list[list[str]] = [[_fmt(v) for v in vals]]
    ops: list[str] = []
    signs: list[list[int]] = []
    op = start_op
    for lvl in range(tree.num_layers):
        nxt = _fold_values(vals, masks[lvl], op, tree.parents[lvl], tree.sizes[lvl + 1])
        if nxt is None:
            return None
        ops.append("add" if op == 0 else "mul")
        signs.append([(masks[lvl] >> i) & 1 for i in range(tree.sizes[lvl])])
        values.append([_fmt(v) for v in nxt])
        vals = nxt
        op = 1 - op
    return values, ops, signs


def _random_masks(tree: Tree, start_op: int, rng: random.Random) -> tuple[int, ...]:
    """Pick a valid sign mask for every layer (op alternates from ``start_op``)."""
    signs = _SIGNS_CACHE[tree.n]
    masks: list[int] = []
    op = start_op
    for lvl in range(tree.num_layers):
        choices = signs[op][(tree.sizes[lvl], tree.partitions[lvl])]
        masks.append(rng.choice(choices))
        op = 1 - op
    return tuple(masks)


def _hit_frames(
    trees: list[Tree], numbers: list[int], target: Fraction, max_hits: int
) -> list[tuple[Tree, tuple[int, ...], int, tuple[int, ...]]]:
    """Find up to ``max_hits`` real solutions among ``trees`` (bounded, short-circuiting)."""
    hits: list[tuple[Tree, tuple[int, ...], int, tuple[int, ...]]] = []
    for tree in trees[:24]:  # bound the work: solvable hands yield hits almost immediately
        cons = tree.constraints
        tried = 0
        for perm in _value_distinct_perms(numbers):
            if cons and not _satisfies_constraints(cons, perm, numbers):
                continue
            tried += 1
            if tried > 8:
                break
            base = [Fraction(numbers[perm[i]]) for i in range(tree.n)]
            for start_op in (0, 1):
                for masks in _search(tree, base, start_op, target):
                    hits.append((tree, perm, start_op, masks))
                    if len(hits) >= max_hits:
                        return hits
                    break  # one hit per (perm, start_op) is enough for the animation
    return hits


def _build_worker(
    worker_id: int,
    trees: list[Tree],
    numbers: list[int],
    target: Fraction,
    frames_per_worker: int,
    max_hits: int,
    rng: random.Random,
) -> dict:
    """Build one panel: the layouts of the trees it owns plus a shuffled frame list."""
    n = len(numbers)
    layout_index: dict[int, int] = {}  # id(tree) -> local layout index
    layouts: list[dict] = []

    def local_idx(tree: Tree) -> int:
        key = id(tree)
        if key not in layout_index:
            layout_index[key] = len(layouts)
            layouts.append(_layout(tree))
        return layout_index[key]

    frames: list[dict] = []

    # Genuine solutions first (so every owned tree that solves can flash at least once).
    for tree, perm, start_op, masks in _hit_frames(trees, numbers, target, max_hits):
        fv = _frame_values(tree, perm, numbers, start_op, masks)
        if fv is None:
            continue
        values, ops, signs = fv
        frames.append(
            {"tree": local_idx(tree), "values": values, "ops": ops, "signs": signs, "hit": True}
        )

    # Fill the rest with sampled misses — the bulk of what the solver actually does.
    attempts = 0
    while len(frames) < frames_per_worker and attempts < frames_per_worker * 6:
        attempts += 1
        tree = rng.choice(trees)
        perm = list(range(n))
        rng.shuffle(perm)
        perm_t = tuple(perm)
        start_op = rng.randint(0, 1)
        masks = _random_masks(tree, start_op, rng)
        fv = _frame_values(tree, perm_t, numbers, start_op, masks)
        if fv is None:
            continue
        values, ops, signs = fv
        frames.append(
            {
                "tree": local_idx(tree),
                "values": values,
                "ops": ops,
                "signs": signs,
                "hit": values[-1][0] == _fmt(target),
            }
        )

    rng.shuffle(frames)
    return {
        "id": worker_id,
        "tree_count": len(trees),
        "trees": layouts,
        "frames": frames,
    }


def _resolve_panels(n_trees: int, panels: int | None) -> int:
    """Mirror the solver's worker count, capped to a readable number of panels."""
    if panels is not None:
        return max(1, min(panels, n_trees))
    return max(1, min(os.cpu_count() or 4, n_trees, _MAX_PANELS))


def build_trace(
    numbers: list[int],
    target: int,
    *,
    panels: int | None = None,
    frames_per_worker: int = 28,
    max_hits_per_worker: int = 4,
    seed: int | None = None,
) -> dict:
    """Build a sampled animation trace for visualizing the solver on ``numbers``/``target``.

    Args:
        numbers: The integers to combine (intended for ``n`` of 7–8, but any ``n`` works).
        target: The exact value to reach.
        panels: Number of worker panels; ``None`` mirrors the solver's worker count (capped).
        frames_per_worker: How many candidate frames each panel cycles through.
        max_hits_per_worker: Up to this many real solution frames are injected per panel.
        seed: Optional RNG seed for reproducible traces.

    Returns:
        A JSON-serializable dict ``{numbers, target, n, solvable, panels, workers:[...]}``
        where each worker carries its owned tree layouts and a shuffled list of frames.
    """
    n = len(numbers)
    if n < 1:
        raise ValueError("need at least one number")
    ts = get_tree_set(n)
    _SIGNS_CACHE[n] = ts.signs
    t = Fraction(target)

    npanels = _resolve_panels(len(ts.trees), panels)
    rng = random.Random(seed)
    workers = [
        _build_worker(
            w,
            list(ts.trees[w::npanels]),
            numbers,
            t,
            frames_per_worker,
            max_hits_per_worker,
            random.Random(rng.random()),
        )
        for w in range(npanels)
    ]
    solvable = is_solvable(numbers, target)  # cheap: short-circuits in milliseconds
    return {
        "numbers": numbers,
        "target": target,
        "n": n,
        "solvable": solvable,
        "panels": npanels,
        "workers": workers,
    }
