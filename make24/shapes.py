"""Solution shapes, and how rare each shape is among solutions for a given ``n``.

A *shape* is an expression with the numbers and signs erased: flatten every chain of
``+``/``-`` into one sum node and every chain of ``*``/``/`` into one product node, then
write it with sorted children. ``(8 - 2) * (7 - 3)`` and ``(1 + 3) * (2 + 4)`` are both
``P(S(x,x),S(x,x))``; ``1 * 2 * 3 * 4`` is ``P(x,x,x,x)``. These are the solver's own tree
shapes (:mod:`make24.trees`), read back out of an expression.

Rarity comes from ``shape_freq.json``: for each ``n``, random hands (numbers 1-13; half
with target 24, half with a target in 100-200, the app's two modes) were checked for which
shapes solve them. A shape's frequency is the share of solvable hands it solves. Rebuild the
table with ``python -m make24.shapes`` (slow for n = 7-8; see :func:`build_table`).
"""

from __future__ import annotations

import ast
import json
import math
import random
from fractions import Fraction
from functools import cache
from pathlib import Path

from make24 import tree_solver
from make24.trees import Tree, get_tree_set

__all__ = ["solution_shape", "nesting_depth", "shape_rarity", "build_table"]

TABLE_PATH = Path(__file__).parent / "shape_freq.json"

# Flattened expression: "x" for a number, or (kind, children) with kind "S" or "P".
_Flat = str | tuple[str, list["_Flat"]]


def _flatten(node: ast.AST) -> _Flat:
    if isinstance(node, ast.Expression):
        return _flatten(node.body)
    if isinstance(node, ast.UnaryOp):
        return _flatten(node.operand)
    if isinstance(node, ast.BinOp):
        kind = "S" if isinstance(node.op, (ast.Add, ast.Sub)) else "P"
        children: list[_Flat] = []
        for side in (node.left, node.right):
            sub = _flatten(side)
            if isinstance(sub, tuple) and sub[0] == kind:
                children.extend(sub[1])  # a - (b - c) is one sum; a / (b / c) one product
            else:
                children.append(sub)
        return (kind, children)
    return "x"


def _signature(flat: _Flat) -> str:
    if isinstance(flat, str):
        return flat
    return flat[0] + "(" + ",".join(sorted(_signature(c) for c in flat[1])) + ")"


def _depth(flat: _Flat) -> int:
    if isinstance(flat, str):
        return 0
    return 1 + max(_depth(c) for c in flat[1])


def solution_shape(solution: str) -> str:
    """The shape signature of an expression, e.g. ``"P(S(x,x),S(x,x))"``."""
    return _signature(_flatten(ast.parse(solution, mode="eval")))


def nesting_depth(solution: str) -> int:
    """How many sum/product levels are nested: ``1 * 2 * 3 * 4`` is 1, ``(a + b) * c`` is 2.

    Unlike the depth of Python's binary AST, a flat chain doesn't count once per operator.
    """
    return _depth(_flatten(ast.parse(solution, mode="eval")))


def _shape_depth(shape: str) -> int:
    depth = best = 0
    for ch in shape:
        if ch == "(":
            depth += 1
            best = max(best, depth)
        elif ch == ")":
            depth -= 1
    return best


@cache
def _table() -> dict[int, tuple[dict[str, float], float, float]]:
    """``n -> (frequency per shape, most common mixed frequency, rarest mixed frequency)``."""
    try:
        raw = json.loads(TABLE_PATH.read_text())
    except FileNotFoundError:
        return {}
    out: dict[int, tuple[dict[str, float], float, float]] = {}
    for key, entry in raw["n"].items():
        solvable = entry["solvable"]
        if solvable == 0:
            continue
        freq = {s: c / solvable for s, c in entry["counts"].items()}
        seen = [f for s, f in freq.items() if f > 0 and _shape_depth(s) >= 2]
        if seen:
            out[int(key)] = (freq, max(seen), min(seen))
    return out


def shape_rarity(n: int, shape: str) -> float:
    """How rare ``shape`` is among solutions for ``n`` numbers, in ``[0, 1]``.

    On a log scale between the most common shape that mixes operations (0) and the rarest
    one seen in the sample (1); shapes never seen also get 1. Shapes with a single operation
    (a plain sum or product) are always 0: they rarely hit a target, but there is no
    structure to find, so rarity there isn't difficulty. Also 0 when there's no data for ``n``.
    """
    if _shape_depth(shape) <= 1:
        return 0.0
    entry = _table().get(n)
    if entry is None:
        return 0.0
    freq, top, rarest = entry
    if top <= rarest:
        return 0.0
    f = min(top, max(freq.get(shape, 0.0), rarest))
    return math.log(top / f) / math.log(top / rarest)


# ---- building the table ----


def _skeleton(tree: Tree, start_op: int) -> str:
    """Shape of a solver tree with operation ``start_op`` at the leaves' layer."""
    nodes = ["x"] * tree.n
    op = start_op
    for lvl in range(tree.num_layers):
        groups: list[list[str]] = [[] for _ in range(tree.sizes[lvl + 1])]
        for i, node in enumerate(nodes):
            groups[tree.parents[lvl][i]].append(node)
        kind = "S" if op == 0 else "P"
        nodes = [g[0] if len(g) == 1 else f"{kind}({','.join(sorted(g))})" for g in groups]
        op = 1 - op
    return nodes[0]


def all_shapes(n: int) -> list[str]:
    """Every shape the solver can produce for ``n`` numbers."""
    ts = get_tree_set(n)
    return sorted({_skeleton(t, op) for t in ts.trees for op in (0, 1)})


def shapes_that_solve(numbers: list[int], target: int) -> set[str]:
    """The shapes of all solutions, without enumerating every solution.

    Same answer as ``{solution_shape(s) for s in solver.solve(numbers, target)}``, but each
    tree shape stops at its first hit, so it is several times faster.
    """
    n = len(numbers)
    ts = get_tree_set(n)
    tree_solver._SIGNS_CACHE[n] = ts.signs
    t = Fraction(target)
    hit: set[str] = set()
    for tree in ts.trees:
        for start_op in (0, 1):
            shape = _skeleton(tree, start_op)
            if shape in hit:
                continue
            for perm in tree_solver._value_distinct_perms(numbers):
                cons = tree.constraints
                if cons and not tree_solver._satisfies_constraints(cons, perm, numbers):
                    continue
                base = [Fraction(numbers[perm[i]]) for i in range(n)]
                if tree_solver._search(tree, base, start_op, t):
                    hit.add(shape)
                    break
    return hit


def _sample(args: tuple[int, int]) -> list[str]:
    n, seed = args
    rng = random.Random(seed)
    numbers = [rng.randint(1, 13) for _ in range(n)]
    target = 24 if seed % 2 == 0 else rng.randint(100, 200)
    return sorted(shapes_that_solve(numbers, target))


DEFAULT_SAMPLES = {1: 400, 2: 400, 3: 2000, 4: 3000, 5: 1500, 6: 600, 7: 240, 8: 64}


def build_table(samples: dict[int, int] | None = None, workers: int | None = None) -> dict:
    """Sample hands for each ``n`` and count how many solvable hands each shape solves.

    Seeds are fixed, so the table is reproducible. Takes about an hour on two cores with the
    default sample sizes, almost all of it n = 7 and 8.
    """
    from multiprocessing import Pool

    samples = samples or DEFAULT_SAMPLES
    out: dict = {
        "about": "share of sampled solvable hands each shape solves; see make24/shapes.py",
        "n": {},
    }
    with Pool(workers) as pool:
        for n, count in samples.items():
            counts = dict.fromkeys(all_shapes(n), 0)
            solvable = 0
            jobs = [(n, 10_000 * n + i) for i in range(count)]
            for hit in pool.imap_unordered(_sample, jobs, chunksize=1):
                if hit:
                    solvable += 1
                    for shape in hit:
                        counts[shape] += 1
            out["n"][str(n)] = {"sampled": count, "solvable": solvable, "counts": counts}
    return out


if __name__ == "__main__":
    table = build_table()
    text = json.dumps(table, indent=1, sort_keys=True) + "\n"
    TABLE_PATH.write_text(text)
    web = Path(__file__).parent.parent / "web" / "shape_freq.json"
    if web.parent.exists():
        web.write_text(text)
    print(f"wrote {TABLE_PATH}" + (f" and {web}" if web.parent.exists() else ""))
