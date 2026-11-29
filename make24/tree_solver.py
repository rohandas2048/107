"""Solver given the precomputed trees in :mod:`make24.trees`.

This module loads the precomputed trees and evaluates each shape+assignment on an input set
with exact rational arithmetic (:class:`fractions.Fraction`) and returns the distinct expressions that hit the target.

Operator encoding: ``op == 0`` denotes an additive layer and ``op == 1`` is
multiplicative (``*`` / ``/``). Sign bits denote negation or reciprocation.
Layers alternate between the two operations.

Parallelism: the search parallelizes across independent tree shapes for large ``n``. 
This disables for small ``n`` and ``is_solvable`` (which short-circuits upon finding a solution),
and inside a daemon ``Pool`` worker (e.g. in ``hard_mode``). See :func:`_resolve_parallel_workers`.
"""

from __future__ import annotations
import itertools
import multiprocessing
import os
from dataclasses import dataclass
from fractions import Fraction
from make24.trees import Tree, get_tree_set

__all__ = [
    "solve",
    "is_solvable",
    "solve_range",
    "count_labelled_trees",
    "count_labelled_signed_trees",
]

#for n<=6, the solver takes O(1) second -> parallelism is suboptimal
_PARALLEL_MIN_N = 7


#Nodes carry the exact value, expression, and a key for de-duplication.
@dataclass(frozen=True)
class _Node:
    value: Fraction
    expr: str
    kind: str
    canon: tuple


def _value_distinct_perms(numbers: list[int]):
    """Yield index permutations."""
    n = len(numbers)
    seen: set[tuple[int, ...]] = set()
    for perm in itertools.permutations(range(n)):
        key = tuple(numbers[i] for i in perm)
        if key in seen:
            continue
        seen.add(key)
        yield perm


def _satisfies_constraints(
    constraints: tuple[tuple[int, int, int, int], ...], perm: tuple[int, ...], numbers: list[int]
) -> bool:
    """Checks that ``perm`` assigns values according to the tree's constraints. 

    Each constraint ``(a_lo, a_hi, b_lo, b_hi)`` marks two identical sibling subtrees, so we force ``max(a) <= max(b)``.
    """
    for a_lo, a_hi, b_lo, b_hi in constraints:
        max_a = max(numbers[perm[k]] for k in range(a_lo, a_hi + 1))
        max_b = max(numbers[perm[k]] for k in range(b_lo, b_hi + 1))
        if max_a > max_b:
            return False
    return True


def _identity_pruned(
    value: Fraction, bit: int, op: int, is_final: bool, keep_one: bool = False
) -> bool:
    """Whether combining ``value`` (sign ``bit``) into a multi-child group is pruned.

    Restriction: operations involving their corresponding identity must be unsigned and in the
    final layer, since ``x + 0`` and ``x * 1`` can usually be moved to the root. ``keep_one``
    marks the exceptions for an unsigned ``1`` in a product (see :func:`_keep_ones`).
    """
    identity = 0 if op == 0 else 1
    if value != identity:
        return False
    if bit == 1:
        return True
    return not is_final and not (op == 1 and keep_one)


def _keep_ones(
    values: list[Fraction], mask: int, parents_lvl: tuple[int, ...], next_size: int
) -> list[bool]:
    """Per group of a multiplicative layer: may an unsigned ``1`` stay below the root?

    Yes when the ``1`` is the group's only numerator (``1 / 5``: without it only reciprocals
    remain, which nothing else expresses), or when the group has a zero numerator (``0 * 1``:
    a spare 0 and a spare 1 can't both sit at the root, which is a sum or a product, not both).
    """
    numerators = [0] * next_size
    has_zero = [False] * next_size
    for i, p in enumerate(parents_lvl):
        if not (mask >> i) & 1:
            numerators[p] += 1
            if values[i] == 0:
                has_zero[p] = True
    return [numerators[p] == 1 or has_zero[p] for p in range(next_size)]


def _fold_values(
    values: list[Fraction], mask: int, op: int, parents_lvl: tuple[int, ...], next_size: int
) -> list[Fraction] | None:
    """Combine one layer's values into the next.

    Returns ``None`` on division by zero or when an operand violates the 0/1 handling
    rule (see :func:`_identity_pruned`). Additive nodes take the absolute value.
    """
    is_final = next_size == 1
    group_size = [0] * next_size
    for p in parents_lvl:
        group_size[p] += 1
    if op == 0:
        nxt = [Fraction(0)] * next_size
        for i, v in enumerate(values):
            p = parents_lvl[i]
            bit = (mask >> i) & 1
            if group_size[p] >= 2 and _identity_pruned(v, bit, op, is_final):
                return None
            if bit:
                nxt[p] -= v
            else:
                nxt[p] += v
        return [abs(v) for v in nxt]
    else:
        # Only layers holding a 1 need the exception bookkeeping.
        keep = _keep_ones(values, mask, parents_lvl, next_size) if 1 in values else None
        nxt = [Fraction(1)] * next_size
        for i, v in enumerate(values):
            p = parents_lvl[i]
            bit = (mask >> i) & 1
            if group_size[p] >= 2 and _identity_pruned(
                v, bit, op, is_final, keep_one=keep is not None and keep[p]
            ):
                return None
            if bit:
                if v == 0:
                    return None
                nxt[p] /= v
            else:
                nxt[p] *= v
    return nxt


def _search(tree: Tree, base: list[Fraction], start_op: int, target: Fraction) -> list[tuple[int, ...]]:
    """Return the per-layer sign-mask sequences (for ``start_op``) that reach ``target``."""
    signs = _SIGNS_CACHE[tree.n]
    s = tree.num_layers
    hits: list[tuple[int, ...]] = []
    masks: list[int] = []

    def rec(lvl: int, values: list[Fraction], op: int) -> None:
        if lvl == s:
            if values[0] == target:
                hits.append(tuple(masks))
            return
        for mask in signs[op][(tree.sizes[lvl], tree.partitions[lvl])]:
            nxt = _fold_values(values, mask, op, tree.parents[lvl], tree.sizes[lvl + 1])
            if nxt is None:
                continue
            masks.append(mask)
            rec(lvl + 1, nxt, 1 - op)
            masks.pop()

    rec(0, base, start_op)
    return hits


def _paren(node: _Node, parent_kind: str) -> str:
    """Parenthesize a sum that sits inside a product; nothing else needs it (alternation)."""
    if parent_kind == "prod" and node.kind == "sum":
        return f"({node.expr})"
    return node.expr


def _make_sum(children: list[tuple[_Node, int]]) -> _Node:
    #Additive nodes have abs(signed sum).
    added = [n for n, bit in children if not bit]
    subbed = [n for n, bit in children if bit]
    pos = sum((n.value for n in added), Fraction(0))
    neg = sum((n.value for n in subbed), Fraction(0))
    if pos >= neg:
        front, back, value = added, subbed, pos - neg
    else:
        front, back, value = subbed, added, neg - pos
    parts = [_paren(front[0], "sum")]
    parts += [f"+ {_paren(n, 'sum')}" for n in front[1:]]
    parts += [f"- {_paren(n, 'sum')}" for n in back]
    canon = ("+", tuple(sorted(n.canon for n in front)), tuple(sorted(n.canon for n in back)))
    return _Node(value=value, expr=" ".join(parts), kind="sum", canon=canon)


def _make_prod(children: list[tuple[_Node, int]]) -> _Node:
    nums = [n for n, bit in children if not bit]
    dens = [n for n, bit in children if bit]
    value = Fraction(1)
    for n in nums:
        value *= n.value
    for n in dens:
        value /= n.value
    parts = [_paren(nums[0], "prod")]
    parts += [f"* {_paren(n, 'prod')}" for n in nums[1:]]
    parts += [f"/ {_paren(n, 'prod')}" for n in dens]
    canon = ("*", tuple(sorted(n.canon for n in nums)), tuple(sorted(n.canon for n in dens)))
    return _Node(value=value, expr=" ".join(parts), kind="prod", canon=canon)


def _reconstruct(
    tree: Tree, perm: tuple[int, ...], numbers: list[int], start_op: int, masks: tuple[int, ...]
) -> _Node:
    """Rebuild the full expression node for a valid solution (perm, start_op, masks)."""
    nodes = [
        _Node(Fraction(numbers[perm[i]]), str(numbers[perm[i]]), "num", ("n", numbers[perm[i]]))
        for i in range(tree.n)
    ]
    op = start_op
    for lvl in range(tree.num_layers):
        groups: list[list[tuple[_Node, int]]] = [[] for _ in range(tree.sizes[lvl + 1])]
        mask = masks[lvl]
        for i, node in enumerate(nodes):
            groups[tree.parents[lvl][i]].append((node, (mask >> i) & 1))
        nxt: list[_Node] = []
        for group in groups:
            if len(group) == 1:  #no operation, passes through
                nxt.append(group[0][0])
            elif op == 0:
                nxt.append(_make_sum(group))
            else:
                nxt.append(_make_prod(group))
        nodes = nxt
        op = 1 - op
    return nodes[0]

_SIGNS_CACHE: dict[int, dict[int, dict[tuple[int, int], tuple[int, ...]]]] = {}

def _solve_chunk(
    numbers: list[int],
    lo: Fraction,
    hi: Fraction,
    trees: list[Tree],
    *,
    first_only: bool,
) -> dict[tuple, str]:
    """Evaluate a subset (because of parallelization) of tree shapes; return ``{canon: expr}`` for working solutions that are found."""
    n = len(numbers)
    found: dict[tuple, str] = {}
    exact = lo == hi  #if solver looks for an exact number

    for tree in trees:
        cons = tree.constraints
        for perm in _value_distinct_perms(numbers):
            if cons and not _satisfies_constraints(cons, perm, numbers):
                continue  # redundant ordering of identical sibling subtrees
            base = [Fraction(numbers[perm[i]]) for i in range(n)]
            for start_op in (0, 1):
                if exact:
                    #Exact target
                    for masks in _search(tree, base, start_op, lo):
                        node = _reconstruct(tree, perm, numbers, start_op, masks)
                        if node.canon not in found:
                            found[node.canon] = node.expr
                            if first_only:
                                return found
                else:
                    #Range target
                    for node in _enumerate_full(tree, perm, numbers, start_op):
                        if lo <= node.value <= hi and node.canon not in found:
                            found[node.canon] = node.expr
                            if first_only:
                                return found
    return found


def _chunk_worker(args: tuple[list[int], Fraction, Fraction, tuple[int, ...], bool]) -> dict[tuple, str]:
    """Passes tree indices to workers, distributes jobs."""
    numbers, lo, hi, tree_indices, first_only = args
    ts = get_tree_set(len(numbers))
    _SIGNS_CACHE[len(numbers)] = ts.signs
    trees = [ts.trees[i] for i in tree_indices]
    return _solve_chunk(numbers, lo, hi, trees, first_only=first_only)


def _resolve_parallel_workers(n: int, n_trees: int, first_only: bool, workers: int | None) -> int:
    """Returns the worker count to use (1: no parallelism)."""
    if first_only:
        return 1
    if multiprocessing.current_process().daemon:
        return 1
    if workers is not None:
        return max(1, min(workers, n_trees))
    if n < _PARALLEL_MIN_N:
        return 1
    return max(1, min(os.cpu_count() or 1, n_trees))


def _solutions(
    numbers: list[int],
    lo: Fraction,
    hi: Fraction,
    *,
    first_only: bool,
    workers: int | None = None,
) -> list[str]:
    """Shared by :func:`solve`, :func:`solve_range`, and :func:`is_solvable`."""
    n = len(numbers)
    if n < 1:
        raise ValueError("need at least one number")
    ts = get_tree_set(n)
    _SIGNS_CACHE[n] = ts.signs

    nw = _resolve_parallel_workers(n, len(ts.trees), first_only, workers)
    if nw == 1:
        found = _solve_chunk(numbers, lo, hi, ts.trees, first_only=first_only)
        return list(found.values())

    #Process tree shapes across workers
    chunks = [tuple(range(i, len(ts.trees), nw)) for i in range(nw)]
    tasks = [(numbers, lo, hi, idxs, first_only) for idxs in chunks if idxs]
    merged: dict[tuple, str] = {}
    with multiprocessing.Pool(processes=len(tasks)) as pool:
        for part in pool.imap_unordered(_chunk_worker, tasks):
            for canon, expr in part.items():
                merged.setdefault(canon, expr)
    return list(merged.values())


def _enumerate_full(tree: Tree, perm: tuple[int, ...], numbers: list[int], start_op: int):
    """Yield the fully-built root node for every sign assignment (used for range targets)."""
    signs = _SIGNS_CACHE[tree.n]
    s = tree.num_layers
    base = [
        _Node(Fraction(numbers[perm[i]]), str(numbers[perm[i]]), "num", ("n", numbers[perm[i]]))
        for i in range(tree.n)
    ]

    def rec(lvl: int, nodes: list[_Node], op: int):
        if lvl == s:
            yield nodes[0]
            return
        is_final = tree.sizes[lvl + 1] == 1
        mask_list = signs[op][(tree.sizes[lvl], tree.partitions[lvl])]
        for mask in mask_list:
            groups: list[list[tuple[_Node, int]]] = [[] for _ in range(tree.sizes[lvl + 1])]
            for i, node in enumerate(nodes):
                groups[tree.parents[lvl][i]].append((node, (mask >> i) & 1))
            nxt: list[_Node] = []
            bad = False
            for group in groups:
                if len(group) == 1:
                    nxt.append(group[0][0])
                    continue
                nums = [node.value for node, bit in group if not bit]
                keep = len(nums) == 1 or 0 in nums  # same rule as _keep_ones
                if any(
                    _identity_pruned(node.value, bit, op, is_final, keep_one=keep)
                    for node, bit in group
                ):
                    bad = True
                    break
                if op == 0:
                    nxt.append(_make_sum(group))
                else:
                    node = _make_prod_checked(group)
                    if node is None:
                        bad = True
                        break
                    nxt.append(node)
            if bad:
                continue
            yield from rec(lvl + 1, nxt, 1 - op)

    yield from rec(0, base, start_op)


def _make_prod_checked(children: list[tuple[_Node, int]]) -> _Node | None:
    """Product based on :func:`_make_prod`. Returns ``None`` if any denominator is zero."""
    if any(bit and n.value == 0 for n, bit in children):
        return None
    return _make_prod(children)


def solve(numbers: list[int], target: int, *, workers: int | None = None) -> list[str]:
    """Returns all distinct expressions over ``numbers`` that evaluate exactly to ``target``.

    Args:
        numbers: The input integers.
        target: The value to reach.
        workers: Number of workers for parallelization. ``None`` auto-selects, while ``1`` forces serial.

    Returns:
        Expression strings (de-duplicated).
    """
    t = Fraction(target)
    return _solutions(numbers, t, t, first_only=False, workers=workers)


def solve_range(numbers: list[int], lo: int, hi: int, *, workers: int | None = None) -> list[str]:
    """Return expressions whose value lies in ``[lo, hi]`` (inclusive).

    Args:
        numbers: The input integers.
        lo: start of the target range.
        hi: end of the target value.
        workers: Number of workers for parallelization. ``None`` auto-selects, while ``1`` forces serial.

    Returns:
        Expression strings (de-duplicated)
    """
    if lo > hi:
        raise ValueError(f"lo ({lo}) must be <= hi ({hi})")
    return _solutions(numbers, Fraction(lo), Fraction(hi), first_only=False, workers=workers)


def _valid_perm_count(tree: Tree, numbers: list[int]) -> int:
    """Counts valid permutations satisfying constraints."""
    cons = tree.constraints
    return sum(
        1
        for perm in _value_distinct_perms(numbers)
        if not cons or _satisfies_constraints(cons, perm, numbers)
    )


def _sign_mask_count(tree: Tree, signs: dict) -> int:
    """Number of valid bitmask assignments for a tree across all layers, for both addition and multiplication combined."""
    total = 0
    for start_op in (0, 1):
        combos = 1
        op = start_op
        for lvl in range(tree.num_layers):
            combos *= len(signs[op][(tree.sizes[lvl], tree.partitions[lvl])])
            op = 1 - op
        total += combos
    return total


def count_labelled_trees(numbers: list[int]) -> int:
    """Total number of labelled solution trees (number of tree, permutation pairs).

    Args:
        numbers: The input integers.

    Returns:
        The number of labelled solution trees.
    """
    n = len(numbers)
    if n < 1:
        raise ValueError("need at least one number")
    ts = get_tree_set(n)
    return sum(_valid_perm_count(tree, numbers) for tree in ts.trees)


def count_labelled_signed_trees(numbers: list[int]) -> int:
    """Total number of labelled and signed solution trees (number of tree, permutation, bitmask tuples).

    Args:
        numbers: The input integers.

    Returns:
        The number of labelled, signed solution trees.
    """
    n = len(numbers)
    if n < 1:
        raise ValueError("need at least one number")
    ts = get_tree_set(n)
    return sum(
        _valid_perm_count(tree, numbers) * _sign_mask_count(tree, ts.signs)
        for tree in ts.trees
    )


def is_solvable(numbers: list[int], target: int) -> bool:
    """Returns ``True`` if there is any expression string over ``numbers`` evaluating to ``target`` and short-circuits.

    Args:
        numbers: The input integers.
        target: The value to reach.

    Returns:
        ``True`` if at least one solution exists.
    """
    t = Fraction(target)
    return bool(_solutions(numbers, t, t, first_only=True))
