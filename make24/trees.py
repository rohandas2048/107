"""Generates solution-tree shapes (cached by ''n'').

We represent solutions as layered trees. Each node is a *sum* or a *product* of 
its children, where layers alternate between the two types. Subtraction/division 
are encompassed by bit flips at each node (denoting the negative or reciprocal). 
This approach (and the imposing of the alternating pattern) enforce 
de-duplication of trees equivalent by associativity or commutativity.

The set of trees and valid sign masks only depend on ``n``, so we generate once 
per n and cache to ``_tree_cache/trees_{n}.json``. 
We also cache patterns to prune when the input has duplicate numbers.
The solver (:mod:`make24.tree_solver`) loads them and supplies the numbers.

Encoding
--------
For each layer of a tree, we store a tuple of bitmasks ``partitions = (z_0, ..., z_{s-1})``.
Layer 0 has ``n`` nodes (the leaves, corresponding to the input numbers). Within 
layer ``i``, the bits of ``z_i`` denote sibling groups.
Each group combines to one node in layer ``i+1`` by addition or multiplication.
The final layer ``s`` has one node, which should evaluate to the target.
"""

from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Tree", "TreeSet", "get_tree_set", "build_cache"]
_CACHE_DIR = Path(__file__).parent / "_tree_cache"

#largest supported n
MAX_N = 8

def _popcount(z: int) -> int:
    return bin(z).count("1")

def _sizes(n: int, partitions: tuple[int, ...]) -> tuple[int, ...]:
    """Layer sizes (includes initial layer and root)."""
    sizes = [n]
    for z in partitions:
        sizes.append(_popcount(z) + 1)
    return tuple(sizes)


def _parents(partitions: tuple[int, ...], sizes: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """``parents[i][j]`` is the index in layer ``i+1`` that node ``j`` of layer ``i`` feeds into."""
    parents: list[tuple[int, ...]] = []
    for i, z in enumerate(partitions):
        row = [0] * sizes[i]
        for j in range(1, sizes[i]):
            row[j] = row[j - 1] + ((z >> (j - 1)) & 1)
        parents.append(tuple(row))
    return tuple(parents)


@dataclass(frozen=True)
class Tree:
    """A tree shape including constraints, excluding signs (negatives/reciprocals).

    Attributes:
        partitions: bitmasks per layer ``(z_0, ..., z_{s-1})``.
        sizes: node counts per layer, length ``s + 1`` (``sizes[0] == n``, ``sizes[s] == 1``).
        parents: ``parents[i][j]`` is the layer-``i+1`` index that layer-``i`` node ``j`` feeds into.
        constraints, for each pair of structurally identical sibling subtrees
        (e.g. adjacent leaves in a group),
            the two leaf intervals ``(a_lo, a_hi, b_lo, b_hi)`` with``max(a) <= max(b)``
            in valid assignments. This prunes redundant computations.
    """

    partitions: tuple[int, ...]
    sizes: tuple[int, ...]
    parents: tuple[tuple[int, ...], ...]
    constraints: tuple[tuple[int, int, int, int], ...]

    @property
    def n(self) -> int:
        return self.sizes[0]

    @property
    def num_layers(self) -> int:
        """Number of partition layers ``s`` (excluding the root layer)."""
        return len(self.partitions)


@dataclass(frozen=True)
class TreeSet:
    """All canonical trees for a given ``n`` plus the legal sign masks.

    Attributes:
        n: Number of leaves.
        trees: the pruned list of tree shapes
        signs: ``signs[op][(size, z)]``, the legal bitmasks for a layer with
            ``size`` nodes that are partitioned by ``z``. Operation ``op == 0`` is additive and ``op == 1`` is multiplicative.
    """

    n: int
    trees: tuple[Tree, ...]
    signs: dict[int, dict[tuple[int, int], tuple[int, ...]]]

# 
#Tree enumeration (port of findTrees)
# 

def _find_trees(n: int) -> list[tuple[int, ...]]:
    """Finds the candidate tree shapes as discussed before."""
    out: list[tuple[int, ...]] = []
    stack: list[int] = []

    def rec(cur_size: int, cur_info: list[int]) -> None:
        if cur_size == 1:
            out.append(tuple(stack))
            return
        for z in range((1 << (cur_size - 1)) - 1): #must make progress
            next_info = [0] * (1 + _popcount(z))
            next_info[0] = 1
            ok = True
            prev_bt = -1
            cur = 0
            for i in range(1, cur_size):
                bt = (z >> (i - 1)) & 1
                #Sorting conventions: larger trees to the left
                if bt == 0 and cur_info[i - 1] < cur_info[i]:
                    ok = False
                    break
                #"Stays in action": a node that's formed by combination 
                #must be involved in a combination for the next layer.
                if cur_info[i - 1] > 1 and bt == 1 and (i == 1 or prev_bt == 1):
                    ok = False
                    break
                cur += bt
                next_info[cur] += 1
                prev_bt = bt
            if not ok:
                continue
            if cur_info[cur_size - 1] > 1 and prev_bt == 1:
                continue
            stack.append(z)
            rec(1 + _popcount(z), next_info)
            stack.pop()

    rec(n, [0] * n)
    return out


# 
#De-duplication + equal-sibling constraints (port of treePruning)
#

def _prune(n: int, raw: list[tuple[int, ...]]) -> list[Tree]:
    """Drop orderings of identical sibling subtrees, force ordering."""
    kept: list[Tree] = []
    for partitions in raw:
        s = len(partitions)
        sizes = _sizes(n, partitions)
        parents = _parents(partitions, sizes)

        #sorts[i][j]: rank of layer-i node j among nodes with same child signature
        sorts: list[list[int]] = [[0] * n]
        equal_pairs: set[tuple[int, int, int]] = set()
        ok = True
        for i in range(1, s):
            prev_size = sizes[i - 1]
            count = sizes[i]
            tmp: list[tuple[tuple[int, int], int]] = []
            idx = 0
            for j in range(count):
                degree = 0
                cc = 0  #base-8 concat of children's sort ranks
                while idx < prev_size and parents[i - 1][idx] == j:
                    degree += 1
                    cc = (cc << 3) + sorts[i - 1][idx]
                    idx += 1
                tmp.append(((degree, cc), j))
            tmp.sort()
            row = [0] * count
            cur = 0
            row[tmp[0][1]] = 0
            for k in range(1, count):
                if tmp[k][0] == tmp[k - 1][0]:
                    if parents[i][tmp[k - 1][1]] == parents[i][tmp[k][1]]:
                        equal_pairs.add((i, tmp[k - 1][1], tmp[k][1]))
                else:
                    cur += 1
                row[tmp[k][1]] = cur
            sorts.append(row)

        #within a parent, ranks are non-increasing from left to right.
        for i in range(1, s):
            for j in range(1, sizes[i]):
                if parents[i][j - 1] == parents[i][j] and sorts[i][j - 1] < sorts[i][j]:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue

        #Layer 0: nodes with same parent are interchangeable -> can force order.
        for j in range(1, n):
            if parents[0][j - 1] == parents[0][j]:
                equal_pairs.add((0, j - 1, j))

        constraints = _build_constraints(n, partitions, sizes, parents, equal_pairs)
        kept.append(
            Tree(
                partitions=partitions,
                sizes=sizes,
                parents=parents,
                constraints=constraints,
            )
        )
    return kept


def _build_constraints(
    n: int,
    partitions: tuple[int, ...],
    sizes: tuple[int, ...],
    parents: tuple[tuple[int, ...], ...],
    equal_pairs: set[tuple[int, int, int]],
) -> tuple[tuple[int, int, int, int], ...]:
    """Translate sibling pairs into constraints."""
    if not equal_pairs:
        return ()
    s = len(partitions)
    #ancestors[i][leaf]: node on layer i that leaf descends into.
    ancestors: list[list[int]] = [list(range(n))]
    for i in range(1, s):
        ancestors.append([parents[i - 1][ancestors[i - 1][leaf]] for leaf in range(n)])

    #first_descendant[i][j]: first leaf index under layer-i node j
    first_descendant: list[list[int]] = []
    for i in range(s):
        size = sizes[i]
        fd = [0] * (size + 1)
        fd[size] = n
        if i == 0:
            for j in range(size):
                fd[j] = j
        else:
            idx = 0
            for j in range(size):
                fd[j] = idx
                while idx < n and ancestors[i][idx] == j:
                    idx += 1
        first_descendant.append(fd)

    cnstr: list[tuple[int, int, int, int]] = []
    for lvl, a, b in sorted(equal_pairs):
        assert a + 1 == b
        fd = first_descendant[lvl]
        cnstr.append((fd[a], fd[b] - 1, fd[b], fd[b + 1] - 1))
    return tuple(cnstr)

#
#Sign tables (port of treeBinarySetup)
#

def _build_signs(n: int) -> dict[int, dict[tuple[int, int], tuple[int, ...]]]:
    """Sign bitmasks per (layer size, partition). Additive and multiplicative tables differ.

    Set bits flip the operation for a node via negation or reciprocation.

    Multiplication: each group has at least one unset bit, no other restrictions.
    Addition: the first element of every group is forced positive.
    The solver takes absolute values of sums (see the README for why).
    """
    add_table: dict[tuple[int, int], tuple[int, ...]] = {}
    mul_table: dict[tuple[int, int], tuple[int, ...]] = {}
    for size in range(2, n + 1):
        for z in range((1 << (size - 1)) - 1):
            adds: list[int] = []
            muls: list[int] = []
            for x in range(1 << size):
                mul_good = True
                lead_positive = True  #for addition
                has_unset = False  #for multiplication
                for j in range(size):
                    group_start = j == 0 or ((z >> (j - 1)) & 1)
                    bit = (x >> j) & 1
                    if group_start:
                        if j > 0 and not has_unset:
                            mul_good = False
                        has_unset = False
                        if bit:
                            lead_positive = False
                    if not bit:
                        has_unset = True
                if not has_unset:  #no numerator
                    mul_good = False
                if mul_good:
                    muls.append(x)
                if lead_positive:
                    adds.append(x)
            add_table[(size, z)] = tuple(adds)
            mul_table[(size, z)] = tuple(muls)
    return {0: add_table, 1: mul_table}


# 
#Public API and caching
# 

def _generate(n: int) -> TreeSet:
    trees = tuple(_prune(n, _find_trees(n)))
    signs = _build_signs(n)
    return TreeSet(n=n, trees=trees, signs=signs)


def _cache_path(n: int) -> Path:
    return _CACHE_DIR / f"trees_{n}.json"


def _to_json(ts: TreeSet) -> dict:
    return {
        "n": ts.n,
        "trees": [
            {"partitions": list(t.partitions), "constraints": [list(c) for c in t.constraints]}
            for t in ts.trees
        ],
        "signs": {
            str(op): {f"{size},{z}": list(masks) for (size, z), masks in table.items()}
            for op, table in ts.signs.items()
        },
    }


def _from_json(data: dict) -> TreeSet:
    n = data["n"]
    trees: list[Tree] = []
    for entry in data["trees"]:
        partitions = tuple(entry["partitions"])
        sizes = _sizes(n, partitions)
        parents = _parents(partitions, sizes)
        constraints = tuple(tuple(c) for c in entry["constraints"])
        trees.append(Tree(partitions, sizes, parents, constraints))
    signs: dict[int, dict[tuple[int, int], tuple[int, ...]]] = {}
    for op_str, table in data["signs"].items():
        parsed: dict[tuple[int, int], tuple[int, ...]] = {}
        for key, masks in table.items():
            size_str, z_str = key.split(",")
            parsed[(int(size_str), int(z_str))] = tuple(masks)
        signs[int(op_str)] = parsed
    return TreeSet(n=n, trees=tuple(trees), signs=signs)


def build_cache(n: int) -> TreeSet:
    """Generates the set of trees for ``n`` and writes to cache."""
    ts = _generate(n)
    _CACHE_DIR.mkdir(exist_ok=True)
    _cache_path(n).write_text(json.dumps(_to_json(ts)))
    return ts


_MEMO: dict[int, TreeSet] = {}


def get_tree_set(n: int) -> TreeSet:
    """Returns the tree set for ``n`` (or builds if needed).

    Args:
        n: number of leaves

    Returns:
        the :class:`TreeSet` for ``n``.

    Raises:
        ValueError: if ``n`` is out of range.
    """
    if n < 1 or n > MAX_N:
        raise ValueError(f"n must be in 1..{MAX_N}, got {n}")
    if n in _MEMO:
        return _MEMO[n]
    path = _cache_path(n)
    if path.exists():
        ts = _from_json(json.loads(path.read_text()))
    else:
        ts = build_cache(n)
    _MEMO[n] = ts
    return ts


if __name__ == "__main__":
    #prebuild the cache for valid range of n
    for _n in range(1, MAX_N + 1):
        _ts = build_cache(_n)
        print(f"n={_n}: {len(_ts.trees)} canonical trees")
