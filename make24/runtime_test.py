"""Runtime check for the solver. Prints runtime and number of solutions for an instance with ``n`` unique inputs.

Usage::
    python3 -m make24.runtime_test $n
"""

from __future__ import annotations
import argparse
import time
from make24.solver import count_labelled_signed_trees, count_labelled_trees, solve
from make24.trees import MAX_N

#Arbitrary test cases.
CASES: dict[int, tuple[list[int], int]] = {
    1: ([7], 7),
    2: ([3, 8], 11),
    3: ([2, 5, 9], 23),
    4: ([3, 7, 8, 2], 24),
    5: ([3, 7, 8, 2, 5], 107),
    6: ([3, 7, 8, 2, 5, 9], 239),
    7: ([3, 7, 8, 2, 5, 9, 4], 1434),
    8: ([3, 7, 8, 2, 5, 9, 4, 6], 5132),
}


def run_case(n: int) -> None:
    """Solves the test case for ``n`` and prints the runtime and number of solutions."""
    if n not in CASES:
        raise ValueError(f"no test case for n={n}; valid n are 1..{MAX_N}")
    numbers, target = CASES[n]
    labelled = count_labelled_trees(numbers)
    labelled_signed = count_labelled_signed_trees(numbers)
    start = time.perf_counter()
    solutions = solve(numbers, target)
    elapsed = time.perf_counter() - start
    print(
        f"n={n}  numbers={numbers}  target={target}  "
        f"labelled_trees={labelled}  labelled_signed_trees={labelled_signed}  "
        f"solutions={len(solutions)}  runtime={elapsed:.3f}s"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tests the make24 solver runtime.")
    parser.add_argument(
        "n",
        type=int,
        nargs="?",
        help=f"number of inputs (1..{MAX_N}); default is to run every valid n",
    )
    args = parser.parse_args(argv)

    if args.n is None:
        for n in range(1, MAX_N + 1):
            run_case(n)
    else:
        if not 1 <= args.n <= MAX_N:
            parser.error(f"n must be between 1 and {MAX_N}")
        run_case(args.n)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())