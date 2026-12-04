"""Command-line interface for make24.

Wires the subcommands (``solve``, ``generate``, ``verify``, ``hard``) to the library
functions using :mod:`argparse` (no external dependencies).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from make24 import __version__, generator, hard_mode, solver, verifier

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="make24",
        description="Generate, solve, and verify 24 Game-style arithmetic puzzles.",
    )
    parser.add_argument("--version", action="version", version=f"make24 {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_solve = sub.add_parser("solve", help="Solve a set of numbers for a target.")
    p_solve.add_argument("numbers", type=int, nargs="+", help="The numbers to combine.")
    p_solve.add_argument("--target", type=int, default=24, help="Target value (default 24).")
    p_solve.set_defaults(func=_cmd_solve)

    p_gen = sub.add_parser("generate", help="Generate a random solvable instance.")
    p_gen.add_argument("--nums", type=int, default=4, help="How many numbers (default 4).")
    p_gen.add_argument("--target", type=int, default=24, help="Target value (default 24).")
    p_gen.add_argument(
        "--target-range",
        type=int,
        nargs=2,
        metavar=("LO", "HI"),
        help="Sample a random target in [LO, HI] instead of a fixed --target.",
    )
    p_gen.add_argument("--lo", type=int, default=1, help="Lowest number (default 1).")
    p_gen.add_argument("--hi", type=int, default=13, help="Highest number (default 13).")
    p_gen.set_defaults(func=_cmd_generate)

    p_verify = sub.add_parser("verify", help="Verify a submitted expression.")
    p_verify.add_argument("expr", help="The arithmetic expression to verify.")
    p_verify.add_argument("numbers", type=int, nargs="+", help="The numbers that must be used.")
    p_verify.add_argument("--target", type=int, default=24, help="Target value (default 24).")
    p_verify.set_defaults(func=_cmd_verify)

    p_hard = sub.add_parser("hard", help="Generate many instances; show the hardest.")
    p_hard.add_argument("--sets", type=int, default=100, help="Instances to generate (default 100).")
    p_hard.add_argument("--nums", type=int, default=6, help="How many numbers (default 6).")
    p_hard.add_argument("--target", type=int, default=24, help="Target value (default 24).")
    p_hard.add_argument(
        "--target-range",
        type=int,
        nargs=2,
        metavar=("LO", "HI"),
        help="Sample a random target per instance in [LO, HI].",
    )
    p_hard.add_argument("--lo", type=int, default=1, help="Lowest number (default 1).")
    p_hard.add_argument("--hi", type=int, default=13, help="Highest number (default 13).")
    p_hard.add_argument("--workers", type=int, default=None, help="Worker count (default cpu_count).")
    p_hard.set_defaults(func=_cmd_hard)

    return parser


def _cmd_solve(args: argparse.Namespace) -> int:
    solutions = solver.solve(args.numbers, args.target)
    if not solutions:
        print(f"No solution for {sorted(args.numbers)} targeting {args.target}.")
        return 1
    print(f"{len(solutions)} solution(s) for {sorted(args.numbers)} targeting {args.target}:")
    for expr in solutions:
        print(f"  {expr}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    if args.target_range is not None:
        t_lo, t_hi = args.target_range
    else:
        t_lo = t_hi = args.target
    numbers, target, solutions = generator.generate(
        n=args.nums, target_lo=t_lo, target_hi=t_hi, lo=args.lo, hi=args.hi
    )
    print(f"Numbers: {numbers}  Target: {target}")
    print(f"{len(solutions)} solution(s):")
    for expr in solutions:
        print(f"  {expr}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    result = verifier.verify(args.expr, args.numbers, args.target)
    if result.valid:
        print(f"VALID: {args.expr} = {result.value}")
        return 0
    print(f"INVALID: {result.error}")
    return 1


def _cmd_hard(args: argparse.Namespace) -> int:
    if args.target_range is not None:
        lo, hi = args.target_range
        result = hard_mode.find_hardest_multi_target(
            n_instances=args.sets, n=args.nums, target_lo=lo, target_hi=hi,
            lo=args.lo, hi=args.hi, workers=args.workers,
        )
    else:
        result = hard_mode.find_hardest(
            n_instances=args.sets, n=args.nums, target=args.target,
            lo=args.lo, hi=args.hi, workers=args.workers,
        )
    print(
        f"Hardest of {result.n_states} states ({result.n_solvable} solvable): "
        f"{result.numbers}  Target: {result.target}"
    )
    print(f"Difficulty: {result.score:.3f}")
    print(f"{len(result.solutions)} solution(s):")
    for expr in result.solutions:
        print(f"  {expr}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
