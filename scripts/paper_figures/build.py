"""Build the PAPER.typ figures into figures/*.svg.

Usage: python3 scripts/paper_figures/build.py [name ...]   (no names = all figures)
"""

from __future__ import annotations

import sys

import fig_benchmarks
import fig_frontier
import fig_humaneval
import fig_judge
import fig_method
import fig_security
import fig_training

BUILDERS = {
    "verifier": fig_method.build_verifier,
    "budget_forcing": fig_method.build_budget_forcing,
    "training": fig_training.build_training,
    "humaneval": fig_humaneval.build_humaneval,
    "opt_levels": fig_humaneval.build_opt_levels,
    "benchmarks": fig_benchmarks.build_benchmarks,
    "pareto": fig_benchmarks.build_pareto,
    "ood": fig_frontier.build_ood,
    "memorization": fig_frontier.build_memorization,
    "crash_absence": fig_security.build_crash_absence,
    "poc": fig_security.build_poc,
    "judge": fig_judge.build_judge,
}


def main(names: list[str]) -> None:
    unknown = [n for n in names if n not in BUILDERS]
    if unknown:
        sys.exit(f"unknown figure(s): {', '.join(unknown)}; choose from {', '.join(BUILDERS)}")
    for name in names or BUILDERS:
        BUILDERS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
