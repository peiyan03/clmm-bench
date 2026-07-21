"""Freeze the Chapter 5 result figures from a saved result bundle.

Thin CLI over :mod:`clmm_bench.analysis.reporting.plots`. Reads the CSV artifacts
under a results directory (default ``experiments/results/final``) and writes
six publication figures to ``<results>/figures``. Requires the ``plot`` extra
(``pip install -e ".[plot]"``).

Run from the repository root::

    python experiments/make_figures.py
    python experiments/make_figures.py --results-dir experiments/results/final
"""

import argparse
from pathlib import Path

from clmm_bench.analysis.reporting.plots import render_all


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=Path("experiments/results/final"))
    args = parser.parse_args(argv)
    made, skipped = render_all(args.results_dir)
    print("figures written to {}".format(args.results_dir / "figures"))
    for name in made:
        print("  + {}".format(name))
    for name in skipped:
        print("  - skipped {}".format(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
