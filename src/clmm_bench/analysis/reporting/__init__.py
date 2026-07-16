"""Reporting layer: present evaluation output as dissertation-ready results.

* :func:`comparison_table` -- Markdown/plain-text tables (standard library, implemented).
* Reserved (not yet implemented): plots (matplotlib) in ``reporting.plots`` behind
  the optional ``[plot]`` extra -- so importing tables needs no third-party dependency.

Kept separate from :mod:`clmm_bench.analysis.evaluation` so that *computing* results and
*presenting* them stay decoupled.
"""

from .tables import comparison_table

__all__ = ["comparison_table"]
