"""Evaluation layer (reserved -- not yet implemented).

Home for cross-strategy *evaluation* that sits above the raw per-run metrics:

* market-regime segmentation (bull / bear / chop windows),
* the multi-strategy comparison harness (run the taxonomy under common data and
  assumptions, then tabulate the metric panel side by side),
* sensitivity analyses -- including the bar-granularity / fee-eligibility check
  flagged for the methodology (see decision D-006).

No code yet; this package only reserves the home so that work has an obvious
place to land without reshaping the pipeline.
"""
