"""Umbrella pre-flight / audit command for CLMM-Bench (``clmm-check``).

The single entry point for verifying fetched data before you rely on it. This
module only *registers and dispatches* focused checks, each living next to the
code it checks; ``clmm-check -h`` lists the registered checks. A leading flag with
no check name targets the default check, so ``clmm-check --quick`` still works.

Registered checks: ``dune`` (fetch pre-flight) and ``data`` (Parquet integrity
audit) -- both data-layer, which is why this dispatcher lives here.

Exit codes::

    0   every check that ran passed
    1   a check ran and failed
    2   a requested check is planned-but-unavailable, or unknown

Exit is 0 only when everything passed, so ``clmm-check && clmm-fetch`` is safe.
See ``clients/README.md`` for the full checklist.

Extension point: a ``config`` check to validate run / strategy configs. The registry
already supports planned checks -- add a ``Check(..., available=False)`` entry and
wire a runner; none is registered today.
"""

import sys
from collections import namedtuple

# A registered check. ``runner`` takes the remaining argv and returns an exit
# code; it is ``None`` for checks that are planned but not implemented yet.
Check = namedtuple("Check", "name summary available runner")

# The check we fall back to when ``clmm-check`` is called with a leading flag
# and no explicit check name (preserves the original single-command behaviour).
DEFAULT_CHECK = "dune"


def _dune_runner(argv):
    # Lazy import: only pull in the Dune/pandas-touching module when actually
    # running this check.
    from .clients.dune.check import main as dune_main

    return dune_main(argv)


def _data_runner(argv):
    from .audit import main as data_main

    return data_main(argv)


_REGISTRY = {
    "dune": Check(
        "dune",
        "Dune data-client preflight (env, key, deps, live fetch)",
        True,
        _dune_runner,
    ),
    "data": Check(
        "data",
        "integrity audit of fetched Parquet (prices, gaps, dupes, OHLC, nulls)",
        True,
        _data_runner,
    ),
}


def _print_help() -> None:
    print("clmm-check -- CLMM-Bench pre-flight / audit dispatcher\n")
    print("Usage:")
    print("  clmm-check                run every available check")
    print("  clmm-check <name> [opts]  run one check (opts are forwarded to it)\n")
    print("Checks:")
    for c in _REGISTRY.values():
        tag = "" if c.available else "   (planned)"
        print(f"  {c.name:<8} {c.summary}{tag}")
    print("\nExit code is 0 only if every check that ran passed.")


def _dispatch(name: str, rest) -> int:
    """Run a single named check. Assumes ``name`` is in the registry."""
    check = _REGISTRY[name]
    if not check.available:
        print(f"clmm-check {name}: {check.summary}")
        print("  planned -- not implemented yet, nothing to run.")
        return 2
    return check.runner(rest)


def _run_all() -> int:
    """Run every available check with default options; report planned ones."""
    available = [c for c in _REGISTRY.values() if c.available]
    planned = [c for c in _REGISTRY.values() if not c.available]

    print("CLMM-Bench :: running all available checks")
    print("=" * 42)

    overall = 0
    for i, check in enumerate(available):
        if i:
            print()
        print(f"--- {check.name}: {check.summary} ---")
        overall = overall or check.runner([])

    if planned:
        print("\nPlanned checks (not yet available):")
        for c in planned:
            print(f"  - {c.name}: {c.summary}")

    return overall


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # No args: run every available check with defaults.
    if not argv:
        return _run_all()

    first = argv[0]

    if first in ("-h", "--help"):
        _print_help()
        return 0

    # A leading flag (e.g. `clmm-check --quick`) targets the default check,
    # preserving the original single-command behaviour.
    if first.startswith("-"):
        return _dispatch(DEFAULT_CHECK, argv)

    # Otherwise the first token selects a check; the rest is forwarded to it.
    if first in _REGISTRY:
        return _dispatch(first, argv[1:])

    print(f"clmm-check: unknown check '{first}'\n")
    _print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
