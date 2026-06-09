"""Pre-flight setup check for the CLMM-Bench Dune data pipeline.

This is the ``dune`` check behind the ``clmm-check`` umbrella command (see
:mod:`clmm_bench.check`). Run it **once after installing**, before fetching any
data. It verifies your environment and Dune API access step by step, so that if
something is wrong the cause is obvious here instead of surfacing as a cryptic
error mid-fetch.

What it checks (in order):

1. Python version (>= 3.9).
2. ``DUNE_API_KEY`` is set in the environment.
3. The data-pipeline packages are importable (``dune-client``, ``pandas``,
   ``pyarrow``) -- i.e. you installed the ``[dune]`` extra.
4. The key authenticates and the saved query is visible (a free metadata read,
   no credits).
5. *(default)* A tiny real query execution over a 1-day window through the exact
   same code path as the fetcher which proves the full fetch works.

Usage
-----
    clmm-check dune          # full check (incl. the live query)
    clmm-check dune --quick  # skip the live execution (steps 1-4)
    clmm-check --quick       # same: a leading flag targets the dune check
    # equivalently: python -m clmm_bench.data_clients.dune_client.check [--quick]

Exit code is 0 only if every check passed -- so it is safe to gate a fetch on it
(``clmm-check && clmm-fetch``). A non-zero exit means there is something to fix,
printed inline.
"""

import argparse
import os
import sys
from datetime import date

from ..pools import get_pool

# A small, definitely-populated historical window for the live execution test.
# Kept tiny so the check is fast and (on the free engine) costs no credits.
LIVE_TEST_START = date(2024, 1, 1)
LIVE_TEST_END = date(2024, 1, 2)
# Columns the engine relies on; a successful fetch must return at least these.
EXPECTED_COLUMNS = {"ts", "price_close", "volume_usdc", "liquidity_close"}


def _line(step: int, total: int, label: str, ok: bool, detail: str) -> None:
    """Print one aligned ``[n/total] label .... OK|FAIL (detail)`` result row."""
    status = "OK  " if ok else "FAIL"
    dots = "." * max(3, 28 - len(label))
    print(f"[{step}/{total}] {label} {dots} {status}  {detail}")


def check_python() -> tuple[bool, str]:
    v = sys.version_info
    ok = v >= (3, 9)
    detail = f"{v.major}.{v.minor}.{v.micro}" + ("" if ok else " (need >= 3.9)")
    return ok, detail


def check_api_key() -> tuple[bool, str]:
    key = os.environ.get("DUNE_API_KEY")
    if not key:
        return False, "not set -- run: export DUNE_API_KEY=...  (dune.com -> Settings -> API)"
    masked = f"set, ...{key[-4:]}" if len(key) >= 4 else "set"
    return True, masked


def check_packages() -> tuple[bool, str]:
    missing = []
    for module, dist in (("dune_client", "dune-client"), ("pandas", "pandas"),
                         ("pyarrow", "pyarrow"), ("requests", "requests")):
        try:
            __import__(module)
        except ImportError:
            missing.append(dist)
    if missing:
        return False, f"missing {', '.join(missing)} -- run: pip install -e \".[dune]\""
    return True, "dune-client, pandas, pyarrow, requests"


def check_auth(query_id: int) -> tuple[bool, str]:
    """Free metadata read: confirms the key works and the query is reachable."""
    import requests

    key = os.environ.get("DUNE_API_KEY", "")
    url = f"https://api.dune.com/api/v1/query/{query_id}"
    try:
        r = requests.get(url, headers={"X-Dune-API-Key": key}, timeout=30)
    except requests.RequestException as exc:
        return False, f"could not reach Dune: {exc}"

    if r.status_code == 200:
        return True, f"query {query_id} visible"
    if r.status_code in (401, 403):
        return False, f"{r.status_code} -- key rejected (check DUNE_API_KEY is valid)"
    if r.status_code == 404:
        return False, f"404 -- query {query_id} not visible to this key"
    return False, f"{r.status_code}: {r.text[:160]}"


def check_live(query_id: int) -> tuple[bool, str]:
    """Execute a tiny real query through the same path the fetcher uses."""
    try:
        from dune_client.client import DuneClient

        from .fetch import fetch_chunk
    except ImportError as exc:
        return False, f"could not import fetch path: {exc}"

    address = get_pool("usdc_weth_005").address
    client = DuneClient(os.environ["DUNE_API_KEY"])
    try:
        df = fetch_chunk(client, query_id, address, LIVE_TEST_START, LIVE_TEST_END,
                         "hour", "free")
    except Exception as exc:  # surface the real reason rather than a traceback
        return False, f"execution failed: {type(exc).__name__}: {exc}"

    if df is None or len(df) == 0:
        return False, "query ran but returned 0 rows for the test window"
    missing = EXPECTED_COLUMNS.difference(df.columns)
    if missing:
        return False, f"rows returned but missing columns: {', '.join(sorted(missing))}"
    return True, f"{len(df)} rows, expected columns present"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="skip the live query execution (run steps 1-4 only)")
    parser.add_argument("--query-id", type=int, default=7655686,
                        help="Dune query id to verify (default: %(default)s)")
    args = parser.parse_args(argv)

    total = 4 if args.quick else 5
    print("CLMM-Bench setup check")
    print("======================")

    # Steps 1-3 are local; run them all so the user sees every problem at once.
    results = [
        ("Python version", check_python()),
        ("DUNE_API_KEY", check_api_key()),
        ("Required packages", check_packages()),
    ]
    for i, (label, (ok, detail)) in enumerate(results, start=1):
        _line(i, total, label, ok, detail)
    all_ok = all(ok for _, (ok, _) in results)

    # Steps 4-5 need the local checks to have passed (key + packages).
    if all_ok:
        ok, detail = check_auth(args.query_id)
        _line(4, total, "Dune API key + query", ok, detail)
        all_ok = all_ok and ok
        if not args.quick and ok:
            ok, detail = check_live(args.query_id)
            _line(5, total, "Live query execution", ok, detail)
            all_ok = all_ok and ok
        elif not args.quick:
            _line(5, total, "Live query execution", False, "skipped (fix the check above first)")
            all_ok = False
    else:
        skipped = "skipped (fix the local checks above first)"
        _line(4, total, "Dune API key + query", False, skipped)
        if not args.quick:
            _line(5, total, "Live query execution", False, skipped)

    print()
    if all_ok:
        nxt = "clmm-fetch" if not args.quick else \
            "clmm-check dune (without --quick) to test a live fetch"
        print(f"All checks passed -- you're ready to run {nxt}")
        return 0
    print("Some checks failed -- fix the items marked FAIL above, then re-run.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
