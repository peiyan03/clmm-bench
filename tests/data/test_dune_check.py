"""Regression tests for the ``clmm-check dune`` pre-flight (offline, mocked).

These lock three bugs that the live check silently carried after the multi-pool
generalisation, none of which the existing suite covered:

* the ``--query-id`` default drifted from the fetcher's ``DEFAULT_QUERY_ID``;
* ``EXPECTED_COLUMNS`` pinned the legacy ``volume_usdc`` column;
* ``check_live`` passed a ``str`` address where ``fetch_chunk`` needs a ``PoolSpec``
  (an ``AttributeError`` that made step 5 always fail).
"""

from clmm_bench.data.clients.dune import check as dune_check
from clmm_bench.data.clients.dune import fetch
from clmm_bench.data.historical import HistoricalParquetSource
from clmm_bench.data.pools import PoolSpec


def test_query_id_default_matches_fetcher(monkeypatch):
    """The checker must verify the same query the fetcher actually runs."""
    seen = {}
    monkeypatch.setattr(dune_check, "check_api_key", lambda: (True, "test"))
    monkeypatch.setattr(dune_check, "check_packages", lambda: (True, "test"))

    def fake_auth(query_id):
        seen["query_id"] = query_id
        return False, "stop before the live step"

    monkeypatch.setattr(dune_check, "check_auth", fake_auth)

    dune_check.main(["--quick"])  # --quick skips the live step, auth still runs

    assert seen["query_id"] == fetch.DEFAULT_QUERY_ID


def test_expected_columns_are_volume_agnostic():
    """EXPECTED_COLUMNS must not pin a volume column; synonyms handle that."""
    assert {"ts", "price_close", "liquidity_close"} <= dune_check.EXPECTED_COLUMNS
    assert not any(col.startswith("volume") for col in dune_check.EXPECTED_COLUMNS)
    # The generalised query emits volume_numeraire; it must be an accepted synonym.
    assert "volume_numeraire" in HistoricalParquetSource.VOLUME_FIELDS


def test_check_live_passes_poolspec_and_accepts_volume_numeraire(monkeypatch):
    """check_live must hand fetch_chunk a PoolSpec and accept volume_numeraire."""
    import pandas as pd
    import dune_client.client as dune_client_module

    monkeypatch.setenv("DUNE_API_KEY", "test-key")
    monkeypatch.setattr(dune_client_module, "DuneClient", lambda *a, **k: object())

    captured = {}

    def fake_fetch_chunk(client, query_id, pool, cs, ce, gran, perf, ping_frequency=5):
        captured["pool"] = pool
        return pd.DataFrame({
            "ts": [1],
            "price_close": [2000.0],
            "liquidity_close": [1.0],
            "volume_numeraire": [100.0],  # new-query column, NOT the legacy volume_usdc
        })

    monkeypatch.setattr(fetch, "fetch_chunk", fake_fetch_chunk)

    ok, detail = dune_check.check_live(fetch.DEFAULT_QUERY_ID)

    assert ok, detail
    assert isinstance(captured["pool"], PoolSpec)  # a spec, not a bare str address
