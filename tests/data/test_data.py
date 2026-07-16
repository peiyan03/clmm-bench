"""Tests for market-data sources."""
import tempfile
from pathlib import Path

from clmm_bench import HistoricalParquetSource


def _write_parquet(path: Path, **overrides) -> None:
    """Write a minimal valid historical-data fixture."""
    import pandas as pd

    data = {
        "ts": ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
        "price_close": [2_000.0, 2_100.0],
        "volume_usdc": [1_000_000.0, 1_500_000.0],
        "liquidity_close": [5e15, 6e15],
    }
    data.update(overrides)
    pd.DataFrame(data).to_parquet(path)


def test_historical_source_replays_and_scales_liquidity():
    """A valid Parquet file should map cleanly to chronological market states."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(path)

        states = list(HistoricalParquetSource(str(path)))

    assert [state.price for state in states] == [2_000.0, 2_100.0]
    assert [state.volume for state in states] == [1_000_000.0, 1_500_000.0]
    assert states[0].active_liquidity == 5_000.0


def test_historical_source_filters_start_inclusive_end_exclusive():
    """Replay windows should use the documented ``start <= ts < end`` rule."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(path)

        states = list(
            HistoricalParquetSource(
                str(path),
                start="2026-01-01T01:00:00Z",
                end="2026-01-01T02:00:00Z",
            )
        )

    assert [state.price for state in states] == [2_100.0]


def test_historical_source_hourly_reindex_inserts_quiet_hours():
    """Quiet hours should keep price/liquidity and carry zero volume."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(
            path,
            ts=["2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z"],
            price_close=[2_000.0, 2_100.0],
            volume_usdc=[1_000_000.0, 1_500_000.0],
            liquidity_close=[5e15, 6e15],
        )

        states = list(HistoricalParquetSource(str(path), reindex="hour"))

    assert [state.price for state in states] == [2_000.0, 2_000.0, 2_100.0]
    assert [state.volume for state in states] == [1_000_000.0, 0.0, 1_500_000.0]
    assert [state.active_liquidity for state in states] == [5_000.0, 5_000.0, 6_000.0]


def test_historical_source_reindexes_before_window_filtering():
    """A quiet fold start should inherit the last known pre-window price."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(
            path,
            ts=["2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z"],
            price_close=[2_000.0, 2_100.0],
            volume_usdc=[1_000_000.0, 1_500_000.0],
            liquidity_close=[5e15, 6e15],
        )

        states = list(
            HistoricalParquetSource(
                str(path),
                start="2026-01-01T01:00:00Z",
                end="2026-01-01T03:00:00Z",
                reindex="hour",
            )
        )

    assert [state.price for state in states] == [2_000.0, 2_100.0]
    assert [state.volume for state in states] == [0.0, 1_500_000.0]


def test_historical_source_reads_generalised_volume_column():
    """Multi-pool Parquet names the volume column ``volume_numeraire``."""
    import pandas as pd

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(path)
        # Rename to the generalised schema (Dune query 7981577), as written for
        # every pool other than the legacy USDC/WETH 0.05% pull.
        frame = pd.read_parquet(path).rename(columns={"volume_usdc": "volume_numeraire"})
        frame.to_parquet(path)

        states = list(HistoricalParquetSource(str(path)))

    assert [state.volume for state in states] == [1_000_000.0, 1_500_000.0]


def test_historical_source_still_reads_legacy_volume_column():
    """The pre-generalisation ``volume_usdc`` Parquet must keep replaying.

    The 3-year USDC/WETH 0.05% dataset was fetched with the old query (7655686),
    which named this column ``volume_usdc``. The two queries agree bit-for-bit on
    that pool, so the old file stays valid and must not need a re-fetch.
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(path)  # writes volume_usdc

        states = list(HistoricalParquetSource(str(path)))

    assert [state.volume for state in states] == [1_000_000.0, 1_500_000.0]


def test_historical_source_prefers_numeraire_over_legacy_volume():
    """If both columns exist, the generalised one wins (documented priority)."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(path, volume_numeraire=[7.0, 8.0])  # alongside volume_usdc

        states = list(HistoricalParquetSource(str(path)))

    assert [state.volume for state in states] == [7.0, 8.0]


def test_historical_source_reports_missing_columns_clearly():
    """Schema errors should name both missing and available columns."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bars.parquet"
        _write_parquet(path, volume_usdc=None)

        import pandas as pd

        frame = pd.read_parquet(path).drop(columns=["volume_usdc"])
        frame.to_parquet(path)

        try:
            list(HistoricalParquetSource(str(path), price_field="mid_price"))
        except ValueError as exc:
            message = str(exc)
            assert "mid_price" in message
            assert "volume_usdc" in message
            assert "price_close" in message
            return

    raise AssertionError("expected ValueError for missing historical-data columns")
