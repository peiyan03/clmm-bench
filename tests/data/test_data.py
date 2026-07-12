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
