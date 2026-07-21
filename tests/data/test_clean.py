"""Tests for derived Parquet cleaning."""

from pathlib import Path

import pytest

from clmm_bench.data.clean import clean_pool, clean_price_outliers
from clmm_bench.data.pools import PoolSpec, get_pool

pytest.importorskip("pandas")


def _frame(**overrides):
    import pandas as pd

    data = {
        "ts": pd.to_datetime(
            ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"],
            utc=True,
        ),
        "price_open": [1.0, 1.0, 1.0],
        "price_high": [1.01, 1.01, 1.01],
        "price_low": [0.99, 0.99, 0.99],
        "price_close": [1.0, 1.0, 1.0],
        "volume_numeraire": [100.0, 200.0, 300.0],
        "liquidity_close": [1e21, 1e21, 1e21],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def test_clean_price_outliers_leaves_clean_frame_unchanged():
    frame = _frame()

    clean, dropped, _ = clean_price_outliers(frame, get_pool("dai_usdc_001"))

    assert len(clean) == len(frame)
    assert dropped == ()


def test_clean_price_outliers_drops_high_close_outlier():
    frame = _frame(price_close=[1.0, 5.0, 1.0], price_high=[1.01, 5.0, 1.01])

    clean, dropped, _ = clean_price_outliers(frame, get_pool("dai_usdc_001"))

    assert len(clean) == 2
    assert dropped == ("2026-01-01T01:00:00Z",)
    assert clean["price_close"].max() == 1.0


def test_clean_price_outliers_drops_low_close_outlier():
    frame = _frame(price_low=[0.99, 0.1, 0.99], price_close=[1.0, 0.1, 1.0])

    clean, dropped, _ = clean_price_outliers(frame, get_pool("dai_usdc_001"))

    assert len(clean) == 2
    assert dropped == ("2026-01-01T01:00:00Z",)


def test_clean_price_outliers_defaults_to_close_price_only():
    frame = _frame(price_low=[0.99, 0.1, 0.99], price_close=[1.0, 1.0, 1.0])

    clean, dropped, _ = clean_price_outliers(frame, get_pool("dai_usdc_001"))

    assert len(clean) == 3
    assert dropped == ()


def test_clean_price_outliers_can_use_strict_ohlc_mode():
    frame = _frame(price_low=[0.99, 0.1, 0.99], price_close=[1.0, 1.0, 1.0])

    clean, dropped, _ = clean_price_outliers(
        frame,
        get_pool("dai_usdc_001"),
        price_columns=("price_open", "price_high", "price_low", "price_close"),
    )

    assert len(clean) == 2
    assert dropped == ("2026-01-01T01:00:00Z",)


def test_clean_price_outliers_requires_sanity_band():
    pool = PoolSpec(
        key="tmp",
        address="0x0",
        label="tmp",
        fee_tier=0.0,
        decimals0=18,
        decimals1=18,
    )
    with pytest.raises(ValueError):
        clean_price_outliers(_frame(), pool)


def test_clean_price_outliers_rejects_dropping_every_row():
    frame = _frame(price_close=[5.0, 5.0, 5.0], price_high=[5.0, 5.0, 5.0])

    with pytest.raises(ValueError):
        clean_price_outliers(frame, get_pool("dai_usdc_001"))


def _hourly_series(prices, swaps=None):
    """Build a contiguous hourly frame at the given closes (ETH-pool magnitudes)."""
    import pandas as pd

    n = len(prices)
    data = {
        "ts": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
        "price_open": prices,
        "price_high": [p * 1.001 for p in prices],
        "price_low": [p * 0.999 for p in prices],
        "price_close": prices,
        "volume_numeraire": [100.0] * n,
        "liquidity_close": [1e21] * n,
    }
    if swaps is not None:
        data["swap_count"] = swaps
    return pd.DataFrame(data)


def test_spike_filter_drops_in_band_low_swap_spike():
    # A close 50% above its neighbourhood, inside the wide sanity band, in a
    # low-swap hour -> the D-Q-1 case. Band rule can't see it; spike rule must.
    prices = [2000.0] * 30
    prices[15] = 3000.0
    swaps = [200] * 30
    swaps[15] = 5
    frame = _hourly_series(prices, swaps)

    clean, band_dropped, spike_dropped = clean_price_outliers(frame, get_pool("usdc_weth_005"))

    assert band_dropped == ()                       # 3000 is inside [100, 20000]
    assert len(spike_dropped) == 1
    assert clean["price_close"].max() == 2000.0
    assert len(clean) == 29


def test_spike_filter_keeps_real_move_in_busy_hour():
    # The same 50% jump, but in a high-swap hour, is a real move -> kept.
    prices = [2000.0] * 30
    prices[15] = 3000.0
    swaps = [200] * 30
    swaps[15] = 500
    frame = _hourly_series(prices, swaps)

    clean, band_dropped, spike_dropped = clean_price_outliers(frame, get_pool("usdc_weth_005"))

    assert spike_dropped == ()
    assert len(clean) == 30


def test_spike_filter_can_be_disabled():
    prices = [2000.0] * 30
    prices[15] = 3000.0
    swaps = [200] * 30
    swaps[15] = 5
    frame = _hourly_series(prices, swaps)

    clean, band_dropped, spike_dropped = clean_price_outliers(
        frame, get_pool("usdc_weth_005"), spike_threshold=None
    )

    assert spike_dropped == ()
    assert len(clean) == 30


def test_clean_pool_writes_to_clean_directory(tmp_path: Path):
    source = tmp_path / "raw"
    clean_dir = tmp_path / "clean"
    source.mkdir()
    path = source / "dai_usdc_001_hour.parquet"
    _frame(price_close=[1.0, 5.0, 1.0], price_high=[1.01, 5.0, 1.01]).to_parquet(path)

    result = clean_pool("dai_usdc_001", input_dir=source, output_dir=clean_dir)

    assert result.input_rows == 3
    assert result.output_rows == 2
    assert result.dropped_timestamps == ("2026-01-01T01:00:00Z",)
    assert result.output_path == clean_dir / "dai_usdc_001_hour.parquet"
    assert result.output_path.exists()
