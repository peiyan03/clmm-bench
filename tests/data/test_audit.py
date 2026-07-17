"""Tests for the Parquet integrity audit (``clmm-check data``).

The audit's reason to exist is the failure that produces *plausible* data: a wrong
``decimals0``/``decimals1`` or ``invert_price`` scales every price by a power of
ten and raises nothing. The sanity-band test below is the one that matters.
"""
import pytest

from clmm_bench.data.audit import FAIL, WARN, audit_frame
from clmm_bench.data.pools import get_pool

pytest.importorskip("pandas")


def _frame(**overrides):
    """A minimal, valid two-bar DAI/USDC fixture (price ~1.0)."""
    import pandas as pd

    data = {
        "ts": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], utc=True),
        "price_open": [1.0000, 0.9999],
        "price_high": [1.0002, 1.0001],
        "price_low": [0.9998, 0.9997],
        "price_close": [0.9999, 1.0000],
        "volume_numeraire": [1_000.0, 2_000.0],
        "liquidity_close": [5e21, 5e21],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def _levels(findings):
    return [f.level for f in findings]


def test_clean_frame_has_no_failures():
    findings = audit_frame(_frame(), get_pool("dai_usdc_001"))
    assert FAIL not in _levels(findings)


def test_catches_wrong_decimals_via_price_sanity_band():
    """THE test. A 1e-12 price scaling is what a wrong `decimals1` produces."""
    scaled = _frame(
        price_open=[1e-12, 1e-12], price_high=[1e-12, 1e-12],
        price_low=[1e-12, 1e-12], price_close=[1e-12, 1e-12],
    )
    findings = audit_frame(scaled, get_pool("dai_usdc_001"))
    fails = [f for f in findings if f.level == FAIL]
    assert fails, "a 1e-12 price must not pass the audit"
    assert "sanity band" in fails[0].text
    assert "decimals" in fails[0].text  # the message must name the likely cause


def test_catches_inverted_price():
    """A wrong `invert_price` on USDC/WETH gives ETH-per-USDC (~4e-4), not ~2000."""
    inverted = _frame(
        price_open=[4.3e-4] * 2, price_high=[4.4e-4] * 2,
        price_low=[4.2e-4] * 2, price_close=[4.3e-4] * 2,
    )
    findings = audit_frame(inverted, get_pool("usdc_weth_005"))
    assert FAIL in _levels(findings)


def test_catches_duplicate_timestamps():
    import pandas as pd

    dupe = _frame(ts=pd.to_datetime(
        ["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"], utc=True))
    findings = audit_frame(dupe, get_pool("dai_usdc_001"))
    assert any(f.level == FAIL and "duplicate" in f.text for f in findings)


def test_catches_broken_ohlc():
    """low must not exceed open/close, high must not fall below them."""
    broken = _frame(price_low=[1.5, 1.5])  # low above open/close
    findings = audit_frame(broken, get_pool("dai_usdc_001"))
    assert any(f.level == FAIL and "low>open" in f.text for f in findings)


def test_catches_non_positive_price():
    findings = audit_frame(_frame(price_close=[0.0, 1.0]), get_pool("dai_usdc_001"))
    assert any(f.level == FAIL for f in findings)


def test_catches_missing_columns():
    frame = _frame().drop(columns=["liquidity_close"])
    findings = audit_frame(frame, get_pool("dai_usdc_001"))
    assert findings[0].level == FAIL
    assert "liquidity_close" in findings[0].text


def test_warns_on_in_band_thin_liquidity_spike():
    """The D-Q-1 case: an in-band spike in a low-swap hour -> WARN, not FAIL."""
    import pandas as pd

    n = 30
    prices = [2000.0] * n
    prices[15] = 3000.0                       # 50% jump, still inside [100, 20000]
    swaps = [200] * n
    swaps[15] = 5                             # low-swap hour -> a thin-liquidity print
    frame = pd.DataFrame({
        "ts": pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC"),
        "price_open": prices,
        "price_high": [p * 1.001 for p in prices],
        "price_low": [p * 0.999 for p in prices],
        "price_close": prices,
        "volume_numeraire": [100.0] * n,
        "liquidity_close": [1e21] * n,
        "swap_count": swaps,
    })

    findings = audit_frame(frame, get_pool("usdc_weth_005"))

    assert FAIL not in _levels(findings)      # in-band -> not the decimals FAIL
    assert any(f.level == WARN and "spike" in f.text for f in findings)


def test_gaps_are_warned_not_failed():
    """A quiet hour is real market data, not corruption -- warn, never fail."""
    import pandas as pd

    gappy = _frame(ts=pd.to_datetime(
        ["2026-01-01T00:00:00Z", "2026-01-01T09:00:00Z"], utc=True))  # 8h gap
    findings = audit_frame(gappy, get_pool("dai_usdc_001"))
    assert FAIL not in _levels(findings)
    assert any(f.level == WARN and "coverage" in f.text for f in findings)
