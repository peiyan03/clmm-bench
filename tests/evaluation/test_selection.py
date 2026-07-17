"""Tests for config evaluation and selection."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from clmm_bench import HistoricalParquetSource, Pool, SyntheticGBMSource
from clmm_bench.analysis.evaluation import (
    config_daily_returns,
    daily_returns_from_records,
    evaluate_configs,
    reset_strategy_grid,
    select_best,
)


def _source():
    return SyntheticGBMSource(s0=2_000.0, n_steps=50, seed=4)


def _epoch(*args) -> float:
    return datetime(*args, tzinfo=timezone.utc).timestamp()


def test_evaluate_configs_preserves_config_params_and_results():
    configs = reset_strategy_grid([0.1], [None, 0.02])

    rows = evaluate_configs(_source, configs, Pool(fee_tier=0.0005))

    assert [row.config.name for row in rows] == ["reset_w0.100_exit", "reset_w0.100_t0.020"]
    assert [row.result.name for row in rows] == ["reset_w0.100_exit", "reset_w0.100_t0.020"]
    assert rows[0].config.params["width"] == 0.1


def test_select_best_uses_numeric_objective():
    configs = reset_strategy_grid([0.05, 0.1], [None])
    rows = evaluate_configs(_source, configs, Pool(fee_tier=0.0005))

    best = select_best(rows, objective="total_return")
    worst = select_best(rows, objective="total_return", higher_is_better=False)

    assert best.result.total_return >= worst.result.total_return


def test_daily_returns_group_by_utc_day_and_measure_from_capital():
    # Two intraday records on 2026-01-01 (last wins), one on 2026-01-02.
    records = [
        SimpleNamespace(timestamp=_epoch(2026, 1, 1, 0), total_value=10_000.0),
        SimpleNamespace(timestamp=_epoch(2026, 1, 1, 12), total_value=10_100.0),
        SimpleNamespace(timestamp=_epoch(2026, 1, 2, 0), total_value=10_200.0),
    ]

    returns = daily_returns_from_records(records, initial_capital=10_000.0)

    assert len(returns) == 2                     # one per calendar day
    assert returns[0] == pytest.approx(0.01)     # 10_100 / 10_000 - 1
    assert returns[1] == pytest.approx(10_200 / 10_100 - 1)


def test_daily_returns_handle_empty_and_bad_capital():
    assert daily_returns_from_records([], 10_000.0) == []
    one = [SimpleNamespace(timestamp=_epoch(2026, 1, 1, 0), total_value=1.0)]
    assert daily_returns_from_records(one, 0.0) == []


def test_config_daily_returns_are_row_alignable_across_configs(tmp_path):
    import pandas as pd

    path = tmp_path / "bars.parquet"
    ts = pd.date_range("2026-01-01T00:00:00Z", "2026-01-08T00:00:00Z", freq="h")
    prices = [2_000.0 * (1.0 + 0.0002 * i) for i in range(len(ts))]
    pd.DataFrame({
        "ts": ts,
        "price_close": prices,
        "volume_numeraire": [50_000.0] * len(ts),
        "liquidity_close": [1e21] * len(ts),
    }).to_parquet(path)

    def factory():
        return HistoricalParquetSource(str(path))

    configs = reset_strategy_grid([0.05, 0.20], [None])
    series = [config_daily_returns(factory, c, Pool(fee_tier=0.0005)) for c in configs]

    # Same window -> same number of daily observations for every config.
    assert len({len(s) for s in series}) == 1
    assert len(series[0]) == 8                    # Jan 1..Jan 8 inclusive endpoint
    assert all(isinstance(r, float) for r in series[0])


def test_selection_validates_inputs():
    with pytest.raises(ValueError):
        evaluate_configs(_source, [], Pool(fee_tier=0.0005))

    configs = reset_strategy_grid([0.1], [None])
    rows = evaluate_configs(_source, configs, Pool(fee_tier=0.0005))
    with pytest.raises(ValueError):
        select_best([], objective="total_return")
    with pytest.raises(ValueError):
        select_best(rows, objective="does_not_exist")
    with pytest.raises(ValueError):
        select_best(rows, objective="name")
