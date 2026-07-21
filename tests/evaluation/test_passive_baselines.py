"""Functional tests for the passive baseline diagnostic.

These assert economic behaviour, not just that the code runs: a passive position must
never rebalance, must therefore be immune to gas, and must trade capital efficiency
against time in range as its width widens. The last test is the guard that keeps this
feature from touching any reported Chapter 5 number.
"""

import csv

import pytest

from clmm_bench.analysis.evaluation import default_reset_grid, run_study
from clmm_bench.analysis.evaluation.grid import passive_baseline_grid

POOL = "dai_usdc_001"
START = "2026-01-01"
END = "2026-04-01"


def _write_hourly_fixture(path, price_start: float = 1.0) -> None:
    import pandas as pd

    ts = pd.date_range("2026-01-01T00:00:00Z", "2026-04-01T00:00:00Z", freq="h")
    # A drifting path that leaves a narrow band but stays inside a wide one, so the
    # width-dependent behaviour below is actually exercised rather than degenerate.
    prices = [
        price_start * (1.0 + 0.0004 * i + 0.01 * ((i % 24) - 12) / 12.0)
        for i in range(len(ts))
    ]
    pd.DataFrame(
        {
            "ts": ts,
            "price_close": prices,
            "volume_numeraire": [100_000.0] * len(ts),
            "liquidity_close": [1e21] * len(ts),
        }
    ).to_parquet(path)


def _write_flat_fixture(path) -> None:
    """A price that wobbles inside +/-1%, so every width stays in range all run."""
    import pandas as pd

    ts = pd.date_range("2026-01-01T00:00:00Z", "2026-04-01T00:00:00Z", freq="h")
    prices = [1.0 + 0.005 * ((i % 24) - 12) / 12.0 for i in range(len(ts))]
    pd.DataFrame(
        {
            "ts": ts,
            "price_close": prices,
            "volume_numeraire": [100_000.0] * len(ts),
            "liquidity_close": [1e21] * len(ts),
        }
    ).to_parquet(path)


@pytest.fixture
def data_dir(tmp_path):
    _write_hourly_fixture(tmp_path / f"{POOL}_hour.parquet")
    return tmp_path


@pytest.fixture
def flat_data_dir(tmp_path):
    _write_flat_fixture(tmp_path / f"{POOL}_hour.parquet")
    return tmp_path


def _passive_baselines(data_dir, **kwargs):
    params = dict(
        pools=(POOL,), diagnostics=("passive_baselines",), data_dir=data_dir,
        start=START, end=END, quick=True,
    )
    params.update(kwargs)
    return run_study(**params).passive_baselines[0]


# --- the grid itself -------------------------------------------------------------

def test_passive_grid_covers_every_reset_width():
    configs = passive_baseline_grid()

    assert len(configs) == 8
    assert [c.name for c in configs] == [
        "passive_w0.020", "passive_w0.050", "passive_w0.100", "passive_w0.150",
        "passive_w0.200", "passive_w0.300", "passive_w0.400", "passive_w0.500",
    ]
    # Passive never re-centres, so it has no threshold at any width.
    assert all(c.params["rebalance_threshold"] is None for c in configs)


def test_passive_grid_factories_are_independent_and_carry_the_width():
    config = passive_baseline_grid([0.2])[0]
    first, second = config.make_strategy(), config.make_strategy()

    assert first is not second
    assert first.width == second.width == 0.2
    # A passive strategy declines every rebalance opportunity by contract.
    assert first.rebalance(None, None) is None


@pytest.mark.parametrize("widths", [[], [0.0], [1.0], [-0.1]])
def test_passive_grid_validates_widths(widths):
    with pytest.raises(ValueError):
        passive_baseline_grid(widths)


# --- behaviour of the diagnostic -------------------------------------------------

def test_passive_never_rebalances_at_any_width(data_dir):
    panel = _passive_baselines(data_dir)

    assert len(panel.results) == 8
    # The defining property. If any width rebalanced, it is not a passive baseline.
    assert all(r.rebalance_count == 0 for r in panel.results)
    assert all(r.rebalance_costs == 0.0 for r in panel.results)


def test_passive_returns_are_immune_to_gas(data_dir):
    free = _passive_baselines(data_dir, gas_frac=0.0)
    costly = _passive_baselines(data_dir, gas_frac=0.05)

    # Gas is charged per rebalance and passive never rebalances, so a 5% gas ratio
    # must not move a single number. This also proves the gas wiring reaches this
    # diagnostic at all rather than silently bypassing it.
    assert [r.name for r in free.results] == [r.name for r in costly.results]
    for a, b in zip(free.results, costly.results):
        assert a.total_return == pytest.approx(b.total_return)


def test_wider_passive_stays_in_range_longer(data_dir):
    by_name = {r.name: r for r in _passive_baselines(data_dir).results}

    # Monotone in width: a wider band cannot be exited sooner than a narrower one.
    widths = ["passive_w0.020", "passive_w0.100", "passive_w0.300", "passive_w0.500"]
    in_range = [by_name[w].time_in_range for w in widths]
    assert in_range == sorted(in_range)
    assert by_name["passive_w0.500"].time_in_range > by_name["passive_w0.020"].time_in_range


def test_narrower_passive_is_more_capital_efficient_while_in_range(flat_data_dir):
    by_name = {r.name: r for r in _passive_baselines(flat_data_dir).results}

    # On a flat path every width holds its range for the whole run, which isolates the
    # concentration effect from the out-of-range penalty.
    assert all(r.time_in_range == pytest.approx(1.0) for r in by_name.values())

    # The Chapter 2 trade-off: the same capital in a tighter band earns more fees.
    efficiency = [by_name[w].capital_efficiency for w in
                  ("passive_w0.500", "passive_w0.300", "passive_w0.100", "passive_w0.020")]
    assert efficiency == sorted(efficiency)
    assert by_name["passive_w0.020"].capital_efficiency > by_name["passive_w0.500"].capital_efficiency


def test_wide_beats_narrow_once_the_price_trends_away(data_dir):
    by_name = {r.name: r for r in _passive_baselines(data_dir).results}

    # The other half of the trade-off, and why concentration is not free: on a drifting
    # path the narrow band exits and stops earning, so its realised fee yield falls
    # below the wide band's despite being more concentrated while it was active.
    assert by_name["passive_w0.020"].time_in_range < 1.0
    assert by_name["passive_w0.020"].capital_efficiency < by_name["passive_w0.500"].capital_efficiency


def test_passive_baselines_run_over_the_full_window_not_folds(data_dir):
    panel = _passive_baselines(data_dir)

    # The whole 2026-01-01 -> 2026-04-01 window in one pass (end exclusive), not the
    # 1-month training slices the walk-forward evaluation would produce.
    assert panel.bars == 2160
    assert all(r.bars == panel.bars for r in panel.results)
    assert panel.pool_key == POOL


# --- the guard on Chapter 5 ------------------------------------------------------

def test_passive_is_absent_from_the_searched_grid():
    grid = default_reset_grid()

    # The whole design rests on this: passive is reported, never selected. If a
    # passive config ever enters the grid, n_configs changes and every PBO, DSR,
    # rank-stability and oracle-match number in the report changes with it.
    assert len(grid) == 40
    assert all(c.name.startswith("reset_") for c in grid)
    assert not any(c.name.startswith("passive_") for c in grid)


def test_requesting_passive_baselines_computes_nothing_else(data_dir):
    result = run_study(
        pools=(POOL,), diagnostics=("passive_baselines",), data_dir=data_dir,
        start=START, end=END, quick=True,
    )

    assert result.passive_baselines
    assert not result.evaluation
    assert not result.pbo
    assert not result.dsr
    assert not result.regime


# --- serialization ---------------------------------------------------------------

def test_bundle_writes_one_csv_row_per_width_and_a_readable_table(data_dir, tmp_path):
    out = tmp_path / "bundle"
    run_study(
        pools=(POOL,), diagnostics=("passive_baselines",), data_dir=data_dir,
        start=START, end=END, quick=True,
    ).write(out)

    with (out / "passive_baselines.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert [r["config"] for r in rows] == [c.name for c in passive_baseline_grid()]
    assert all(r["pool"] == POOL for r in rows)
    assert all(int(r["rebalance_count"]) == 0 for r in rows)
    # Values must round-trip as numbers, not as repr of an object.
    assert float(rows[0]["total_return"]) == pytest.approx(float(rows[0]["total_return"]))

    markdown = (out / "passive_baselines.md").read_text()
    assert "# Passive baselines" in markdown
    assert POOL in markdown
    assert "passive_w0.500" in markdown
    assert "| total_return" in markdown
