"""Tests for the pool registry and PoolSpec (stdlib-only, no network)."""
import math

from clmm_bench.data_clients import (
    POOL_REGISTRY,
    UniswapV3PoolSpec,
    get_pool,
    register_pool,
)
from clmm_bench.pool import Pool


def test_builtin_pool_registered():
    spec = get_pool("usdc_weth_005")
    assert spec.address == "0x88e6A0c2dDD26FEEb64F039a2c41296FcB3f5640"
    assert spec.fee_tier == 0.0005
    assert spec.label == "USDC/WETH 0.05%"


def test_liquidity_scale_derived_from_decimals():
    spec = get_pool("usdc_weth_005")  # USDC(6) / WETH(18)
    assert math.isclose(spec.liquidity_scale, 1e-12, rel_tol=1e-9)


def test_to_pool_bridges_to_sim_descriptor():
    spec = get_pool("usdc_weth_005")
    pool = spec.to_pool()
    assert isinstance(pool, Pool)
    assert pool.fee_tier == spec.fee_tier
    assert (pool.token0, pool.token1) == (spec.token0, spec.token1)


def test_get_unknown_pool_raises_keyerror():
    try:
        get_pool("does_not_exist")
    except KeyError as exc:
        assert "does_not_exist" in str(exc)
    else:
        raise AssertionError("expected KeyError for an unknown pool key")


def test_register_and_reject_duplicate():
    spec = UniswapV3PoolSpec(
        key="_test_pool_tmp", address="0xabc", label="Test", fee_tier=0.003,
        decimals0=6, decimals1=18, token0="A", token1="B",
    )
    try:
        register_pool(spec)
        assert get_pool("_test_pool_tmp") is spec
        try:
            register_pool(spec)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError on duplicate registration")
    finally:
        POOL_REGISTRY.pop("_test_pool_tmp", None)  # keep the global registry clean
