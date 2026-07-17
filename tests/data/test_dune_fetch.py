"""Tests for the Dune fetcher's pure helpers (stdlib-only, no network).

Only the network-free logic is covered here: ``iter_months`` (the resumable
month chunking) and ``with_retries`` (the HTTP-429 backoff). The actual Dune
execution (``fetch_chunk`` / ``main``) needs a live API key and is exercised by
``clmm-check dune``, not by the unit tests.
"""
from datetime import date

import pytest

from clmm_bench.data.clients.dune import fetch
from clmm_bench.data.clients.dune.fetch import iter_months, with_retries


# --- ROOT / DATA_DIR anchoring -------------------------------------------------
# Regression guard: the module once hardcoded ``parents[4]`` for the repo root,
# which silently broke (pointing at ``src/``) when the package was moved one level
# deeper. ROOT is now anchored on the pyproject.toml marker.

def test_data_dir_is_repo_root_data():
    assert fetch.DATA_DIR == fetch.ROOT / "data"


def test_root_is_the_repository_root():
    # The repo root is the nearest ancestor holding pyproject.toml, and the real
    # data lives directly under it -- not under src/.
    assert (fetch.ROOT / "pyproject.toml").is_file()
    assert fetch.ROOT.name != "src"


def test_iter_months_single_partial_month():
    chunks = list(iter_months(date(2024, 1, 10), date(2024, 1, 20)))
    assert len(chunks) == 1
    month_key, cs, ce = chunks[0]
    assert month_key == date(2024, 1, 1)
    assert (cs, ce) == (date(2024, 1, 10), date(2024, 1, 20))  # clipped to request


def test_iter_months_spans_year_boundary():
    chunks = list(iter_months(date(2023, 11, 15), date(2024, 2, 1)))
    keys = [k for k, _, _ in chunks]
    assert keys == [date(2023, 11, 1), date(2023, 12, 1), date(2024, 1, 1)]
    assert chunks[0][1] == date(2023, 11, 15)   # first chunk starts at requested start
    assert chunks[-1][2] == date(2024, 2, 1)    # last chunk ends at requested end


def test_iter_months_covers_window_contiguously():
    chunks = list(iter_months(date(2024, 1, 1), date(2024, 4, 1)))
    # Each chunk's end equals the next chunk's start -> no gaps, no overlaps.
    for (_, _, end), (_, nxt_start, _) in zip(chunks, chunks[1:]):
        assert end == nxt_start


# --- with_retries: Dune 429s the status-polling endpoint -----------------------

def test_with_retries_returns_immediately_on_success():
    calls = []
    result = with_retries(lambda: calls.append(1) or "ok", base_delay=0)
    assert result == "ok"
    assert len(calls) == 1  # no needless retry


def test_with_retries_recovers_from_transient_failure():
    """A month that 429s must be retried, not lost."""
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("too many 429 error responses")
        return "recovered"

    # base_delay=0 keeps the test fast; the backoff schedule itself is trivial.
    assert with_retries(flaky, attempts=5, base_delay=0) == "recovered"
    assert len(calls) == 3


def test_with_retries_reraises_after_exhausting_attempts():
    """Give up loudly rather than silently writing a partial dataset."""
    calls = []

    def always_fails():
        calls.append(1)
        raise ConnectionError("too many 429 error responses")

    with pytest.raises(ConnectionError):
        with_retries(always_fails, attempts=3, base_delay=0)
    assert len(calls) == 3
