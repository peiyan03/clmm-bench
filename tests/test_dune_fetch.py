"""Tests for the Dune fetcher's pure helpers (stdlib-only, no network).

Only the network-free logic is covered here: ``iter_months`` (the resumable
month chunking). The actual Dune execution (``fetch_chunk`` / ``main``) needs a
live API key and is exercised by ``clmm-check dune``, not by the unit tests.
"""
from datetime import date

from clmm_bench.data_clients.dune_client.fetch import iter_months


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
