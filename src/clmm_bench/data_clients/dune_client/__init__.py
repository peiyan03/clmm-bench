"""Dune Analytics data client: fetch + setup check.

:mod:`~clmm_bench.data_clients.dune_client.fetch` runs the saved Dune query and
caches pool bars to Parquet; :mod:`~clmm_bench.data_clients.dune_client.check`
is a pre-flight that verifies your Dune setup before fetching. Both import
``dune-client`` / ``pandas`` lazily, so importing this package is cheap and
dependency-free; the heavy deps are only needed when you actually fetch.

Run via the installed console scripts (after ``pip install -e ".[dune]"``)::

    clmm-check dune       # python -m clmm_bench.data_clients.dune_client.check
    clmm-fetch            # python -m clmm_bench.data_clients.dune_client.fetch
"""
