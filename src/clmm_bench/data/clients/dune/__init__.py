"""Dune provider for historical pool data.

Commands after ``pip install -e ".[dune]"``:

* ``clmm-check dune`` verifies the Dune API key, packages, and saved query.
* ``clmm-fetch`` runs the saved query and writes local Parquet files.

Equivalent module commands:

* ``python -m clmm_bench.data.clients.dune.check``
* ``python -m clmm_bench.data.clients.dune.fetch``

Heavy dependencies are imported lazily, so importing this package is cheap.
"""
