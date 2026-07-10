"""Provider-specific data fetchers.

- ``dune`` fetches raw pool data from Dune into local Parquet files.
- Future providers should live as sibling subpackages.
- Provider dependencies are imported lazily, so this package is cheap to import.
"""
