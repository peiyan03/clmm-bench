"""Repository-root and data-directory resolution, anchored on ``pyproject.toml``."""

from pathlib import Path
from typing import Optional


def repo_root(start: Optional[Path] = None) -> Path:
    """Return the repo root: the nearest ancestor of ``start`` with a pyproject.toml."""
    node = (start or Path(__file__)).resolve()
    for parent in (node, *node.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError(f"could not locate repository root (pyproject.toml) above {node}")


REPO_ROOT = repo_root()
DATA_DIR = REPO_ROOT / "data"
CLEAN_DATA_DIR = DATA_DIR / "clean"


def default_data_dir() -> Path:
    """Prefer the cleaned analysis files when present, else the raw merged files."""
    if CLEAN_DATA_DIR.is_dir() and any(CLEAN_DATA_DIR.glob("*.parquet")):
        return CLEAN_DATA_DIR
    return DATA_DIR


def data_path_for_pool(
    pool_key: str,
    granularity: str = "hour",
    data_dir: Optional[Path] = None,
) -> Path:
    """Return the merged Parquet path for ``pool_key`` (``<base>/<pool>_<gran>.parquet``).

    ``data_dir`` overrides the base; otherwise :func:`default_data_dir` is used.
    Validates the pool key against the registry so an unknown pool fails loudly.
    """
    from .pools import get_pool

    get_pool(pool_key)
    base = default_data_dir() if data_dir is None else Path(data_dir)
    return base / f"{pool_key}_{granularity}.parquet"
