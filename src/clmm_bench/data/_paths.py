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
