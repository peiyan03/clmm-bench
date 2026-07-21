"""Progress emission helper: a caller-supplied sink keeps the library pure.

The library never prints or logs on its own. Drivers accept an optional
``progress: Callable[[str], None]`` and route messages through :func:`emit`; the
caller binds it to ``print`` (CLI), a notebook display, or ``tqdm``.
"""

from typing import Callable, Optional


def emit(progress: Optional[Callable[[str], None]], message: str) -> None:
    if progress is not None:
        progress(message)
