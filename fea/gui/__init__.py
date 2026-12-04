"""Graphical interface of the FEA solver (PySide6 + PyVista).

Start it with ``python -m fea app [FILE]`` or :func:`run`.
The model logic is in :mod:`fea.gui.project` (usable without Qt).
"""

from __future__ import annotations

__all__ = ["run"]


def run(path: str | None = None) -> int:
    """Start the GUI (optionally opening ``path``) and return the exit code."""
    from .app import run as _run

    return _run(path)
