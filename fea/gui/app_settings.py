"""Settings kept between runs of the app: recent files, the unit system, project-file options.

Stored with Qt's QSettings (the Windows registry under ``MEGN453\\FEA App``). Setting the
environment variable ``FEA_APP_SETTINGS`` to a file path keeps them in that ``.ini`` file instead
(the tests and the smoke test do this so they never touch the user's settings).
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6 import QtCore

__all__ = ["store", "recent_files", "add_recent_file", "clear_recent_files", "value", "set_value",
           "MAX_RECENT"]

MAX_RECENT = 8


def store() -> QtCore.QSettings:
    path = os.environ.get("FEA_APP_SETTINGS")
    if path:
        return QtCore.QSettings(path, QtCore.QSettings.IniFormat)
    return QtCore.QSettings("MEGN453", "FEA App")


def value(key: str, default=None, kind=None):
    """A stored setting (``kind``: bool / int / float / str to convert the stored text)."""
    v = store().value(key, default)
    if kind is bool and isinstance(v, str):
        return v.lower() in ("1", "true", "yes")
    if kind is not None and v is not None:
        try:
            return kind(v)
        except (TypeError, ValueError):
            return default
    return v


def set_value(key: str, v) -> None:
    s = store()
    s.setValue(key, v)
    s.sync()


def recent_files() -> list[str]:
    """Recently opened / saved files, newest first (files that no longer exist are dropped)."""
    v = store().value("recent_files", [])
    if isinstance(v, str):                 # QSettings returns a single entry as a plain string
        v = [v]
    return [p for p in (v or []) if p and Path(p).is_file()][:MAX_RECENT]


def add_recent_file(path: str | os.PathLike) -> None:
    p = str(Path(path).resolve())
    files = [f for f in recent_files() if os.path.normcase(f) != os.path.normcase(p)]
    set_value("recent_files", [p, *files][:MAX_RECENT])


def clear_recent_files() -> None:
    set_value("recent_files", [])
