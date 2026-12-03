"""Managing the Gmsh API session.

The Gmsh Python SDK is a process-wide singleton: ``gmsh.initialize()`` must be
called before any other API function and ``gmsh.finalize()`` releases it.
:func:`gmsh_session` wraps this in a re-entrant context manager so library code
can always write ``with gmsh_session() as gmsh: ...`` regardless of whether the
caller already initialized Gmsh.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from typing import Any

import gmsh

__all__ = ["GmshError", "gmsh_session", "gmsh_version"]


class GmshError(RuntimeError):
    """A Gmsh call failed.

    The message includes the Gmsh exception text plus the last Gmsh
    error/warning log lines (if any) and the file path being processed.
    """


def gmsh_version() -> str:
    """Return the version string of the installed Gmsh SDK (no session needed)."""
    return str(gmsh.__version__)


@contextlib.contextmanager
def gmsh_session(
    *,
    verbose: bool = False,
    num_threads: int | None = None,
    read_config: bool = False,
) -> Iterator[Any]:
    """Yield the ``gmsh`` module with the API initialized.

    Parameters
    ----------
    verbose : bool, optional
        Print Gmsh log messages to the terminal (``General.Terminal = 1``).
        Default ``False`` (quiet).
    num_threads : int or None, optional
        If given, sets ``General.NumThreads``.
    read_config : bool, optional
        Read the user's Gmsh configuration files (gmshrc). Default ``False``
        so library behaviour is reproducible.

    Yields
    ------
    module
        The ``gmsh`` module.

    Notes
    -----
    Re-entrant: if Gmsh is already initialized the existing session is reused,
    it is *not* finalized on exit, and ``General.Terminal`` (and
    ``General.NumThreads`` if changed) are restored to their previous values.
    Otherwise Gmsh is initialized here and finalized on exit, even if the body
    raised.
    """
    owns = not gmsh.isInitialized()
    previous: dict[str, float] = {}
    if owns:
        gmsh.initialize(
            [],
            readConfigFiles=read_config,
            run=False,
            interruptible=threading.current_thread() is threading.main_thread(),
        )
    try:
        if not owns:
            previous["General.Terminal"] = gmsh.option.getNumber("General.Terminal")
            if num_threads is not None:
                previous["General.NumThreads"] = gmsh.option.getNumber("General.NumThreads")
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        if num_threads is not None:
            gmsh.option.setNumber("General.NumThreads", int(num_threads))
        yield gmsh
    finally:
        if owns:
            if gmsh.isInitialized():
                gmsh.finalize()
        elif gmsh.isInitialized():
            for name, value in previous.items():
                with contextlib.suppress(Exception):
                    gmsh.option.setNumber(name, value)
