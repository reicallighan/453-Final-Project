"""Conversion of native CAD files that Gmsh cannot read.

SolidWorks parts (``.sldprt``) are a closed format: no open-source library
(Gmsh, OpenCASCADE, FreeCAD) can read them. If SolidWorks is installed on this
Windows PC, :func:`convert_sldprt_to_step` drives it through its COM automation
interface (in the background) to export a STEP file, which Gmsh imports.
Without SolidWorks, export the part as STEP (File > Save As > STEP AP214) instead.

Converted files are cached in ``%LOCALAPPDATA%\\megn453-fea\\cad-cache`` and
reused until the part file changes. The original part is opened read-only and
never modified.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

__all__ = ["SOLIDWORKS_EXTENSIONS", "solidworks_available", "convert_sldprt_to_step", "cache_dir"]

SOLIDWORKS_EXTENSIONS = (".sldprt",)

# SolidWorks API constants (swconst)
_SW_DOC_PART = 1                  # swDocumentTypes_e.swDocPART
_SW_OPEN_SILENT = 1               # swOpenDocOptions_e.swOpenDocOptions_Silent
_SW_OPEN_READONLY = 2             # swOpenDocOptions_e.swOpenDocOptions_ReadOnly
_SW_SAVEAS_CURRENT_VERSION = 0    # swSaveAsVersion_e.swSaveAsCurrentVersion
_SW_SAVEAS_SILENT = 1             # swSaveAsOptions_e.swSaveAsOptions_Silent


def cache_dir() -> Path:
    """Folder for converted CAD files (created on demand)."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    d = Path(base) / "megn453-fea" / "cad-cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def solidworks_available() -> bool:
    """True if SolidWorks' COM automation server is registered on this PC."""
    if sys.platform != "win32":
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "SldWorks.Application"):
            pass
    except OSError:
        return False
    try:
        import win32com.client  # noqa: F401  (pywin32)
    except ImportError:
        return False
    return True


def _cached_step_path(src: Path) -> Path:
    st = src.stat()
    key = f"{src.resolve()}|{st.st_mtime_ns}|{st.st_size}".encode()
    return cache_dir() / f"{src.stem}-{hashlib.sha1(key).hexdigest()[:12]}.step"


def convert_sldprt_to_step(path: str | os.PathLike, out: str | os.PathLike | None = None,
                           *, use_cache: bool = True) -> Path:
    """Convert a SolidWorks part to STEP using the installed SolidWorks.

    Parameters
    ----------
    path : path to a ``.sldprt`` file.
    out : output ``.step`` path (default: a cached file, see module docs).
    use_cache : reuse an earlier conversion of the same, unchanged file.

    Returns
    -------
    Path of the STEP file.

    Raises
    ------
    FileNotFoundError
        The part does not exist.
    RuntimeError
        SolidWorks (or pywin32) is not available, or SolidWorks failed to open or export
        the part. The message tells the user to export STEP manually.
    """
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"file not found: {src}")
    if src.suffix.lower() not in SOLIDWORKS_EXTENSIONS:
        raise ValueError(f"{src.name} is not a SolidWorks part (.sldprt)")
    target = Path(out).expanduser().resolve() if out is not None else _cached_step_path(src)
    if out is None and use_cache and target.is_file() and target.stat().st_size > 0:
        return target
    manual = ("Open the part in SolidWorks and use File > Save As > STEP AP214 (*.step), "
              "then open the .step file here.")
    if not solidworks_available():
        raise RuntimeError(f"Cannot read {src.name}: SolidWorks parts can only be converted on a PC with "
                           f"SolidWorks installed. {manual}")

    import time

    import pythoncom
    import win32com.client

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    pythoncom.CoInitialize()
    sw = None
    started_here = False
    doc = None
    was_open = False
    try:
        try:
            raw = win32com.client.GetActiveObject("SldWorks.Application")   # reuse a running SolidWorks
        except Exception:
            raw = win32com.client.DispatchEx("SldWorks.Application")       # start one in the background
            started_here = True
        # Early binding: late-bound calls mishandle the by-reference error arguments of
        # OpenDoc6/SaveAs3 (SolidWorks then returns nothing, or even pops up a file dialog).
        sw = _typed_sldworks(raw)
        if started_here:
            deadline = time.monotonic() + 120
            while not _startup_completed(sw) and time.monotonic() < deadline:
                time.sleep(0.5)
            try:
                sw.Visible = False
                sw.UserControl = False
            except Exception:
                pass

        try:
            was_open = sw.GetOpenDocumentByName(str(src)) is not None
        except Exception:
            was_open = False

        doc, err, _warn = sw.OpenDoc6(str(src), _SW_DOC_PART, _SW_OPEN_SILENT | _SW_OPEN_READONLY, "", 0, 0)
        if doc is None:
            raise RuntimeError(f"SolidWorks could not open {src.name} (swFileLoadError {err}). {manual}")

        ok, err2, _warn2 = doc.Extension.SaveAs3(str(target), _SW_SAVEAS_CURRENT_VERSION, _SW_SAVEAS_SILENT,
                                                 None, None, 0, 0)
        if not ok or not target.is_file() or target.stat().st_size == 0:
            raise RuntimeError(f"SolidWorks could not export {src.name} to STEP "
                               f"(swFileSaveError {err2}). {manual}")
        return target
    except RuntimeError:
        raise
    except Exception as exc:  # COM errors
        raise RuntimeError(f"SolidWorks automation failed for {src.name}: {exc}. {manual}") from exc
    finally:
        try:
            if doc is not None and not was_open and sw is not None:
                sw.CloseDoc(doc.GetTitle())
        except Exception:
            pass
        try:
            if started_here and sw is not None:
                sw.ExitApp()
        except Exception:
            pass
        sw = doc = raw = None
        pythoncom.CoUninitialize()


_SLDWORKS_TYPELIB = "{83A33D31-27C5-11CE-BFD4-00400513BB57}"


def _typed_sldworks(raw):
    """Wrap a SldWorks COM object with makepy (early-bound) classes from its type library."""
    import winreg

    import pythoncom
    from win32com.client import gencache

    versions = []
    with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"TypeLib\{_SLDWORKS_TYPELIB}") as key:
        i = 0
        while True:
            try:
                name = winreg.EnumKey(key, i)
            except OSError:
                break
            i += 1
            major, _, minor = name.partition(".")
            try:
                versions.append((int(major, 16), int(minor or "0", 16)))
            except ValueError:
                pass
    if not versions:
        raise RuntimeError("SolidWorks type library is not registered")
    major, minor = max(versions)
    module = gencache.EnsureModule(_SLDWORKS_TYPELIB, 0, major, minor)
    return module.ISldWorks(raw._oleobj_.QueryInterface(pythoncom.IID_IDispatch))


def _startup_completed(sw) -> bool:
    try:
        return bool(sw.StartupProcessCompleted)
    except Exception:
        return True
