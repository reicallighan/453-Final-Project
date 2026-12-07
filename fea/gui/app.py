"""Application entry point for the FEA GUI.

``python -m fea.gui.app [FILE]`` (what ``FEA App.bat`` runs, with ``pythonw`` so no
console window opens). Errors are shown in a message box and written to the log file
``%LOCALAPPDATA%\\megn453-fea\\app.log``.
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path


SMART_APP_CONTROL_MESSAGE = (
    "Windows Smart App Control is still checking the app's 3D-library files (this happens "
    "after a new install). Wait a minute and start the app again.\n\nIf it keeps happening, "
    "see INSTRUCTIONS.md, section 6 (Troubleshooting).")


def log_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    p = Path(base) / "megn453-fea" / "app.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _fatal_message(text: str) -> None:
    """Show an error without needing Qt (it may be the thing that failed to load)."""
    try:
        from PySide6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841 (keep it alive)
        QtWidgets.QMessageBox.critical(None, "MEGN453 FEA", text)
        return
    except Exception:
        pass
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, "MEGN453 FEA", 0x10)
    else:
        print(text, file=sys.stderr)


def run(path: str | None = None, *, smoke_test: bool = False) -> int:
    try:
        from PySide6 import QtCore, QtWidgets

        from .main_window import MainWindow
    except ImportError as exc:
        if "Application Control" in str(exc):
            raise ImportError(SMART_APP_CONTROL_MESSAGE) from exc
        raise ImportError(
            f"The GUI could not load ({exc}). Install its packages with "
            "'pip install -r requirements.txt' (FEA App.bat does this automatically)."
        ) from exc

    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("MEGN453 FEA")
    app.setStyle("Fusion")

    def excepthook(exc_type, exc, tb):   # errors inside button handlers etc.
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        _write_log(text)
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "MEGN453 FEA",
                                    f"Something went wrong: {exc}\n\nDetails were written to {log_path()}")
        box.setDetailedText(text)
        box.exec()

    sys.excepthook = excepthook
    from . import app_settings, units

    if smoke_test:   # never touch the user's settings (recent files, units)
        import tempfile

        os.environ["FEA_APP_SETTINGS"] = os.path.join(tempfile.mkdtemp(prefix="fea-smoke-"), "settings.ini")
    try:
        units.set_system(app_settings.value("units", "SI", str))
    except Exception:
        pass
    window = MainWindow()
    if smoke_test:   # check an installation: model, mesh, solve, results view, charts - then quit
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: F401 (charts)

        from ..materials import get_material

        window.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)
        window.show()
        p = window.project
        p.new_shape("plate_with_hole")
        window._after_model_loaded()
        edges = p.entities(1)
        p.add_fixture(1, [min(edges, key=lambda e: e.centroid[0]).tag])
        p.add_load("force", 1, [max(edges, key=lambda e: e.centroid[0]).tag], 100, (1, 0, 0))
        p.set_material(get_material("A36"))
        p.generate_mesh()
        window.refresh(redraw=True)
        result = p.solve()
        window.viewer.show_result(result, "von Mises stress")
        app.processEvents()
        ok = p.mesh is not None and bool(window.viewer.plotter.scalar_bars)
        window._ask_to_save = False
        window.close()
        print("FEA app smoke test:", "OK" if ok else "FAILED")
        return 0 if ok else 1
    window.show()
    if path:
        QtCore.QTimer.singleShot(0, lambda: window.open_file(path))
    return app.exec()


def _write_log(text: str) -> None:
    try:
        with open(log_path(), "a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    """Entry point for the launcher: logs output, shows fatal errors in a message box."""
    args = list(sys.argv[1:] if argv is None else argv)
    smoke = "--smoke-test" in args
    quiet = "--quiet" in args            # no message boxes (used by the installer's warm-up)
    args = [a for a in args if a not in ("--smoke-test", "--quiet")]
    path = args[0] if args else None
    if sys.stdout is None or sys.stderr is None:   # pythonw: no console, keep output in the log
        log = open(log_path(), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    try:
        return run(path, smoke_test=smoke)
    except Exception as exc:
        text = "".join(traceback.format_exception(exc))
        _write_log(text)
        if not quiet:
            _fatal_message(f"The FEA app could not start:\n\n{exc}\n\nDetails: {log_path()}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
