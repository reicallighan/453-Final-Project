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


def log_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".cache")
    p = Path(base) / "megn453-fea" / "app.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _fatal_message(text: str) -> None:
    """Show an error without needing Qt (it may be the thing that failed to load)."""
    try:
        from PySide6 import QtWidgets

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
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
    window = MainWindow()
    if smoke_test:   # used to check an installation: build everything, render once, quit
        window.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)
        window.show()
        window.project.new_shape("plate_with_hole")
        window._after_model_loaded()
        window.project.generate_mesh()
        window.refresh(redraw=True)
        app.processEvents()
        ok = window.project.mesh is not None and window.viewer.data is not None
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
    args = [a for a in args if a != "--smoke-test"]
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
        _fatal_message(f"The FEA app could not start:\n\n{exc}\n\nDetails: {log_path()}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
