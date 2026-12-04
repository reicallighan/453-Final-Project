"""Main window of the FEA app: toolbar, model tree sidebar, 3D view."""

from __future__ import annotations

import traceback
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .dialogs import (
    FixtureDialog,
    LoadDialog,
    MaterialLibraryDialog,
    MeshDialog,
    ModelSettingsDialog,
    NewShapeDialog,
)
from .project import DIM_NAMES, OPEN_FILE_FILTER, SOLIDWORKS_EXTENSIONS, Fixture, Load, Project
from .viewer import COLOR_FIXTURE, COLOR_LOAD, ModelViewer

ROLE_ITEM = QtCore.Qt.UserRole + 1

# Colours come from the system palette (light or dark mode); only spacing and the
# translucent hover/checked accents are set here so text stays readable in both.
_STYLE = """
QToolBar { spacing: 4px; padding: 4px; }
QToolButton { padding: 5px 9px; border-radius: 4px; }
QToolButton:hover { background: rgba(127, 127, 127, 0.18); }
QToolButton:checked { background: rgba(37, 125, 224, 0.30); }
QTreeWidget { border: none; font-size: 10pt; }
QTreeWidget::item { padding: 3px 0px; }
QDockWidget::title { padding: 6px; font-weight: bold; }
"""


def _icon_from_text(text: str, color: str) -> QtGui.QIcon:
    """Small coloured square icon with a letter (keeps the app free of image files)."""
    pm = QtGui.QPixmap(18, 18)
    pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setBrush(QtGui.QColor(color))
    p.setPen(QtCore.Qt.NoPen)
    p.drawRoundedRect(1, 1, 16, 16, 4, 4)
    p.setPen(QtGui.QColor("white"))
    f = p.font()
    f.setBold(True)
    f.setPointSize(8)
    p.setFont(f)
    p.drawText(pm.rect(), QtCore.Qt.AlignCenter, text)
    p.end()
    return QtGui.QIcon(pm)


class _ConvertWorker(QtCore.QObject):
    """Runs the SolidWorks -> STEP conversion off the GUI thread."""

    finished = QtCore.Signal(object, object)   # step path, exception

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    @QtCore.Slot()
    def run(self) -> None:
        from ..cad_import import convert_sldprt_to_step

        try:
            self.finished.emit(convert_sldprt_to_step(self.path), None)
        except Exception as exc:  # reported in the GUI
            self.finished.emit(None, exc)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, project: Project | None = None, *, off_screen: bool = False) -> None:
        super().__init__()
        self.project = project or Project()
        self.setWindowTitle("MEGN453 FEA")
        self.resize(1400, 860)
        self.setStyleSheet(_STYLE)
        self.viewer = ModelViewer(self, off_screen=off_screen)
        self.setCentralWidget(self.viewer)
        self._open_dialog: QtWidgets.QDialog | None = None
        self._thread: QtCore.QThread | None = None
        self._build_actions()
        self._build_sidebar()
        self.statusBar().showMessage("Open a model or create a new shape to begin.")
        self.viewer.selectionChanged.connect(self._on_view_selection)
        self.refresh()

    # ------------------------------------------------------------------ UI construction
    def _build_actions(self) -> None:
        tb = self.addToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        tb.setIconSize(QtCore.QSize(18, 18))

        def action(text, slot, icon=None, shortcut=None, tip=None):
            a = QtGui.QAction(icon or QtGui.QIcon(), text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(shortcut)
            if tip:
                a.setToolTip(tip)
                a.setStatusTip(tip)
            return a

        self.act_open = action("Open...", self.open_file, _icon_from_text("O", "#5a6270"), "Ctrl+O",
                               "Open STEP, IGES, SolidWorks part, STL, Gmsh .geo/.msh")
        self.act_new = action("New shape...", self.new_shape, _icon_from_text("N", "#5a6270"), "Ctrl+N",
                              "Create a rectangle, plate with hole, box or cylinder")
        self.act_fix = action("Add fixture", self.add_fixture, _icon_from_text("F", COLOR_FIXTURE), "Ctrl+F",
                              "Fix points, edges or faces")
        self.act_load = action("Add load", self.add_load, _icon_from_text("L", COLOR_LOAD), "Ctrl+L",
                               "Apply a force, pressure or traction")
        self.act_mat = action("Material library", self.material_library, _icon_from_text("M", "#6a4ce2"),
                              "Ctrl+M", "Browse materials and assign one to the model")
        self.act_mesh = action("Mesh", self.mesh, _icon_from_text("#", "#008a17"), "Ctrl+G",
                               "Generate the finite-element mesh")
        self.act_reset = action("Reset view", self.viewer.reset_view, _icon_from_text("R", "#5a6270"), "R",
                                "Fit the model in the view")
        for a in (self.act_open, self.act_new):
            tb.addAction(a)
        tb.addSeparator()
        tb.addWidget(QtWidgets.QLabel("  Select: "))
        self.mode_group = QtGui.QActionGroup(self)
        self.mode_actions = {}
        for dim, label in ((2, "Faces"), (1, "Edges"), (0, "Points")):
            a = QtGui.QAction(label, self, checkable=True)
            a.setToolTip(f"Click {label.lower()} in the 3D view to select them (Ctrl+click: add/remove)")
            a.triggered.connect(lambda _c=False, d=dim: self.set_selection_mode(d))
            self.mode_group.addAction(a)
            self.mode_actions[dim] = a
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.act_fix, self.act_load, self.act_mat, self.act_mesh):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.act_reset)

        m = self.menuBar().addMenu("&File")
        m.addAction(self.act_open)
        m.addAction(self.act_new)
        m.addSeparator()
        m.addAction(action("Open in Gmsh GUI", self.open_in_gmsh, tip="Inspect the model in Gmsh's own window"))
        m.addSeparator()
        m.addAction(action("Exit", self.close, shortcut="Ctrl+Q"))
        m = self.menuBar().addMenu("&Model")
        for a in (self.act_fix, self.act_load, self.act_mat, self.act_mesh):
            m.addAction(a)
        m.addAction(action("2D settings (thickness)...", self.model_settings))
        m = self.menuBar().addMenu("&View")
        m.addAction(self.act_reset)
        for dim in (2, 1, 0):
            m.addAction(self.mode_actions[dim])

    def _build_sidebar(self) -> None:
        dock = QtWidgets.QDockWidget("Model", self)
        dock.setFeatures(QtWidgets.QDockWidget.DockWidgetMovable)
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)
        layout.setContentsMargins(4, 4, 4, 4)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.itemDoubleClicked.connect(self._tree_double_click)
        self.tree.currentItemChanged.connect(self._tree_current)
        self.tree.installEventFilter(self)
        layout.addWidget(self.tree, 3)
        checks_label = QtWidgets.QLabel("<b>Checks</b>")
        layout.addWidget(checks_label)
        self.checks = QtWidgets.QListWidget()
        self.checks.setFocusPolicy(QtCore.Qt.NoFocus)
        self.checks.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        layout.addWidget(self.checks, 1)
        dock.setWidget(w)
        dock.setMinimumWidth(310)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)

    # ------------------------------------------------------------------ refresh
    def refresh(self, *, redraw: bool = False, reset_camera: bool = False) -> None:
        p = self.project
        has = p.has_model
        for a in (self.act_fix, self.act_load, self.act_mat, self.act_mesh, self.act_reset):
            a.setEnabled(has)
        for a in self.mode_actions.values():
            a.setEnabled(has)
        if redraw:
            self.viewer.set_project(p, reset_camera=reset_camera)
        else:
            self.viewer.refresh_annotations()
        self._fill_tree()
        self._fill_checks()
        self.setWindowTitle(f"MEGN453 FEA - {p.name}" if has else "MEGN453 FEA")

    def _fill_tree(self) -> None:
        p = self.project
        self.tree.clear()
        bold = QtGui.QFont()
        bold.setBold(True)

        def section(title, icon=None):
            it = QtWidgets.QTreeWidgetItem([title])
            it.setFont(0, bold)
            if icon:
                it.setIcon(0, icon)
            self.tree.addTopLevelItem(it)
            it.setExpanded(True)
            return it

        def child(parent, text, item=None, tip=None):
            c = QtWidgets.QTreeWidgetItem([text])
            c.setData(0, ROLE_ITEM, item)
            if tip:
                c.setToolTip(0, tip)
            parent.addChild(c)
            return c

        model = section("Model", _icon_from_text("G", "#5a6270"))
        if p.has_model:
            child(model, p.name, ("model", None), str(p.source_path or "built-in shape"))
            lo, hi = p.bounding_box()
            child(model, f"{p.model_dim}D, size {hi[0]-lo[0]:.4g} × {hi[1]-lo[1]:.4g}"
                         + (f" × {hi[2]-lo[2]:.4g}" if p.model_dim == 3 else "") + " mm", ("model", None))
            counts = ", ".join(f"{len(p.entities(d))} {DIM_NAMES[d].lower()}s" for d in range(p.model_dim, -1, -1))
            child(model, counts, ("model", None))
            if p.model_dim == 2:
                child(model, f"Thickness {p.thickness:g} mm, plane {p.plane}", ("settings", None),
                      "Double-click to change")
        else:
            child(model, "(no model)")
        mat = section("Material", _icon_from_text("M", "#6a4ce2"))
        if p.material:
            m = p.material
            child(mat, m.name, ("material", None))
            child(mat, f"E = {m.E:,.0f} MPa, ν = {m.nu:g}", ("material", None))
            child(mat, f"G = {m.G:,.0f} MPa, Sy = {m.yield_strength:,.0f} MPa", ("material", None))
        else:
            child(mat, "(none - double-click to choose)", ("material", None))
        fx = section(f"Fixtures ({len(p.fixtures)})", _icon_from_text("F", COLOR_FIXTURE))
        for f in p.fixtures:
            child(fx, f"{f.name}: {f.describe(p.ndim)}", ("fixture", f), "Double-click to edit, Delete to remove")
        ld = section(f"Loads ({len(p.loads)})", _icon_from_text("L", COLOR_LOAD))
        for item in p.loads:
            child(ld, f"{item.name}: {item.describe()}", ("load", item), "Double-click to edit, Delete to remove")
        ms = section("Mesh", _icon_from_text("#", "#008a17"))
        s = p.mesh_settings
        size = f"{s.size:g} mm" if s.size else (f"auto ({p.default_mesh_size():g} mm)" if p.has_model else "auto")
        child(ms, f"Size {size}, {'quadratic' if s.order == 2 else 'linear'}"
                  + (", quads" if s.quads and p.model_dim == 2 else ""), ("mesh", None))
        if p.mesh is not None:
            types = ", ".join(f"{len(b)} {b.name}" for b in p.mesh.domain_blocks())
            child(ms, f"{p.mesh.n_nodes} nodes, {types}" + ("" if p.mesh_is_current else "  (out of date)"),
                  ("mesh", None))
        else:
            child(ms, "(not meshed)", ("mesh", None))

    def _fill_checks(self) -> None:
        self.checks.clear()
        style = self.style()
        for level, text in self.project.issues():
            icon = style.standardIcon(QtWidgets.QStyle.SP_DialogApplyButton if level == "ok"
                                      else QtWidgets.QStyle.SP_MessageBoxWarning)
            self.checks.addItem(QtWidgets.QListWidgetItem(icon, text))

    # ------------------------------------------------------------------ helpers
    def _error(self, title: str, exc: BaseException) -> None:
        QtWidgets.QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"{title}: {exc}", 10000)
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, title, str(exc), parent=self)
        box.setDetailedText("".join(traceback.format_exception(exc)))
        box.exec()

    def _busy(self, message: str):
        window = self

        class _Busy:
            def __enter__(self_inner):
                window.statusBar().showMessage(message)
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
                QtWidgets.QApplication.processEvents()

            def __exit__(self_inner, *exc):
                QtWidgets.QApplication.restoreOverrideCursor()
                return False

        return _Busy()

    def _require_model(self) -> bool:
        if not self.project.has_model:
            QtWidgets.QMessageBox.information(self, "No model", "Open a file or create a new shape first.")
            return False
        return True

    def set_selection_mode(self, dim: int) -> None:
        self.mode_actions[dim].setChecked(True)
        self.viewer.set_selection_mode(dim)
        names = {2: "faces", 1: "edges", 0: "points"}
        self.statusBar().showMessage(f"Click {names[dim]} to select them (Ctrl+click to add/remove).", 5000)

    def _after_model_loaded(self) -> None:
        self._close_item_dialog()
        self.refresh(redraw=True, reset_camera=True)
        self.set_selection_mode(1 if self.project.model_dim == 2 else 2)
        p = self.project
        self.statusBar().showMessage(
            f"Loaded {p.name}: {p.model_dim}D, " + ", ".join(
                f"{len(p.entities(d))} {DIM_NAMES[d].lower()}s" for d in range(p.model_dim, -1, -1)), 10000)

    # ------------------------------------------------------------------ file
    def open_file(self, path: str | None = None) -> None:
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open model", "", OPEN_FILE_FILTER)
            if not path:
                return
        p = Path(path)
        if p.suffix.lower() in SOLIDWORKS_EXTENSIONS:
            self._open_sldprt(p)
            return
        try:
            with self._busy(f"Opening {p.name}..."):
                self.project.open(p)
        except Exception as exc:
            self._error("Could not open file", exc)
            self.refresh(redraw=True)
            return
        self._after_model_loaded()

    def _open_sldprt(self, p: Path) -> None:
        from ..cad_import import solidworks_available

        if not solidworks_available():
            self._error("SolidWorks part", RuntimeError(
                "Opening .sldprt files needs SolidWorks installed on this PC. Export the part from "
                "SolidWorks as STEP (File > Save As > STEP AP214) and open the .step file instead."))
            return
        progress = QtWidgets.QProgressDialog(f"Converting {p.name} with SolidWorks (runs in the background, "
                                             "the first time can take a minute)...", None, 0, 0, self)
        progress.setWindowTitle("SolidWorks part")
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        self._thread = QtCore.QThread(self)
        self._worker = _ConvertWorker(p)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)

        def done(step, exc):
            progress.close()
            self._thread.quit()
            self._thread.wait()
            self._thread = None
            if exc is not None:
                self._error("SolidWorks conversion failed", exc)
                return
            try:
                with self._busy(f"Opening {p.name}..."):
                    self.project._load_file(Path(step), display_name=p.name, source=p)
            except Exception as e:
                self._error("Could not open converted part", e)
                return
            self._after_model_loaded()

        self._worker.finished.connect(done)
        self._thread.start()

    def new_shape(self) -> None:
        dlg = NewShapeDialog(self)
        if not dlg.exec():
            return
        kind, params = dlg.shape()
        try:
            with self._busy("Creating shape..."):
                self.project.new_shape(kind, **params)
        except Exception as exc:
            self._error("Could not create shape", exc)
            return
        self._after_model_loaded()

    def open_in_gmsh(self) -> None:
        if not self._require_model():
            return
        import tempfile

        from ..mesh.gmsh_io import open_gui

        import gmsh

        path = Path(tempfile.gettempdir()) / "megn453_fea_model.msh"
        try:
            gmsh.option.setNumber("Mesh.SaveAll", 1)
            gmsh.write(str(path))
            open_gui(path, wait=False)
        except Exception as exc:
            self._error("Gmsh GUI", exc)

    # ------------------------------------------------------------------ fixtures & loads
    def _close_item_dialog(self) -> None:
        if self._open_dialog is not None:
            try:
                self._open_dialog.close()
            except RuntimeError:
                pass
            self._open_dialog = None

    def _show_item_dialog(self, dlg) -> None:
        self._close_item_dialog()
        self._open_dialog = dlg
        self.viewer.selectionChanged.connect(dlg.picker.on_view_selection)
        dlg.previewChanged.connect(lambda sel: self.viewer.highlight(*(sel if sel else (None,))))
        dlg.submitted.connect(self._item_submitted)
        dlg.finished.connect(lambda _r: self._item_dialog_closed(dlg))
        # the dialog's list follows the view, so switch the view to the dimension being edited
        checked = dlg.picker.checked()
        if checked:
            self.set_selection_mode(checked[0])
        dlg.picker.dim_combo.currentIndexChanged.connect(
            lambda _i: self.set_selection_mode(dlg.picker.dim_combo.currentData())
            if dlg.picker.dim_combo.currentData() is not None else None)
        dlg.move(self.geometry().topRight() - QtCore.QPoint(dlg.width() + 40, -90))
        dlg.show()

    def _item_dialog_closed(self, dlg) -> None:
        try:
            self.viewer.selectionChanged.disconnect(dlg.picker.on_view_selection)
        except (RuntimeError, TypeError):
            pass
        if self._open_dialog is dlg:
            self._open_dialog = None
        self.viewer.highlight(None)

    def _item_submitted(self, new, old) -> None:
        if old is None:
            (self.project.fixtures if isinstance(new, Fixture) else self.project.loads).append(new)
        else:
            self.project.replace_item(old, new)
        self.viewer.set_selection(self.viewer.mode, [])
        self.refresh()
        self.statusBar().showMessage(f"{'Updated' if old else 'Added'} {new.name}: {new.describe() if isinstance(new, Load) else new.describe(self.project.ndim)}", 8000)

    def add_fixture(self, fixture: Fixture | None = None) -> None:
        if not self._require_model():
            return
        self._show_item_dialog(FixtureDialog(self.project, fixture if isinstance(fixture, Fixture) else None,
                                             selection=self.viewer.selection, parent=self))

    def add_load(self, load: Load | None = None) -> None:
        if not self._require_model():
            return
        self._show_item_dialog(LoadDialog(self.project, load if isinstance(load, Load) else None,
                                          selection=self.viewer.selection, parent=self))

    def remove_item(self, item) -> None:
        if QtWidgets.QMessageBox.question(self, "Delete", f"Delete {item.name}?") != QtWidgets.QMessageBox.Yes:
            return
        self.project.remove_item(item)
        self.viewer.highlight(None)
        self.refresh()

    # ------------------------------------------------------------------ material, mesh, settings
    def material_library(self) -> None:
        dlg = MaterialLibraryDialog(self.project, self)
        dlg.assigned.connect(lambda m: (self.refresh(), self.statusBar().showMessage(f"Material: {m.name}", 6000)))
        dlg.exec()
        self.refresh()

    def model_settings(self) -> None:
        if not self._require_model():
            return
        if self.project.model_dim != 2:
            QtWidgets.QMessageBox.information(self, "Model settings", "Thickness and plane stress/strain "
                                                                      "only apply to 2D models.")
            return
        dlg = ModelSettingsDialog(self.project, self)
        if dlg.exec():
            t, plane = dlg.values()
            self.project.set_2d_settings(t, plane)
            self.refresh()

    def mesh(self) -> None:
        if not self._require_model():
            return
        dlg = MeshDialog(self.project, self)
        if not dlg.exec():
            return
        try:
            with self._busy("Meshing..."):
                mesh = self.project.generate_mesh(dlg.settings())
        except Exception as exc:
            self._error("Meshing failed", exc)
            return
        self.viewer.set_selection(self.viewer.mode, [])
        self.refresh(redraw=True)
        types = ", ".join(f"{len(b)} {b.name}" for b in mesh.domain_blocks())
        self.statusBar().showMessage(f"Meshed: {mesh.n_nodes} nodes, {types}", 10000)

    # ------------------------------------------------------------------ tree interaction
    def _tree_item(self, it):
        return it.data(0, ROLE_ITEM) if it is not None else None

    def _tree_current(self, current, _previous) -> None:
        data = self._tree_item(current)
        if data and data[0] in ("fixture", "load"):
            self.viewer.highlight(data[1].dim, data[1].tags)
        elif self._open_dialog is None:
            self.viewer.highlight(None)

    def _tree_double_click(self, it, _col) -> None:
        data = self._tree_item(it)
        if not data:
            return
        kind, obj = data
        if kind == "fixture":
            self.add_fixture(obj)
        elif kind == "load":
            self.add_load(obj)
        elif kind == "material":
            self.material_library()
        elif kind == "mesh":
            self.mesh()
        elif kind == "settings":
            self.model_settings()

    def _tree_menu(self, pos) -> None:
        data = self._tree_item(self.tree.itemAt(pos))
        menu = QtWidgets.QMenu(self)
        if data and data[0] in ("fixture", "load"):
            menu.addAction("Edit...", lambda: self._tree_double_click(self.tree.itemAt(pos), 0))
            menu.addAction("Delete", lambda: self.remove_item(data[1]))
        else:
            menu.addAction(self.act_fix)
            menu.addAction(self.act_load)
            menu.addAction(self.act_mat)
            menu.addAction(self.act_mesh)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def eventFilter(self, obj, event) -> bool:
        if obj is self.tree and event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Delete:
            data = self._tree_item(self.tree.currentItem())
            if data and data[0] in ("fixture", "load"):
                self.remove_item(data[1])
                return True
        return super().eventFilter(obj, event)

    def _on_view_selection(self, dim: int, tags: list) -> None:
        if tags:
            ents = {e.tag: e for e in self.project.entities(dim)}
            names = ", ".join(ents[t].label if t in ents else str(t) for t in tags[:4]) + (" ..." if len(tags) > 4 else "")
            self.statusBar().showMessage(f"Selected {names}. Add a fixture or load to use the selection.")
        else:
            self.statusBar().clearMessage()

    # ------------------------------------------------------------------ close
    def closeEvent(self, event) -> None:
        self._close_item_dialog()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self.viewer.close()
        self.project.close()
        super().closeEvent(event)
