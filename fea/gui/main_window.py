"""Main window of the FEA app: toolbar, model tree sidebar, 3D view."""

from __future__ import annotations

import tempfile
import threading
import time
import traceback
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .dialogs import (
    FixtureDialog,
    LoadDialog,
    MeshControlDialog,
    SplitLineDialog,
    MaterialAssignmentDialog,
    MaterialLibraryDialog,
    MathDialog,
    MeshDialog,
    ModelSettingsDialog,
    NewShapeDialog,
    ConvergenceDialog,
    ConvergenceResultsDialog,
    GraphDialog,
    ReportDialog,
    SolveDialog,
    VerificationDialog,
)
from ..beam import beam_summary
from . import app_settings, units
from .project import (DIM_NAMES, OPEN_FILE_FILTER, PROJECT_EXTENSION, SOLIDWORKS_EXTENSIONS, STL_EXTENSIONS,
                      STL_UNITS, Fixture, Load, MaterialAssignment, MeshControl, Project, SplitLine, stl_size)
from .viewer import (COLOR_CONTROL, COLOR_FIXTURE, COLOR_LOAD, COLOR_SCHEMES, COLOR_SPLIT, ModelViewer,
                     auto_scale)

#: sidebar item kinds that can be edited and deleted
_EDITABLE = ("fixture", "load", "split", "control", "bodymat")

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


class JobCancelled(Exception):
    """The user stopped waiting for a background job (see :meth:`MainWindow._run_job`)."""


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
        self.showing_results = False
        self._scale: float | None = None
        self._thread: QtCore.QThread | None = None
        self._ask_to_save = not off_screen      # "save changes?" when a model would be replaced / closed
        self._ask_stl_unit = not off_screen     # hidden windows (tests) take the unit system's default
        self._job_dialog = None                 # progress dialog of a running background job
        self._section_timer = QtCore.QTimer(self)
        self._section_timer.setSingleShot(True)
        self._section_timer.setInterval(60)
        self._section_timer.timeout.connect(self._show_results)
        self._build_actions()
        self._build_sidebar()
        self.statusBar().showMessage("Open a model or create a new shape to begin.")
        self.viewer.selectionChanged.connect(self._on_view_selection)
        self.viewer.probed.connect(self._on_probe)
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
                               "Open a saved project (.feaproj) or a STEP, IGES, SolidWorks part, STL, "
                               "Gmsh .geo/.msh file")
        self.act_save = action("Save", self.save_project, _icon_from_text("↓", "#5a6270"), "Ctrl+S",
                               "Save the project (geometry, split lines, fixtures, loads, material, mesh "
                               "settings) to a .feaproj file")
        self.act_save_as = action("Save as...", lambda: self.save_project(ask=True), shortcut="Ctrl+Shift+S",
                                  tip="Save the project to a new .feaproj file")
        style = self.style()
        self.act_undo = action("Undo", self.undo, style.standardIcon(QtWidgets.QStyle.SP_ArrowBack), "Ctrl+Z",
                               "Undo the last change")
        self.act_redo = action("Redo", self.redo, style.standardIcon(QtWidgets.QStyle.SP_ArrowForward), "Ctrl+Y",
                               "Redo the change that was undone")
        self.act_redo.setShortcuts([QtGui.QKeySequence("Ctrl+Y"), QtGui.QKeySequence("Ctrl+Shift+Z")])
        self.act_control = action("Mesh control...", self.add_mesh_control, _icon_from_text("#", COLOR_CONTROL),
                                  "Ctrl+Shift+G", "Smaller elements on chosen points, edges or faces")
        self.act_picture = action("Save picture...", self.save_picture, shortcut="Ctrl+P",
                                  tip="Save the 3D view as a PNG / JPG picture")
        self.act_report = action("Save report...", self.save_report, shortcut="Ctrl+Shift+R",
                                 tip="Save an analysis report (PDF or HTML) with the model, loads, results "
                                     "and checks")
        self.act_new = action("New shape...", self.new_shape, _icon_from_text("N", "#5a6270"), "Ctrl+N",
                              "Create a rectangle, plate with hole, box or cylinder")
        self.act_split = action("Split line", self.add_split_line, _icon_from_text("/", COLOR_SPLIT), "Ctrl+K",
                                "Divide faces (2D: edges) with a plane or a circle, so a fixture or load "
                                "can act on part of a face")
        self.act_fix = action("Add fixture", self.add_fixture, _icon_from_text("F", COLOR_FIXTURE), "Ctrl+F",
                              "Fix points, edges or faces")
        self.act_load = action("Add load", self.add_load, _icon_from_text("L", COLOR_LOAD), "Ctrl+L",
                               "Apply a force, pressure or traction")
        self.act_mat = action("Material library", self.material_library, _icon_from_text("M", "#6a4ce2"),
                              "Ctrl+M", "Browse materials and assign one to the model")
        self.act_bodymat = action("Material of bodies...", self.add_body_material, _icon_from_text("M", "#9b7ff0"),
                                  "Ctrl+Shift+M", "Give some bodies (volumes; 2D: faces) their own material - "
                                                  "for parts made of several bonded pieces")
        self.act_export = action("Export results...", self.export_results, shortcut="Ctrl+E",
                                 tip="Save the results per node as a CSV table (Excel, MATLAB) or a ParaView "
                                     ".vtu file")
        self.act_math = action("Show the math...", self.show_math,
                               tip="The steps of the solve with this model's numbers: D, B, kₑ, K, F, "
                                   "K u = F, strain, stress and reactions")
        self.act_mesh = action("Mesh", self.mesh, _icon_from_text("#", "#008a17"), "Ctrl+G",
                               "Generate the finite-element mesh")
        self.act_solve = action("Solve", self.solve, _icon_from_text("S", "#f47230"), "F5",
                                "Run the static analysis and show the results")
        self.act_conv = action("Convergence", self.convergence, _icon_from_text("C", "#00b894"), "F6",
                               "Automatic mesh convergence: refine and re-solve until results settle")
        self.act_reset = action("Reset view", self.viewer.reset_view, _icon_from_text("R", "#5a6270"), "R",
                                "Fit the model in the view")
        for a in (self.act_open, self.act_new, self.act_save):
            tb.addAction(a)
        for a in (self.act_undo, self.act_redo):      # icons only: their text names the change
            tb.addAction(a)
            tb.widgetForAction(a).setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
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
        for a in (self.act_split, self.act_fix, self.act_load, self.act_mat, self.act_mesh, self.act_solve,
                  self.act_conv):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.act_reset)

        m = self.menuBar().addMenu("&File")
        m.addAction(self.act_open)
        self.recent_menu = m.addMenu("Open recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self._fill_recent_menu()
        m.addAction(self.act_new)
        m.addAction(self.act_save)
        m.addAction(self.act_save_as)
        self.act_save_results = QtGui.QAction("Save mesh and results in project files", self, checkable=True)
        self.act_save_results.setToolTip("Opening the project then restores the mesh and solves it again, "
                                         "so the results are back without meshing and solving by hand "
                                         "(bigger files)")
        self.act_save_results.setChecked(bool(app_settings.value("save_results", False, bool)))
        self.act_save_results.toggled.connect(lambda on: app_settings.set_value("save_results", bool(on)))
        m.addAction(self.act_save_results)
        m.addSeparator()
        m.addAction(self.act_picture)
        m.addAction(self.act_report)
        m.addAction(self.act_export)
        m.addSeparator()
        m.addAction(action("Open in Gmsh GUI", self.open_in_gmsh, tip="Inspect the model in Gmsh's own window"))
        m.addSeparator()
        m.addAction(action("Exit", self.close, shortcut="Ctrl+Q"))
        m = self.menuBar().addMenu("&Edit")
        m.addAction(self.act_undo)
        m.addAction(self.act_redo)
        m = self.menuBar().addMenu("&Model")
        for a in (self.act_split, self.act_fix, self.act_load, self.act_mat, self.act_bodymat, self.act_mesh,
                  self.act_control, self.act_solve, self.act_conv):
            m.addAction(a)
        m.addAction(action("2D settings (thickness)...", self.model_settings))
        m = self.menuBar().addMenu("&View")
        m.addAction(self.act_reset)
        for dim in (2, 1, 0):
            m.addAction(self.mode_actions[dim])
        m.addSeparator()
        um = m.addMenu("Units")
        hm = self.menuBar().addMenu("&Help")
        hm.addAction(action("Verification benchmarks...", self.verification,
                            tip="Solve problems with known answers and compare (python -m fea verify)"))
        hm.addAction(self.act_math)
        self.units_group = QtGui.QActionGroup(self)
        self.unit_actions = {}
        for key, label in units.SYSTEMS.items():
            a = QtGui.QAction(label, self, checkable=True)
            a.setChecked(units.system() == key)
            a.triggered.connect(lambda _c=False, k=key: self.set_units(k))
            self.units_group.addAction(a)
            self.unit_actions[key] = a
            um.addAction(a)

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
        layout.addWidget(self._build_results_panel())
        dock.setWidget(w)
        dock.setMinimumWidth(310)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)

    def _build_results_panel(self) -> QtWidgets.QGroupBox:
        box = QtWidgets.QGroupBox("Results view")
        form = QtWidgets.QFormLayout(box)
        self.field_combo = QtWidgets.QComboBox()
        self.field_combo.currentTextChanged.connect(lambda _t: self._show_results())
        self.deformed = QtWidgets.QCheckBox("Deformed shape")
        self.deformed.setChecked(True)
        self.deformed.toggled.connect(lambda _c: self._show_results())
        self.scale_spin = QtWidgets.QDoubleSpinBox()
        self.scale_spin.setRange(0.0, 1e9)
        self.scale_spin.setDecimals(3)
        self.scale_spin.setKeyboardTracking(False)
        self.scale_spin.setPrefix("x ")
        self.scale_spin.valueChanged.connect(self._scale_changed)
        self.edges_box = QtWidgets.QCheckBox("Mesh edges")
        self.edges_box.setChecked(True)
        self.edges_box.toggled.connect(lambda _c: self._show_results())
        self.minmax_box = QtWidgets.QCheckBox("Min / max labels")
        self.minmax_box.setChecked(True)
        self.minmax_box.toggled.connect(lambda _c: self._show_results())
        self.colors_combo = QtWidgets.QComboBox()
        for key, label in COLOR_SCHEMES.items():
            self.colors_combo.addItem(label, key)
        self.colors_combo.currentIndexChanged.connect(lambda _i: self._show_results())
        # section view (3D): cut the part with a plane to see inside
        self.section_box = QtWidgets.QCheckBox("Section")
        self.section_box.setToolTip("Cut the part with a plane to see the results inside (3D)")
        self.section_axis = QtWidgets.QComboBox()
        self.section_axis.addItems(["X", "Y", "Z"])
        self.section_flip = QtWidgets.QCheckBox("Flip")
        self.section_flip.setToolTip("Keep the other side of the cut")
        self.section_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.section_slider.setRange(0, 200)
        self.section_slider.setValue(100)
        self.section_label = QtWidgets.QLabel()
        self.section_label.setMinimumWidth(80)
        self.section_box.toggled.connect(lambda _c: self._section_changed())
        self.section_axis.currentIndexChanged.connect(lambda _i: self._section_changed())
        self.section_flip.toggled.connect(lambda _c: self._section_changed())
        self.section_slider.valueChanged.connect(lambda _v: self._section_changed())
        sec_top = QtWidgets.QHBoxLayout()
        sec_top.addWidget(self.section_box)
        sec_top.addWidget(self.section_axis)
        sec_top.addWidget(self.section_flip)
        sec_top.addStretch(1)
        sec_row = QtWidgets.QHBoxLayout()
        sec_row.addWidget(self.section_slider, 1)
        sec_row.addWidget(self.section_label)
        self.section_widgets = (self.section_axis, self.section_flip, self.section_slider, self.section_label)
        # probe: click the part to read the values there
        self.probe_btn = QtWidgets.QPushButton("Probe")
        self.probe_btn.setCheckable(True)
        self.probe_btn.setToolTip("Then click the part to read the result there (nearest node)")
        self.probe_btn.toggled.connect(self._probe_toggled)
        clear = QtWidgets.QPushButton("Clear")
        clear.setToolTip("Remove all probes")
        clear.clicked.connect(self._clear_probes)
        probe_row = QtWidgets.QHBoxLayout()
        probe_row.addWidget(self.probe_btn)
        probe_row.addWidget(clear)
        self.probe_list = QtWidgets.QListWidget()
        self.probe_list.setMaximumHeight(78)
        self.probe_list.setVisible(False)
        self.probe_list.setContextMenuPolicy(QtCore.Qt.ActionsContextMenu)
        copy = QtGui.QAction("Copy all", self.probe_list)
        copy.triggered.connect(lambda: QtWidgets.QApplication.clipboard().setText(
            "\n".join(self.probe_list.item(i).text() for i in range(self.probe_list.count()))))
        self.probe_list.addAction(copy)
        export_row = QtWidgets.QHBoxLayout()
        pic = QtWidgets.QPushButton("Picture...")
        pic.setToolTip("Save the view as a picture")
        pic.clicked.connect(self.save_picture)
        rep_btn = QtWidgets.QPushButton("Report...")
        rep_btn.setToolTip("Save an analysis report (PDF or HTML)")
        rep_btn.clicked.connect(self.save_report)
        data_btn = QtWidgets.QPushButton("Data...")
        data_btn.setToolTip("Save the results per node: CSV table or ParaView .vtu")
        data_btn.clicked.connect(lambda: self.export_results())
        export_row.addWidget(QtWidgets.QLabel("Save:"))
        export_row.addWidget(pic)
        export_row.addWidget(rep_btn)
        export_row.addWidget(data_btn)
        row = QtWidgets.QHBoxLayout()
        self.view_btn = QtWidgets.QPushButton("Model view")
        self.view_btn.clicked.connect(self._toggle_view)
        report = QtWidgets.QPushButton("Solver report...")
        report.clicked.connect(self.show_report)
        graph = QtWidgets.QPushButton("Graph...")
        graph.setToolTip("Displacement (or any result) along the part")
        graph.clicked.connect(self.show_graph)
        math_btn = QtWidgets.QPushButton("Math...")
        math_btn.setToolTip("Show the math: the steps of the solve with this model's numbers")
        math_btn.clicked.connect(self.show_math)
        row.addWidget(self.view_btn)
        row.addWidget(graph)
        row.addWidget(report)
        row.addWidget(math_btn)
        form.addRow("Show", self.field_combo)
        form.addRow("Colors", self.colors_combo)
        scale_row = QtWidgets.QHBoxLayout()
        scale_row.addWidget(self.scale_spin, 1)
        self.anim_btn = QtWidgets.QPushButton("Animate")
        self.anim_btn.setCheckable(True)
        self.anim_btn.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MediaPlay))
        self.anim_btn.setToolTip("Swing between the undeformed and the deformed shape")
        self.anim_btn.toggled.connect(self._animate_toggled)
        scale_row.addWidget(self.anim_btn)
        form.addRow(self.deformed, scale_row)
        form.addRow(self.edges_box, self.minmax_box)
        form.addRow(sec_top)
        form.addRow(sec_row)
        form.addRow(probe_row)
        form.addRow(self.probe_list)
        form.addRow(export_row)
        form.addRow(row)
        box.setVisible(False)
        self.results_box = box
        return box

    # ------------------------------------------------------------------ refresh
    def refresh(self, *, redraw: bool = False, reset_camera: bool = False) -> None:
        p = self.project
        has = p.has_model
        for a in (self.act_split, self.act_fix, self.act_load, self.act_mat, self.act_mesh, self.act_solve,
                  self.act_conv, self.act_reset, self.act_save, self.act_save_as, self.act_picture,
                  self.act_control, self.act_bodymat):
            a.setEnabled(has)
        self.act_control.setEnabled(has and not p.is_mesh_only)
        self.act_report.setEnabled(p.result_is_current)
        self.act_export.setEnabled(p.result_is_current)
        self.act_math.setEnabled(p.result_is_current)
        self.act_undo.setEnabled(p.can_undo)
        self.act_redo.setEnabled(p.can_redo)
        self.act_undo.setText(f"Undo {p.undo_text()}" if p.can_undo else "Undo")
        self.act_redo.setText(f"Redo {p.redo_text()}" if p.can_redo else "Redo")
        self.act_undo.setToolTip(self.act_undo.text() + " (Ctrl+Z)")
        self.act_redo.setToolTip(self.act_redo.text() + " (Ctrl+Y)")
        if self.showing_results and not p.result_is_current:
            self.showing_results = False      # the model changed: back to the model view
            redraw = True
        for a in self.mode_actions.values():
            a.setEnabled(has)
        if self.showing_results:
            self._show_results()
        elif redraw:
            self.viewer.set_project(p, reset_camera=reset_camera)
        else:
            self.viewer.refresh_annotations()
        self.results_box.setVisible(p.result_is_current)
        self.view_btn.setText("Model view" if self.showing_results else "Results view")
        three_d = p.result_is_current and p.result.mesh.dim == 3
        self.section_box.setEnabled(three_d)
        for w in self.section_widgets:
            w.setEnabled(three_d and self.section_box.isChecked())
        if not self.showing_results and self.probe_btn.isChecked():
            self.probe_btn.setChecked(False)
        if self.anim_btn.isChecked() and not (self.showing_results and self.viewer.can_animate):
            self.anim_btn.setChecked(False)
        self._fill_tree()
        self._fill_checks()
        name = p.project_path.name if p.project_path is not None else p.name
        self.setWindowTitle(f"MEGN453 FEA - {name}{' *' if p.is_modified else ''}" if has else "MEGN453 FEA")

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
            ext = units.to_display(hi - lo, "length")
            child(model, f"{p.model_dim}D, size {ext[0]:.4g} × {ext[1]:.4g}"
                         + (f" × {ext[2]:.4g}" if p.model_dim == 3 else "") + f" {units.unit('length')}",
                  ("model", None))
            counts = ", ".join(f"{len(p.entities(d))} {DIM_NAMES[d].lower()}s" for d in range(p.model_dim, -1, -1))
            child(model, counts, ("model", None))
            if p.model_dim == 2:
                child(model, f"Thickness {units.fmt(p.thickness, 'length', 6)}, plane {p.plane}", ("settings", None),
                      "Double-click to change")
        else:
            child(model, "(no model)")
        if p.split_lines:
            sp = section(f"Split lines ({len(p.split_lines)})", _icon_from_text("/", COLOR_SPLIT))
            for item in p.split_lines:
                child(sp, f"{item.name}: {item.describe()}", ("split", item), "Double-click to edit, Delete to remove")
        mat = section("Material", _icon_from_text("M", "#6a4ce2"))
        if p.material:
            m = p.material
            child(mat, m.name, ("material", None))
            S = units.unit("stress")
            child(mat, f"E = {units.to_display(m.E, 'stress'):,.0f} {S}, ν = {m.nu:g}", ("material", None))
            child(mat, f"G = {units.to_display(m.G, 'stress'):,.0f} {S}, "
                       f"Sy = {units.to_display(m.yield_strength, 'stress'):,.0f} {S}", ("material", None))
        elif p.has_model and p.bodies() and all(b.tag in p.materials_by_body() for b in p.bodies()):
            child(mat, "(every body has its own material)", ("material", None))
        else:
            child(mat, "(none - double-click to choose)", ("material", None))
        for ma in p.material_assignments:
            c = child(mat, f"{ma.name}: {ma.describe()}", ("bodymat", ma), "Double-click to edit, Delete to remove")
            c.setIcon(0, _icon_from_text("M", "#9b7ff0"))
        fx = section(f"Fixtures ({len(p.fixtures)})", _icon_from_text("F", COLOR_FIXTURE))
        for f in p.fixtures:
            child(fx, f"{f.name}: {f.describe(p.ndim)}", ("fixture", f), "Double-click to edit, Delete to remove")
        ld = section(f"Loads ({len(p.loads)})", _icon_from_text("L", COLOR_LOAD))
        for item in p.loads:
            child(ld, f"{item.name}: {item.describe()}", ("load", item), "Double-click to edit, Delete to remove")
        if p.gravity_on:
            child(ld, f"Gravity {units.fmt(p.gravity_magnitude, 'acceleration', 4)}", ("options", None),
                  "Set in the Solve dialog (double-click)")
        if p.delta_T:
            child(ld, f"Temperature change ΔT = {units.fmt(p.delta_T, 'temperature_change', 4)}", ("options", None),
                  "Set in the Solve dialog (double-click)")
        ms = section("Mesh", _icon_from_text("#", "#008a17"))
        s = p.mesh_settings
        size = units.fmt(s.size, "length", 6) if s.size else \
            (f"auto ({units.fmt(p.default_mesh_size(), 'length', 4)})" if p.has_model else "auto")
        child(ms, f"Size {size}, {'quadratic' if s.order == 2 else 'linear'}"
                  + (", quads" if s.quads and p.model_dim == 2 else ""), ("mesh", None))
        for mc in p.mesh_controls:
            c = child(ms, f"{mc.name}: {mc.describe()}", ("control", mc), "Double-click to edit, Delete to remove")
            c.setIcon(0, _icon_from_text("#", COLOR_CONTROL))
        if p.mesh is not None:
            if p.mesh_note:
                child(ms, f"Mesh from {p.mesh_note}", ("convergence", None))
            types = ", ".join(f"{len(b)} {b.name}" for b in p.mesh.domain_blocks())
            child(ms, f"{p.mesh.n_nodes} nodes, {types}" + ("" if p.mesh_is_current else "  (out of date)"),
                  ("mesh", None))
        else:
            child(ms, "(not meshed)", ("mesh", None))
        rs = section("Results", _icon_from_text("S", "#f47230"))
        if p.result is None:
            child(rs, "(not solved - Solve button)", ("results", None))
        else:
            r = p.result
            stale = "" if p.result_is_current else "  (out of date)"
            d, _ = r.peak("Displacement magnitude")
            vm, _ = r.peak("von Mises stress")
            fos, _ = r.peak("Factor of safety")
            pr = r.principal
            child(rs, f"Max displacement {units.fmt(d, 'length')}{stale}", ("results", "Displacement magnitude"))
            child(rs, f"Max von Mises {units.fmt(vm, 'stress')}", ("results", "von Mises stress"))
            child(rs, f"Min factor of safety {fos:.3g}" + ("  (YIELDS)" if fos < 1 else ""),
                  ("results", "Factor of safety"))
            child(rs, f"σ1 max {units.fmt(pr[:, 0].max(), 'stress')}, σ3 min {units.fmt(pr[:, 2].min(), 'stress')}",
                  ("results", "Max principal stress (σ1)"))
            self._beam_results(rs, r, child)
            R = units.to_display(r.reactions.sum(axis=0), "force")
            child(rs, "Reactions ΣR = (" + ", ".join(f"{x:.4g}" for x in R) + f") {units.unit('force')}",
                  ("report", None))
            if p.convergence is not None and p.result_is_current:
                st = p.convergence
                child(rs, ("✓ Converged" if st.converged else "⚠ Not converged") + f" in {len(st.steps)} meshes",
                      ("convergence", None), st.reason)
            ok = r.checks["global"] < 1e-8 and r.checks["nodal"] < 1e-8
            child(rs, ("✓" if ok else "⚠") + f" Equilibrium (residual {max(r.checks['global'], r.checks['nodal']):.1e})",
                  ("report", None), "Double-click for the full solver report")

    @staticmethod
    def _beam_results(parent, r, child) -> None:
        """Beam results under "Results": the model cut across its longest side (see fea.beam)."""
        try:
            b = beam_summary(r)
        except Exception as exc:                       # never let these hide the other results
            child(parent, "Beam results: not available", None, str(exc))
            return
        ax = b.axis_name
        nodes = r.mesh.nodes[:, : r.ndim]
        axis_note = (f"The model is cut across its longest side ({ax}) between every two node "
                     f"positions, as for a beam along {ax}.")

        def where(node: int) -> str:
            xyz = units.to_display(nodes[node], "length")
            return "(" + ", ".join(f"{v:.4g}" for v in xyz) + f") {units.unit('length')}"

        def plain(value: float, quantity: str) -> str:  # 24999.9 N·mm, not 2.5e+04 N·mm
            v = abs(units.to_display(value, quantity))
            return units.fmt(value, quantity, min(7, max(4, len(f"{v:.0f}"))))

        m, m_at = b.max_moment
        v, v_at = b.max_shear
        at = lambda s: f"{ax} = {units.fmt(s, 'length')}"
        child(parent, f"Max bending moment {plain(m, 'moment')}", None,
              f"Largest bending moment, at {at(m_at)}. From the internal forces beyond each cut "
              f"(equilibrium of one side). {axis_note}")
        child(parent, f"Max shear force {plain(v, 'force')}", None,
              f"Largest shear force (the force across the beam, perpendicular to {ax}), at {at(v_at)}. "
              f"{axis_note}")
        sx = "σ" + 2 * ax.lower()
        child(parent, f"Max bending stress ({sx}) {units.fmt(b.bending_stress, 'stress')}",
              ("results", b.bending_stress_field),
              f"Largest normal stress along {ax} ({sx}, bending plus any axial part) at "
              f"{where(b.bending_stress_node)}. Double-click to show {sx}.")
        src = r.nodal_stress[None] if r.material_stress is None else r.material_stress
        stress = np.abs(src[:, b.shear_stress_node]).max(axis=0)       # each component's size there
        comps = {0: ("XY", "XZ"), 1: ("XY", "YZ"), 2: ("XZ", "YZ")}[b.axis]
        main = max(comps, key=lambda c: abs(stress[["XX", "YY", "ZZ", "YZ", "XZ", "XY"].index(c)]))
        tau = " and ".join("τ" + c.lower() for c in comps) if r.ndim == 3 else "τxy"
        child(parent, f"Max transverse shear stress {units.fmt(b.shear_stress, 'stress')}",
              ("results", f"Stress {main if r.ndim == 3 else 'XY'}"),
              f"Largest shear stress on a cross-section ({tau} combined) at {where(b.shear_stress_node)}. "
              "Double-click to show the larger component.")
        ex = "ε" + 2 * ax.lower()
        child(parent, f"Max axial strain ({ex}) {b.axial_strain:.4g}", ("results", b.axial_strain_field),
              f"Largest strain along {ax} at {where(b.axial_strain_node)}. Double-click to show {ex}.")
        child(parent, f"Max shear strain (γmax) {b.shear_strain:.4g}", None,
              f"Largest engineering shear strain γmax = ε1 − ε3 (from the principal strains) at "
              f"{where(b.shear_strain_node)}.")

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

    def _run_job(self, label: str, fn, *, title: str, cancel: str | None = None, maximum: int = 0):
        """Run ``fn(state)`` in a worker thread while a progress dialog shows the elapsed time.

        The window stays responsive (it redraws) but takes no input. ``fn`` may set
        ``state.message`` and ``state.value`` (0..``maximum``) and should look at
        ``state.cancelled``. ``cancel``: None (no Cancel button), "stop" (``fn`` stops by itself
        when cancelled; its return value is used) or "abandon" (stop waiting at once and raise
        :class:`JobCancelled`; the thread finishes in the background and its result is thrown
        away, so ``fn`` must not change the model). ``fn``'s exceptions are raised here.
        Only one job runs at a time, and the GUI does not call Gmsh while it runs.
        """
        state = SimpleNamespace(message=label, value=0, cancelled=False, done=False, result=None, exc=None)

        def work():
            try:
                state.result = fn(state)
            except BaseException as exc:           # noqa: BLE001 - handed to the GUI thread
                state.exc = exc
            finally:
                state.done = True

        thread = threading.Thread(target=work, name="fea-job", daemon=True)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        self.statusBar().showMessage(label)
        try:
            thread.start()
            thread.join(0.2)                       # short jobs finish without a dialog flashing up
            if not state.done:
                self._wait_for_job(state, label, title, cancel, maximum)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if not state.done:
            raise JobCancelled(f"{title} cancelled")
        if state.exc is not None:
            raise state.exc
        return state.result

    def _wait_for_job(self, state, label: str, title: str, cancel: str | None, maximum: int) -> None:
        dlg = QtWidgets.QProgressDialog(label, "Stop" if cancel == "stop" else "Cancel", 0, maximum, self)
        if cancel is None:
            dlg.setCancelButton(None)
        dlg.setWindowTitle(title)
        dlg.setWindowModality(QtCore.Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setAutoReset(False)
        dlg.setMinimumWidth(420)
        if self.testAttribute(QtCore.Qt.WA_DontShowOnScreen):
            dlg.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)     # hidden window: hidden dialog
        self._job_dialog = dlg
        loop = QtCore.QEventLoop(self)
        start = time.monotonic()

        def cancelled():
            state.cancelled = True
            if cancel == "abandon":
                loop.quit()
            else:                                  # keep showing that it is finishing the current step
                dlg.setCancelButton(None)
                dlg.show()

        def tick():
            if state.done:
                loop.quit()
                return
            text = "Stopping after this step..." if state.cancelled else state.message
            dlg.setLabelText(f"{text}\n\n{time.monotonic() - start:.0f} s")
            if maximum:
                dlg.setValue(min(int(state.value), maximum))

        dlg.canceled.connect(cancelled)
        timer = QtCore.QTimer(self)
        timer.setInterval(100)
        timer.timeout.connect(tick)
        tick()
        dlg.show()
        timer.start()
        try:
            loop.exec()
        finally:
            timer.stop()
            dlg.close()
            dlg.deleteLater()
            self._job_dialog = None

    def verification(self) -> None:
        """Run the verification benchmarks in a separate process (they build their own models, so
        the open model is not touched) and show the comparison table."""
        import json
        import os
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""))

        def work(_state):
            proc = subprocess.run([sys.executable, "-m", "fea", "verify", "--json"], cwd=str(root), env=env,
                                  capture_output=True, timeout=900,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode not in (0, 1):
                tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-3:]
                raise RuntimeError("the benchmarks did not run: " + " / ".join(tail))
            return json.loads(proc.stdout.decode("utf-8"))

        try:
            checks = self._run_job("Solving the verification benchmarks...", work, title="Verification",
                                   cancel="abandon")
        except JobCancelled:
            return
        except Exception as exc:
            self._error("Verification", exc)
            return
        n_ok = sum(c["passed"] for c in checks)
        self.statusBar().showMessage(f"Verification: {n_ok} of {len(checks)} checks passed", 10000)
        self._last_verification = checks
        dlg = VerificationDialog(checks, self)
        if self.testAttribute(QtCore.Qt.WA_DontShowOnScreen):
            dlg.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)
            dlg.show()
            self._verification_dialog = dlg
            return
        dlg.exec()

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
        self.showing_results = False
        self.viewer.clear_probes()
        self.probe_list.clear()
        self.refresh(redraw=True, reset_camera=True)
        self.set_selection_mode(1 if self.project.model_dim == 2 else 2)
        p = self.project
        self.statusBar().showMessage(
            f"Loaded {p.name}: {p.model_dim}D, " + ", ".join(
                f"{len(p.entities(d))} {DIM_NAMES[d].lower()}s" for d in range(p.model_dim, -1, -1)), 10000)

    # ------------------------------------------------------------------ file
    def _maybe_save(self) -> bool:
        """Offer to save unsaved changes; False if the user cancelled."""
        p = self.project
        if not self._ask_to_save or not p.is_modified or self.testAttribute(QtCore.Qt.WA_DontShowOnScreen):
            return True                  # (a hidden window - tests, smoke test - never asks)
        name = p.project_path.name if p.project_path is not None else p.name
        answer = QtWidgets.QMessageBox.question(
            self, "Save changes?", f"Save the changes to {name} first?",
            QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Save)
        if answer == QtWidgets.QMessageBox.Cancel:
            return False
        if answer == QtWidgets.QMessageBox.Save:
            return self.save_project()
        return True

    def save_project(self, ask: bool = False) -> bool:
        """Save to the current .feaproj file (or ask for one). Returns True when saved."""
        p = self.project
        if not self._require_model():
            return False
        path = p.project_path
        if ask or path is None:
            start = str(path or Path.home() / (Path(p.name).stem + PROJECT_EXTENSION))
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project", start,
                                                            f"FEA project (*{PROJECT_EXTENSION})")
            if not path:
                return False
        try:
            with self._busy("Saving project..."):
                saved = p.save_project(path, include_results=self.act_save_results.isChecked())
        except Exception as exc:
            self._error("Could not save project", exc)
            return False
        self._remember_file(saved)
        self.refresh()
        self.statusBar().showMessage(f"Saved {saved}", 8000)
        return True

    def _remember_file(self, path) -> None:
        try:
            app_settings.add_recent_file(path)
        except Exception:                    # settings are a convenience: never fail an open / save
            pass
        self._fill_recent_menu()

    def _fill_recent_menu(self) -> None:
        menu = self.recent_menu
        menu.clear()
        try:
            files = app_settings.recent_files()
        except Exception:
            files = []
        for i, f in enumerate(files):
            a = menu.addAction(f"&{i + 1}  {Path(f).name}")
            a.setToolTip(f)
            a.setStatusTip(f)
            a.triggered.connect(lambda _c=False, f=f: self.open_file(f))
        if not files:
            menu.addAction("(no recent files)").setEnabled(False)
        menu.addSeparator()
        clear = menu.addAction("Clear list")
        clear.setEnabled(bool(files))
        clear.triggered.connect(self._clear_recent)

    def _clear_recent(self) -> None:
        app_settings.clear_recent_files()
        self._fill_recent_menu()

    def open_file(self, path: str | None = None, *, stl_unit: str | None = None) -> None:
        if not self._maybe_save():
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open model or project", "", OPEN_FILE_FILTER)
            if not path:
                return
        p = Path(path)
        if p.suffix.lower() in SOLIDWORKS_EXTENSIONS:
            self._open_sldprt(p)
            return
        if p.suffix.lower() in STL_EXTENSIONS and stl_unit is None:
            stl_unit = self._choose_stl_unit(p)
            if stl_unit is None:
                return
        try:
            with self._busy(f"Opening {p.name}..."):
                self.project.open(p, stl_unit=stl_unit or "mm")
        except Exception as exc:
            self._error("Could not open file", exc)
            self.refresh(redraw=True)
            return
        self._after_model_loaded()
        self._remember_file(p)
        if p.suffix.lower() in STL_EXTENSIONS and self.project.stl_unit != "mm":
            self.statusBar().showMessage(f"{p.name}: STL numbers read as {self.project.stl_unit}, "
                                         "scaled to mm.", 10000)
        if p.suffix.lower() == PROJECT_EXTENSION:
            self._sync_unit_actions()
            note = f"  ({self.project.geometry_note})" if self.project.geometry_note else ""
            if self.project.result_is_current:
                self._show_new_result(self.project.result)
                self.statusBar().showMessage(f"Opened project {p.name} with its mesh and results.{note}", 12000)
            else:
                self.statusBar().showMessage(f"Opened project {p.name}. Mesh and solve to see results.{note}",
                                             12000)

    def _choose_stl_unit(self, p: Path) -> str | None:
        """Ask what unit the numbers in an STL file are in (STL stores none); None: cancelled."""
        default = "in" if units.is_us() else "mm"
        if not self._ask_stl_unit or self.testAttribute(QtCore.Qt.WA_DontShowOnScreen):
            return default
        try:
            size = stl_size(p)
        except Exception:                      # let Gmsh report the problem when opening
            return default
        names = {"mm": "millimetres", "cm": "centimetres", "m": "metres", "in": "inches"}
        raw = " × ".join(f"{v:.4g}" for v in size)
        items, keys = [], []
        for key, k in STL_UNITS.items():
            mm = size * k
            shown = " × ".join(f"{units.to_display(v, 'length'):.4g}" for v in mm)
            items.append(f"{names[key]}: part is {shown} {units.unit('length')}")
            keys.append(key)
        choice, ok = QtWidgets.QInputDialog.getItem(
            self, "STL units",
            f"STL files store no units. {p.name} measures {raw} in its own numbers.\n"
            "What unit was the part exported in?", items, keys.index(default), False)
        if not ok:
            return None
        return keys[items.index(choice)]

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
            self._remember_file(p)

        self._worker.finished.connect(done)
        self._thread.start()

    def new_shape(self) -> None:
        if not self._maybe_save():
            return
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
        if hasattr(dlg, "locationModeChanged"):          # load dialog: "point anywhere on the part"
            def location_mode(on, d=dlg):
                self.viewer.location_mode = bool(on)
                if on:
                    self.statusBar().showMessage(getattr(d, "pick_prompt",
                                                         "Click the point on the part where the force acts."))
            dlg.locationModeChanged.connect(location_mode)
            self.viewer.locationPicked.connect(dlg.set_location)
        dlg.previewChanged.connect(lambda sel: self.viewer.highlight(*(sel if sel else (None,))))
        dlg.submitted.connect(self._item_submitted)
        dlg.finished.connect(lambda _r: self._item_dialog_closed(dlg))
        # the dialog's list follows the view, so the view picks the kind of entity the list shows
        # (also when the list switches, e.g. to faces only for a roller or pressure)
        self._follow_picker_dim(dlg)
        dlg.picker.changed.connect(lambda d=dlg: self._follow_picker_dim(d))
        dlg.move(self.geometry().topRight() - QtCore.QPoint(dlg.width() + 40, -90))
        dlg.show()

    def _follow_picker_dim(self, dlg) -> None:
        checked = dlg.picker.checked()
        if not checked or checked[0] == self.viewer.mode or checked[0] not in self.mode_actions:
            return          # (volumes are picked through their faces, edges or points)
        dim, tags = checked
        self.set_selection_mode(dim)          # (clears the view selection, which the list follows)
        dlg.picker.set_checked(dim, tags)
        self.viewer.set_selection(dim, tags)

    def _item_dialog_closed(self, dlg) -> None:
        try:
            self.viewer.selectionChanged.disconnect(dlg.picker.on_view_selection)
        except (RuntimeError, TypeError):
            pass
        if hasattr(dlg, "set_location"):
            try:
                self.viewer.locationPicked.disconnect(dlg.set_location)
            except (RuntimeError, TypeError):
                pass
        self.viewer.location_mode = False
        self.viewer.show_pick_marker(None)
        if self._open_dialog is dlg:
            self._open_dialog = None
        self.viewer.highlight(None)

    def _item_submitted(self, new, old) -> None:
        split = isinstance(new, SplitLine)
        try:
            if split:
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            if old is None:
                self.project.add_item(new)
            else:
                self.project.replace_item(old, new)
        except Exception as exc:
            self._error("Split line" if split else "Edit", exc)
            self.refresh(redraw=split)
            return
        finally:
            if split:
                QtWidgets.QApplication.restoreOverrideCursor()
        self.viewer.set_selection(self.viewer.mode, [])
        self.refresh(redraw=split)
        if isinstance(new, MeshControl):
            self.refresh()              # the mesh is out of date now
        text = new.describe(self.project.ndim) if isinstance(new, Fixture) else new.describe()
        note = f"  ({self.project.geometry_note})" if split and self.project.geometry_note else ""
        self.statusBar().showMessage(f"{'Updated' if old else 'Added'} {new.name}: {text}{note}", 10000)

    def add_split_line(self, split: SplitLine | None = None) -> None:
        if not self._require_model():
            return
        reason = self.project.split_unavailable_reason()
        if reason:
            QtWidgets.QMessageBox.information(self, "Split line", f"Split lines are not available: {reason}.")
            return
        self.show_model_view()
        self._show_item_dialog(SplitLineDialog(self.project, split if isinstance(split, SplitLine) else None,
                                               selection=self.viewer.selection, parent=self))

    def add_fixture(self, fixture: Fixture | None = None) -> None:
        if not self._require_model():
            return
        self.show_model_view()
        self._show_item_dialog(FixtureDialog(self.project, fixture if isinstance(fixture, Fixture) else None,
                                             selection=self.viewer.selection, parent=self))

    def add_load(self, load: Load | None = None) -> None:
        if not self._require_model():
            return
        self.show_model_view()
        self._show_item_dialog(LoadDialog(self.project, load if isinstance(load, Load) else None,
                                          selection=self.viewer.selection, parent=self))

    def add_mesh_control(self, control: MeshControl | None = None) -> None:
        if not self._require_model():
            return
        if self.project.is_mesh_only:
            QtWidgets.QMessageBox.information(self, "Mesh control", "This model was opened from a .msh file, "
                                              "so there is no geometry to re-mesh.")
            return
        self.show_model_view()
        self._show_item_dialog(MeshControlDialog(self.project, control if isinstance(control, MeshControl) else None,
                                                 selection=self.viewer.selection, parent=self))

    def add_body_material(self, assignment: MaterialAssignment | None = None, material=None) -> None:
        """Give some bodies their own material (several bonded pieces made of different materials)."""
        if not self._require_model():
            return
        self.show_model_view()
        dlg = MaterialAssignmentDialog(self.project, assignment if isinstance(assignment, MaterialAssignment)
                                       else None, selection=self.viewer.selection, material=material, parent=self)
        self._show_item_dialog(dlg)
        if len(self.project.bodies()) < 2:
            self.statusBar().showMessage("This model is one body: a body material replaces its main material. "
                                         "Open a STEP file with several solids or New shape > Two bonded "
                                         "blocks to use more than one.", 12000)

    # ------------------------------------------------------------------ undo / redo, units
    def undo(self) -> None:
        self._undo_redo(self.project.undo, "Undid", self.project.can_undo)

    def redo(self) -> None:
        self._undo_redo(self.project.redo, "Redid", self.project.can_redo)

    def _undo_redo(self, step, verb: str, possible: bool) -> None:
        if not possible:
            return
        self._close_item_dialog()        # the item being edited may change or disappear
        splits = list(self.project.split_lines)
        try:
            with self._busy(f"{verb[:-1]}ing..."):
                text = step()
        except Exception as exc:
            self._error(verb[:-1], exc)
            self.refresh(redraw=True)
            return
        self.viewer.highlight(None)
        self.viewer.set_selection(self.viewer.mode, [])
        self.refresh(redraw=self.project.split_lines != splits)
        self.statusBar().showMessage(f"{verb} {text}", 6000)

    def set_units(self, key: str) -> None:
        """Show and type values in SI (mm, N, MPa) or US (in, lbf, psi) units."""
        units.set_system(key)
        try:
            app_settings.set_value("units", key)      # the next start uses the same units
        except Exception:
            pass
        self._sync_unit_actions()
        self._close_item_dialog()        # its numbers are in the old units
        self.refresh()
        self._section_changed()          # (its label shows a length)
        self._fill_probes()
        self.statusBar().showMessage(f"Units: {units.SYSTEMS[key]}", 6000)

    def _sync_unit_actions(self) -> None:
        for key, a in self.unit_actions.items():
            a.setChecked(key == units.system())

    def remove_item(self, item) -> None:
        if QtWidgets.QMessageBox.question(self, "Delete", f"Delete {item.name}?") != QtWidgets.QMessageBox.Yes:
            return
        split = isinstance(item, SplitLine)
        self._close_item_dialog()
        try:
            self.project.remove_item(item)
        except Exception as exc:
            self._error("Delete", exc)
        self.viewer.highlight(None)
        self.refresh(redraw=split)

    # ------------------------------------------------------------------ material, mesh, settings
    def material_library(self) -> None:
        dlg = MaterialLibraryDialog(self.project, self)
        dlg.assigned.connect(lambda m: (self.refresh(), self.statusBar().showMessage(f"Material: {m.name}", 6000)))
        dlg.exec()
        self.refresh()
        if dlg.for_bodies is not None:          # "Assign to bodies..."
            self.add_body_material(material=dlg.for_bodies)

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
        settings = dlg.settings()
        try:
            mesh = self._run_job("Meshing...", lambda _st: self.project.generate_mesh(settings), title="Mesh")
        except Exception as exc:
            self._error("Meshing failed", exc)
            return
        self.showing_results = False
        self.viewer.set_selection(self.viewer.mode, [])
        self.refresh(redraw=True)
        types = ", ".join(f"{len(b)} {b.name}" for b in mesh.domain_blocks())
        self.statusBar().showMessage(f"Meshed: {mesh.n_nodes} nodes, {types}", 10000)

    # ------------------------------------------------------------------ solve & results
    def solve(self) -> None:
        if not self._require_model():
            return
        p = self.project
        missing = []
        if p.material is None:
            missing.append("assign a material (Material library)")
        if not p.fixtures:
            missing.append("add at least one fixture")
        if missing:
            QtWidgets.QMessageBox.information(self, "Solve", "Before solving, " + " and ".join(missing) + ".")
            return
        if p.mesh is None or not p.mesh_is_current:
            if QtWidgets.QMessageBox.question(self, "Solve", "The model is not meshed (or the mesh settings "
                                              "changed). Mesh it now with the current settings?") != QtWidgets.QMessageBox.Yes:
                return
            try:
                self._run_job("Meshing...", lambda _st: p.generate_mesh(), title="Mesh")
            except Exception as exc:
                self._error("Meshing failed", exc)
                return
        if p.has_linear_elements() and not p.is_mesh_only:
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Warning, "Linear elements",
                                        "The mesh uses linear elements (tri3 / quad4 / tet4). They are too "
                                        "stiff in bending: deflections and stresses can come out several "
                                        "times too small.\n\nRe-mesh with quadratic elements first?",
                                        parent=self)
            remesh = box.addButton("Re-mesh quadratic", QtWidgets.QMessageBox.AcceptRole)
            anyway = box.addButton("Solve anyway", QtWidgets.QMessageBox.DestructiveRole)
            box.addButton(QtWidgets.QMessageBox.Cancel)
            box.setDefaultButton(remesh)
            box.exec()
            if box.clickedButton() is remesh:
                quadratic = replace(p.mesh_settings, order=2)
                try:
                    self._run_job("Meshing (quadratic)...", lambda _st: p.generate_mesh(quadratic), title="Mesh")
                except Exception as exc:
                    self._error("Meshing failed", exc)
                    return
                self.refresh(redraw=True)
            elif box.clickedButton() is not anyway:
                return
        dlg = SolveDialog(p, self)
        if not dlg.exec():
            return
        try:
            dlg.apply()
            run = p.prepare_solve()               # (Gmsh: here, not in the worker thread)
            version = p._version
            result = self._run_job(f"Solving ({p.mesh.n_nodes * p.ndim:,} unknowns)...", lambda _st: run(),
                                   title="Solve", cancel="abandon")
            p.accept_result(result, version)
        except JobCancelled:
            self.refresh()
            self.statusBar().showMessage("Solve cancelled", 8000)
            return
        except Exception as exc:
            self._error("Solve failed", exc)
            self.refresh()
            return
        self._show_new_result(result)
        fos, _ = result.peak("Factor of safety")
        vm, _ = result.peak("von Mises stress")
        d, _ = result.peak("Displacement magnitude")
        self.statusBar().showMessage(f"Solved: max displacement {units.fmt(d, 'length')}, max von Mises "
                                     f"{units.fmt(vm, 'stress')}, min factor of safety {fos:.3g}", 15000)

    def _show_new_result(self, result) -> None:
        """Switch to the results view of a result that was just computed (or opened)."""
        self._scale = None
        fields = result.available_fields()
        self.field_combo.blockSignals(True)
        current = self.field_combo.currentText()
        self.field_combo.clear()
        self.field_combo.addItems(fields)
        self.field_combo.setCurrentText(current if current in fields else "von Mises stress")
        self.field_combo.blockSignals(False)
        self.showing_results = True
        self.refresh()

    def convergence(self) -> None:
        if not self._require_model():
            return
        p = self.project
        missing = []
        if p.material is None:
            missing.append("assign a material")
        if not p.fixtures:
            missing.append("add at least one fixture")
        if not p.has_loading:
            missing.append("add a load")
        if missing:
            QtWidgets.QMessageBox.information(self, "Mesh convergence", "Before the study, " + " and ".join(missing) + ".")
            return
        if p.is_mesh_only:
            QtWidgets.QMessageBox.information(self, "Mesh convergence", "This model was opened from a .msh file, "
                                              "so there is no geometry to re-mesh.")
            return
        dlg = ConvergenceDialog(p, self)
        if not dlg.exec():
            return
        opts = dlg.options()

        def work(state):
            def report(step):                      # (worker thread: only plain values for the dialog)
                change = "" if step.change_displacement is None else \
                    f", change {100 * step.change_displacement:.2f} % (displacement)"
                state.value = step.iteration
                state.message = (f"Mesh {step.iteration}: {step.n_elements:,} elements, max displacement "
                                 f"{units.fmt(step.max_displacement, 'length', 5)}, max von Mises "
                                 f"{units.fmt(step.max_von_mises, 'stress')}"
                                 f"{change}\nRefining and solving the next mesh...")
                return not state.cancelled
            return p.run_convergence(progress=report, **opts)

        try:
            study = self._run_job("Solving the first mesh...", work, title="Mesh convergence", cancel="stop",
                                  maximum=opts["max_iterations"])
        except Exception as exc:
            self._error("Mesh convergence failed", exc)
            self.refresh(redraw=True)
            return
        self._scale = None
        fields = p.result.available_fields()
        self.field_combo.blockSignals(True)
        current = self.field_combo.currentText()
        self.field_combo.clear()
        self.field_combo.addItems(fields)
        self.field_combo.setCurrentText(current if current in fields else "von Mises stress")
        self.field_combo.blockSignals(False)
        self.showing_results = True
        self.refresh()
        self.statusBar().showMessage(("Converged" if study.converged else "Not converged") +
                                     f" after {len(study.steps)} meshes", 15000)
        ConvergenceResultsDialog(study, self).exec()

    def show_convergence(self) -> None:
        if self.project.convergence is not None:
            ConvergenceResultsDialog(self.project.convergence, self).exec()

    def _show_results(self) -> None:
        p = self.project
        if not self.showing_results or not p.result_is_current or not self.field_combo.currentText():
            return
        r = p.result
        if self._scale is None:
            umax = float(r.displacement_magnitude.max())
            self._scale = auto_scale(umax, p.size)
            self.scale_spin.blockSignals(True)
            self.scale_spin.setValue(self._scale)
            self.scale_spin.blockSignals(False)
        self.scale_spin.setEnabled(self.deformed.isChecked())
        self.viewer.show_result(r, self.field_combo.currentText(), deformed=self.deformed.isChecked(),
                                scale=self._scale, edges=self.edges_box.isChecked(),
                                colors=self.colors_combo.currentData(), minmax=self.minmax_box.isChecked(),
                                section=self.section())
        self.anim_btn.setEnabled(self.viewer.can_animate)
        if self.anim_btn.isChecked() and not self.viewer.can_animate:
            self.anim_btn.setChecked(False)
        self._fill_probes()

    def _animate_toggled(self, on: bool) -> None:
        if on:
            if not self.viewer.start_animation():
                self.anim_btn.setChecked(False)
                return
            self.anim_btn.setText("Stop")
            self.anim_btn.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MediaStop))
        else:
            self.viewer.stop_animation()
            self.anim_btn.setText("Animate")
            self.anim_btn.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_MediaPlay))

    def section(self) -> tuple[int, float, bool] | None:
        """(axis, position mm, flip) of the section cut, or None (off / 2D)."""
        r = self.project.result
        if not self.section_box.isChecked() or r is None or r.mesh.dim != 3:
            return None
        axis = self.section_axis.currentIndex()
        lo, hi = r.mesh.bounding_box
        pos = float(lo[axis] + (hi[axis] - lo[axis]) * self.section_slider.value() / self.section_slider.maximum())
        return axis, pos, self.section_flip.isChecked()

    def _section_changed(self) -> None:
        for w in self.section_widgets:
            w.setEnabled(self.section_box.isEnabled() and self.section_box.isChecked())
        sec = self.section()
        self.section_label.setText(f"{'XYZ'[sec[0]]} = {units.fmt(sec[1], 'length', 4)}" if sec else "")
        if self.showing_results:
            self._section_timer.start()      # redraw once the slider rests

    # ------------------------------------------------------------------ probes
    def _probe_toggled(self, on: bool) -> None:
        if on and not self.showing_results:
            if not self.project.result_is_current:
                self.probe_btn.setChecked(False)
                return
            self.showing_results = True
            self.refresh()
        self.viewer.probe_mode = bool(on)
        if on:
            self.statusBar().showMessage("Click the part to read the result there (nearest node).", 8000)

    def _clear_probes(self) -> None:
        self.viewer.clear_probes()
        self._fill_probes()

    def _probe_text(self, k: int, node: int) -> str:
        r = self.project.result
        field = self.field_combo.currentText()
        q = units.field_quantity(field)
        u = f" {units.unit(q)}" if units.unit(q) else ""
        xyz = ", ".join(f"{units.to_display(c, 'length'):.4g}" for c in r.mesh.nodes[node, : r.ndim])
        parts = [f"{field} {units.to_display(float(r.field(field)[node]), q):.4g}{u}"]
        for other in ("von Mises stress", "Displacement magnitude", "Factor of safety"):
            if other != field:
                q2 = units.field_quantity(other)
                u2 = f" {units.unit(q2)}" if units.unit(q2) else ""
                short = {"von Mises stress": "von Mises", "Displacement magnitude": "|u|",
                         "Factor of safety": "FoS"}[other]
                parts.append(f"{short} {units.to_display(float(r.field(other)[node]), q2):.4g}{u2}")
        return f"P{k + 1} ({xyz} {units.unit('length')}): " + ", ".join(parts)

    def _fill_probes(self) -> None:
        self.probe_list.clear()
        r = self.project.result
        if r is None or not self.project.result_is_current:
            self.probe_list.setVisible(False)
            return
        for k, node in enumerate(self.viewer.probes):
            if node < r.mesh.n_nodes:
                self.probe_list.addItem(self._probe_text(k, node))
        self.probe_list.setVisible(self.probe_list.count() > 0)

    def _on_probe(self, node: int) -> None:
        self._fill_probes()
        k = self.viewer.probes.index(node)
        self.probe_list.scrollToBottom()
        self.statusBar().showMessage(self._probe_text(k, node), 15000)

    # ------------------------------------------------------------------ export
    def save_picture(self) -> None:
        if not self._require_model():
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save picture", str(Path.home() / "fea_view.png"),
                                                        "PNG picture (*.png);;JPEG picture (*.jpg)")
        if not path:
            return
        try:
            self.viewer.screenshot(path)
        except Exception as exc:
            self._error("Save picture", exc)
            return
        self.statusBar().showMessage(f"Saved {path}", 8000)

    def save_report(self, path: str | None = None) -> str | None:
        """Save the analysis report as PDF or HTML (asks for the file if ``path`` is None)."""
        p = self.project
        if not p.result_is_current:
            QtWidgets.QMessageBox.information(self, "Report", "Solve the model first.")
            return None
        if not path:
            stem = Path(p.project_path.name if p.project_path else p.name).stem
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save report", str(Path.home() / f"{stem} report.pdf"), "PDF (*.pdf);;Web page (*.html)")
            if not path:
                return None
        from . import report

        if not self.showing_results:
            self.showing_results = True
            self.refresh()
        try:
            with self._busy("Writing report..."), tempfile.TemporaryDirectory(prefix="megn453-report-") as tmp:
                picture = Path(tmp) / "view.png"
                self.viewer.screenshot(picture)
                caption = f"{self.field_combo.currentText()}" + \
                    (f", deformed x{self._scale:.3g}" if self.deformed.isChecked() else "")
                if Path(path).suffix.lower() == ".html":
                    page = report.build_html(p, image=report.image_data_uri(picture), image_caption=caption)
                    Path(path).write_text(page, encoding="utf-8")
                else:
                    if Path(path).suffix.lower() != ".pdf":
                        path = str(path) + ".pdf"
                    self._write_pdf(report.build_html(p, image="view.png", image_caption=caption), picture, path)
        except Exception as exc:
            self._error("Save report", exc)
            return None
        self.statusBar().showMessage(f"Saved report {path}", 8000)
        return str(path)

    @staticmethod
    def _write_pdf(page: str, picture: Path, path: str) -> None:
        doc = QtGui.QTextDocument()
        doc.addResource(QtGui.QTextDocument.ImageResource, QtCore.QUrl("view.png"), QtGui.QImage(str(picture)))
        doc.setHtml(page)
        writer = QtGui.QPdfWriter(str(path))
        size = QtGui.QPageSize.Letter if units.is_us() else QtGui.QPageSize.A4
        writer.setPageSize(QtGui.QPageSize(size))
        writer.setPageMargins(QtCore.QMarginsF(15, 15, 15, 15), QtGui.QPageLayout.Millimeter)
        writer.setResolution(96)
        writer.setTitle("FEA report")
        doc.print_(writer)

    def _scale_changed(self, value: float) -> None:
        self._scale = value
        self._show_results()

    def show_model_view(self) -> None:
        if self.showing_results:
            self.showing_results = False
            self.refresh(redraw=True)

    def _toggle_view(self) -> None:
        if self.showing_results:
            self.show_model_view()
        elif self.project.result_is_current:
            self.showing_results = True
            self.refresh()

    def show_graph(self) -> None:
        r = self.project.result
        if r is None or not self.project.result_is_current:
            QtWidgets.QMessageBox.information(self, "Graph", "Solve the model first.")
            return
        try:
            GraphDialog(r, self).exec()
        except Exception as exc:
            self._error("Graph", exc)

    def export_results(self, path: str | None = None) -> str | None:
        """Save the results per node as CSV or as a ParaView .vtu file (by the file's extension),
        in the units shown (SI or US)."""
        p = self.project
        if p.result is None or not p.result_is_current:
            QtWidgets.QMessageBox.information(self, "Export results", "Solve the model first.")
            return None
        if not path:
            stem = Path(p.project_path.name if p.project_path else p.name).stem
            path, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, "Export results", str(Path.home() / f"{stem} results.csv"),
                "CSV table (*.csv);;ParaView (*.vtu)")
            if not path:
                return None
            if not Path(path).suffix:
                path += ".vtu" if "vtu" in chosen else ".csv"
        from .. import export

        def convert(values, unit):
            quantity = {"mm": "length", "MPa": "stress"}.get(unit)
            if quantity is None:
                return values, unit
            return units.to_display(values, quantity), units.unit(quantity)

        try:
            with self._busy("Exporting results..."):
                if Path(path).suffix.lower() == ".vtu":
                    export.export_vtu(p.result, path, convert)
                else:
                    export.export_csv(p.result, path, convert)
        except Exception as exc:
            self._error("Export results", exc)
            return None
        self.statusBar().showMessage(f"Saved results {path}", 8000)
        return str(path)

    def show_math(self) -> None:
        r = self.project.result
        if r is None or not self.project.result_is_current:
            QtWidgets.QMessageBox.information(self, "Show the math", "Solve the model first.")
            return
        try:
            with self._busy("Writing out the math..."):
                dlg = MathDialog(r, self)
        except Exception as exc:
            self._error("Show the math", exc)
            return
        dlg.exec()

    def show_report(self) -> None:
        r = self.project.result
        if r is None:
            return
        try:
            with self._busy("Running checks..."):
                text = r.summary()
        except Exception as exc:
            self._error("Report", exc)
            return
        ReportDialog("Solver report", text, self).exec()

    # ------------------------------------------------------------------ tree interaction
    def _tree_item(self, it):
        return it.data(0, ROLE_ITEM) if it is not None else None

    def _tree_current(self, current, _previous) -> None:
        data = self._tree_item(current)
        if data and data[0] in ("fixture", "load", "control"):
            self.viewer.highlight(data[1].dim, data[1].tags)
        elif data and data[0] == "bodymat":
            ma = data[1]
            self.viewer.highlight(*((ma.dim - 1, self.project.body_faces(ma.tags)) if ma.dim == 3
                                    else (ma.dim, ma.tags)))
        elif data and data[0] == "split":
            self.viewer.highlight(data[1].dim, self.project.split_entities(data[1]))
        elif self._open_dialog is None:
            self.viewer.highlight(None)

    def _tree_double_click(self, it, _col) -> None:
        data = self._tree_item(it)
        if not data:
            return
        kind, obj = data
        if kind == "split":
            self.add_split_line(obj)
        elif kind == "fixture":
            self.add_fixture(obj)
        elif kind == "load":
            self.add_load(obj)
        elif kind == "control":
            self.add_mesh_control(obj)
        elif kind == "bodymat":
            self.add_body_material(obj)
        elif kind == "material":
            self.material_library()
        elif kind == "mesh":
            self.mesh()
        elif kind == "settings":
            self.model_settings()
        elif kind == "options":
            self.solve()
        elif kind == "results":
            if obj and self.project.result_is_current:
                self.showing_results = True
                self.field_combo.setCurrentText(obj)
                self.refresh()
            else:
                self.solve()
        elif kind == "report":
            self.show_report()
        elif kind == "convergence":
            self.show_convergence()

    def _tree_menu(self, pos) -> None:
        data = self._tree_item(self.tree.itemAt(pos))
        menu = QtWidgets.QMenu(self)
        if data and data[0] in _EDITABLE:
            menu.addAction("Edit...", lambda: self._tree_double_click(self.tree.itemAt(pos), 0))
            menu.addAction("Delete", lambda: self.remove_item(data[1]))
        else:
            menu.addAction(self.act_split)
            menu.addAction(self.act_fix)
            menu.addAction(self.act_load)
            menu.addAction(self.act_mat)
            menu.addAction(self.act_bodymat)
            menu.addAction(self.act_mesh)
            menu.addAction(self.act_control)
            menu.addAction(self.act_solve)
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def eventFilter(self, obj, event) -> bool:
        if obj is self.tree and event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Delete:
            data = self._tree_item(self.tree.currentItem())
            if data and data[0] in _EDITABLE:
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
        if not self._maybe_save():
            event.ignore()
            return
        self._close_item_dialog()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(2000)
        self.viewer.close()
        self.project.close()
        super().closeEvent(event)
