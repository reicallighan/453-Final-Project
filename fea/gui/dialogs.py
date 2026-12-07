"""Dialogs: fixtures, loads, split lines, mesh controls, material library, mesh settings, new shape,
2D settings, solve options, convergence, result graphs, materials of bodies and "show the math".

Numbers are typed and shown in the display units (:mod:`fea.gui.units`); the dialogs hand mm,
N and MPa to the project.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets

from ..materials import MATERIAL_LIBRARY, STRESS_UNITS, Material
from . import units
from .project import (DIM_NAMES, SHAPES, Fixture, Load, MaterialAssignment, MeshControl, MeshSettings,
                      Project, SplitLine)

_HELP_STYLE = "color: #5a5f66;"


def _help(text: str) -> QtWidgets.QLabel:
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(_HELP_STYLE)
    return label


def _spin(value: float, *, minimum: float = -1e12, maximum: float = 1e12, decimals: int = 4,
          suffix: str = "") -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(minimum, maximum)
    s.setDecimals(decimals)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    s.setMinimumWidth(130)
    return s


class UnitSpin(QtWidgets.QDoubleSpinBox):
    """Spin box that shows a model value (mm, N, MPa, ...) in the current display units, or in
    a unit chosen with :meth:`set_unit` (kN, ksi, ...; see :data:`units.LOAD_UNITS`)."""

    def __init__(self, value: float, quantity: str, *, minimum: float = -1e12, maximum: float = 1e12,
                 decimals: int = 4) -> None:
        super().__init__()
        self.setRange(minimum, maximum)
        self.setDecimals(decimals)
        self._decimals = decimals
        self.setKeyboardTracking(False)
        self.setMinimumWidth(130)
        self.quantity = None
        self.unit: str | None = None          # None: the SI / US system's unit
        self.set_quantity(quantity)
        self.set_model_value(value)

    def set_quantity(self, quantity: str) -> None:
        """Change what the number is (the typed number stays, the unit label follows)."""
        if quantity != self.quantity:
            self.unit = None
            self._exact = None           # the number shown now means something else
        self.quantity = quantity
        self._update_suffix()

    def set_unit(self, name: str | None) -> None:
        """Show the value in another unit; the value itself (in model units) stays the same."""
        value = self.model_value()
        self.unit = None if not name or name == units.unit(self.quantity) else name
        self._update_suffix()
        # enough decimals to keep 6 significant digits (50 N must not become 0.0001 kip), but no
        # more than the number needs (8 kN, not 8.000000 kN)
        shown = abs(float(units.to_unit(value, self.quantity, self.unit)))
        need = 0
        if shown > 0:
            places = int(min(10, max(0, 5 - math.floor(math.log10(shown)))))
            text = f"{shown:.{places}f}".rstrip("0")
            need = len(text.split(".")[1]) if "." in text else 0
        self.setDecimals(int(min(10, max(self._decimals, need))))
        self.set_model_value(value)

    def shown_unit(self) -> str:
        return self.unit or units.unit(self.quantity)

    def _update_suffix(self) -> None:
        u = self.shown_unit()
        self.setSuffix(f" {u}" if u else "")

    def model_value(self) -> float:
        # the exact value given, unless the number was changed since: the box only shows a
        # rounded number (50 N shown as 0.0112404 kip must still be 50 N, also after switching back)
        if getattr(self, "_exact", None) is not None and self.value() == self._shown:
            return self._exact
        return float(units.from_unit(self.value(), self.quantity, self.unit))

    def set_model_value(self, value: float) -> None:
        shown = float(units.to_unit(value, self.quantity, self.unit))
        self.setValue(shown)
        # keep the exact value unless the box had to clamp it to its range (rounding is fine)
        inside = self.minimum() <= shown <= self.maximum()
        self._exact, self._shown = (float(value) if inside else None), self.value()


# ---------------------------------------------------------------------------
# Entity picker (list of points / edges / faces, synced with the 3D view)
# ---------------------------------------------------------------------------


class EntityPicker(QtWidgets.QWidget):
    """Checkable list of entities of the allowed dimensions; only one dimension at a time."""

    changed = QtCore.Signal()

    def __init__(self, project: Project, dims: list[int], parent=None) -> None:
        super().__init__(parent)
        self.project = project
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        top = QtWidgets.QHBoxLayout()
        self.dim_combo = QtWidgets.QComboBox()
        top.addWidget(QtWidgets.QLabel("Apply to:"))
        top.addWidget(self.dim_combo, 1)
        layout.addLayout(top)
        self.groups_combo = QtWidgets.QComboBox()
        self.groups_combo.setToolTip("Physical groups defined in the opened file")
        layout.addWidget(self.groups_combo)
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumHeight(150)
        layout.addWidget(self.list)
        self.sync = QtWidgets.QCheckBox("Follow clicks in the 3D view")
        self.sync.setChecked(True)
        layout.addWidget(self.sync)
        self.dim_combo.currentIndexChanged.connect(self._fill)
        self.groups_combo.activated.connect(self._pick_group)
        self.list.itemChanged.connect(lambda _item: self.changed.emit())
        self.set_dims(dims)

    def set_dims(self, dims: list[int], keep: tuple[int, list[int]] | None = None) -> None:
        keep = keep or self.checked()
        self.dims = dims
        self.dim_combo.blockSignals(True)
        self.dim_combo.clear()
        for d in dims:
            self.dim_combo.addItem(DIM_NAMES[d] + "s", d)
        self.dim_combo.blockSignals(False)
        groups = [g for g in self.project.named_groups() if g[1] in dims]
        self.groups_combo.clear()
        self.groups_combo.addItem("Select a named group from the file..." if groups else "(no named groups in file)")
        for name, d, tags in groups:
            self.groups_combo.addItem(f"{name}  ({DIM_NAMES[d].lower()}s {', '.join(map(str, tags))})", (d, tags))
        self.groups_combo.setEnabled(bool(groups))
        if keep and keep[0] in dims:
            self.set_checked(*keep)
        else:
            self._fill()

    def start_with(self, selection) -> None:
        """Show the view's selection; with nothing selected, show the kind of entity the view is
        picking (so a click in the view keeps working), or faces (3D) / edges (2D)."""
        dim, tags = selection if selection else (None, [])
        if dim not in self.dims:
            boundary = self.project.model_dim - 1
            dim, tags = (boundary if boundary in self.dims else self.dims[-1]), []
        self.set_checked(dim, tags)

    def _fill(self) -> None:
        d = self.dim_combo.currentData()
        self.list.blockSignals(True)
        self.list.clear()
        if d is not None:
            for e in self.project.entities(d):
                item = QtWidgets.QListWidgetItem(e.label)
                item.setData(QtCore.Qt.UserRole, e.tag)
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.Unchecked)
                self.list.addItem(item)
        self.list.blockSignals(False)
        self.changed.emit()

    def _pick_group(self, index: int) -> None:
        data = self.groups_combo.itemData(index)
        if data:
            self.set_checked(*data)
        self.groups_combo.setCurrentIndex(0)

    def set_checked(self, dim: int, tags) -> None:
        if dim not in self.dims:
            return
        if self.dim_combo.currentData() != dim:
            self.dim_combo.setCurrentIndex(self.dims.index(dim))
        tags = set(int(t) for t in tags)
        self.list.blockSignals(True)
        for i in range(self.list.count()):
            item = self.list.item(i)
            item.setCheckState(QtCore.Qt.Checked if item.data(QtCore.Qt.UserRole) in tags else QtCore.Qt.Unchecked)
        self.list.blockSignals(False)
        self.changed.emit()

    def checked(self) -> tuple[int, list[int]] | None:
        d = self.dim_combo.currentData() if hasattr(self, "dim_combo") else None
        if d is None:
            return None
        tags = [self.list.item(i).data(QtCore.Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == QtCore.Qt.Checked]
        return d, tags

    def on_view_selection(self, dim: int, tags: list) -> None:
        if self.sync.isChecked() and dim in self.dims:
            self.set_checked(dim, tags)


class _ItemDialog(QtWidgets.QDialog):
    """Common base for the (non-modal) fixture and load dialogs."""

    submitted = QtCore.Signal(object, object)    # new item, old item (or None)
    previewChanged = QtCore.Signal(object)        # (dim, tags) being edited, for highlighting

    def __init__(self, project: Project, title: str, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle(title)
        self.setModal(False)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.form = QtWidgets.QFormLayout()
        self.error = QtWidgets.QLabel()
        self.error.setStyleSheet("color: #c0392b;")
        self.error.setWordWrap(True)
        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._submit)
        self.buttons.rejected.connect(self.reject)

    def _finish_layout(self, picker: EntityPicker, help_text: str) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(self.form)
        layout.addWidget(picker, 1)
        self.help_label = _help(help_text)
        layout.addWidget(self.help_label)
        layout.addWidget(self.error)
        layout.addWidget(self.buttons)
        # (a picker may show something else than its list in the view: BodyPicker.preview)
        picker.changed.connect(lambda: self.previewChanged.emit(getattr(picker, "preview", picker.checked)()))
        self.resize(420, 560)

    def event(self, e: QtCore.QEvent) -> bool:
        # rows shown or hidden (another type picked): grow so nothing overlaps
        if e.type() == QtCore.QEvent.LayoutRequest:
            QtCore.QTimer.singleShot(0, self._fit_height)
        return super().event(e)

    def _fit_height(self) -> None:
        """Grow (never shrink) to the height the content needs at the current width.

        Qt's minimum size leaves out the extra lines of word-wrapped help text, so without this
        the list and the rows below it can be drawn on top of each other.
        """
        lay = self.layout()
        if lay is None:
            return
        need = lay.totalHeightForWidth(self.width()) if lay.hasHeightForWidth() else lay.sizeHint().height()
        screen = self.screen()
        if screen is not None:
            need = min(need, screen.availableGeometry().height() - 60)
        if need > self.height():
            self.resize(self.width(), need)

    def _submit(self) -> None:
        try:
            new, old = self._build()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.submitted.emit(new, old)
        self.accept()


class FixtureDialog(_ItemDialog):
    """Add or edit a support: fixed, fixed in chosen directions, roller, pin / hinge, or an
    enforced displacement."""

    KINDS = [("Fixed (all directions)", "fixed"),
             ("Fixed in selected directions (X / Y / Z)", "directions"),
             ("Roller / sliding (no motion through the face)", "roller"),
             ("Pin / hinge (round hole: rotates about its axis)", "hinge"),
             ("Enforced displacement (moves by a set amount)", "displacement")]

    def __init__(self, project: Project, fixture: Fixture | None = None, selection=None, parent=None) -> None:
        super().__init__(project, "Edit fixture" if fixture else "Add fixture", parent)
        self.old = fixture
        self.name = QtWidgets.QLineEdit(fixture.name if fixture else "")
        self.name.setPlaceholderText("automatic")
        self.kind = QtWidgets.QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.boxes = {}
        row = QtWidgets.QHBoxLayout()
        for c in "xyz"[: project.ndim]:
            cb = QtWidgets.QCheckBox(c.upper())
            cb.setChecked(True)
            self.boxes[c] = cb
            row.addWidget(cb)
        row.addStretch(1)
        self.dirs_widget = QtWidgets.QWidget()
        self.dirs_widget.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        self.axial = QtWidgets.QCheckBox("Also stop sliding along the hole axis")
        self.axial.setChecked(True if fixture is None else fixture.axial)
        # enforced displacement: a tick and a value per direction (unticked = free)
        self.move_boxes, self.move_values = {}, {}
        grid = QtWidgets.QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        moved = dict(zip(fixture.components, fixture.values)) if fixture and fixture.kind == "displacement" else {}
        for i, c in enumerate("xyz"[: project.ndim]):
            cb = QtWidgets.QCheckBox(c.upper())
            cb.setChecked(c in moved if fixture and fixture.kind == "displacement" else True)
            spin = UnitSpin(moved.get(c, 0.0), "length", minimum=-1e6, maximum=1e6, decimals=5)
            cb.toggled.connect(spin.setEnabled)
            spin.setEnabled(cb.isChecked())
            grid.addWidget(cb, i, 0)
            grid.addWidget(spin, i, 1)
            self.move_boxes[c], self.move_values[c] = cb, spin
        self.move_widget = QtWidgets.QWidget()
        self.move_widget.setLayout(grid)
        self.form.addRow("Name", self.name)
        self.form.addRow("Type", self.kind)
        self.form.addRow("Directions", self.dirs_widget)
        self.form.addRow("", self.axial)
        self.form.addRow("Move by", self.move_widget)
        self.info = _help("")
        self.picker = EntityPicker(project, project.allowed_dims("fixture"))
        self.kind.currentIndexChanged.connect(self._kind_changed)
        if fixture:
            key = fixture.kind if fixture.kind != "fixed" else (
                "fixed" if len(fixture.components) >= project.ndim else "directions")
            self.kind.setCurrentIndex([k for _, k in self.KINDS].index(key))
            for c, cb in self.boxes.items():
                cb.setChecked(c in fixture.components)
        self._kind_changed()
        if fixture:
            self.picker.set_checked(fixture.dim, fixture.tags)
        else:
            self.picker.start_with(selection)
        self._finish_layout(self.picker, "Click points, edges or faces in the 3D view (Ctrl+click for "
                                         "several), or tick them in the list.")
        self.layout().insertWidget(1, self.info)

    def _kind_changed(self) -> None:
        kind = self.kind.currentData()
        p = self.project
        boundary = DIM_NAMES[p.model_dim - 1].lower() + "s"
        self.form.setRowVisible(self.dirs_widget, kind == "directions")
        self.form.setRowVisible(self.axial, kind == "hinge" and p.ndim == 3)
        self.form.setRowVisible(self.move_widget, kind == "displacement")
        if kind != "directions":
            for cb in self.boxes.values():
                cb.setChecked(True)
        texts = {
            "fixed": "Clamped: no movement in any direction. On a single point or edge this acts as a "
                     "pin (the part can still turn about it).",
            "directions": "Only the ticked directions are fixed, e.g. tick only Y for a support that "
                          "lets the part slide in X.",
            "roller": f"Roller / frictionless: the selected {boundary} cannot move through themselves "
                      "(normal direction) but can slide along. Works on angled and curved surfaces.",
            "hinge": f"Pin / hinge: select the inside of a round hole ({boundary}). The hole cannot move "
                     "sideways, so the part can only rotate about the hole's axis. Add another support "
                     "elsewhere, or the part spins freely.",
            "displacement": "Enforced displacement: the ticked directions move by exactly the given amount "
                            "(0 holds them in place); unticked directions are free. Use it to pull or "
                            "bend a part by a known amount; the reaction force shows the force needed.",
        }
        self.info.setText(texts[kind])
        dims = p.allowed_dims("fixture" if kind in ("fixed", "directions") else kind)
        self.picker.set_dims(dims)

    def _build(self):
        checked = self.picker.checked()
        if not checked or not checked[1]:
            raise ValueError(_nothing_selected(self.picker.dims))
        kind = self.kind.currentData()
        comps = "".join(c for c, cb in self.boxes.items() if cb.isChecked())
        name = self.name.text().strip() or (self.old.name if self.old else None)
        fkind = "fixed" if kind in ("fixed", "directions") else kind
        if kind == "displacement":
            moved = {c: spin.model_value() for c, spin in self.move_values.items()
                     if self.move_boxes[c].isChecked()}
            return self.project.make_fixture(checked[0], checked[1], "".join(moved), name, "displacement",
                                             values=moved), self.old
        return self.project.make_fixture(checked[0], checked[1], comps, name, fkind,
                                         self.axial.isChecked()), self.old


def _nothing_selected(dims) -> str:
    names = " / ".join(DIM_NAMES[d].lower() for d in dims)
    return f"select at least one {names}: tick it in the list or click it in the view"


class LoadDialog(_ItemDialog):
    """Add or edit a force, pressure, traction or moment load, on entities or at any point."""

    locationModeChanged = QtCore.Signal(bool)     # "pick a point on the model" switched on / off

    DIRECTIONS = [("+X", (1, 0, 0)), ("-X", (-1, 0, 0)), ("+Y", (0, 1, 0)), ("-Y", (0, -1, 0)),
                  ("+Z", (0, 0, 1)), ("-Z", (0, 0, -1)), ("Custom vector", None)]
    KINDS = [("Force", "force"), ("Pressure", "pressure"), ("Traction (force per area)", "traction"),
             ("Moment", "moment"), ("Bearing load (pin / bolt in a hole)", "bearing")]

    def __init__(self, project: Project, load: Load | None = None, selection=None, parent=None) -> None:
        super().__init__(project, "Edit load" if load else "Add load", parent)
        self.old = load
        self.name = QtWidgets.QLineEdit(load.name if load else "")
        self.name.setPlaceholderText("automatic")
        self.kind = QtWidgets.QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.magnitude = UnitSpin(load.magnitude if load else units.from_display(1000.0, "force"),
                                  load.quantity if load else "force")
        self.magnitude_unit = QtWidgets.QComboBox()
        self.magnitude_unit.setToolTip("Unit to type the magnitude in. Changing it converts the number, "
                                       "so the load stays the same.")
        self.magnitude_unit.currentTextChanged.connect(self._unit_changed)
        magnitude_row = QtWidgets.QHBoxLayout()
        magnitude_row.setContentsMargins(0, 0, 0, 0)
        magnitude_row.addWidget(self.magnitude, 1)
        magnitude_row.addWidget(self.magnitude_unit)
        self.magnitude_widget = QtWidgets.QWidget()
        self.magnitude_widget.setLayout(magnitude_row)
        self.direction = QtWidgets.QComboBox()
        for label, vec in self.DIRECTIONS:
            if project.ndim == 2 and vec is not None and vec[2] != 0:
                continue
            self.direction.addItem(label, vec)
        self.custom = [_spin(v, decimals=4) for v in (0.0, -1.0, 0.0)][: project.ndim]
        custom_row = QtWidgets.QHBoxLayout()
        for axis, s in zip("xyz", self.custom):
            custom_row.addWidget(QtWidgets.QLabel(axis))
            custom_row.addWidget(s)
        self.custom_widget = QtWidgets.QWidget()
        self.custom_widget.setLayout(custom_row)
        custom_row.setContentsMargins(0, 0, 0, 0)
        self.distribution = QtWidgets.QComboBox()
        self.distribution.addItem("Total (shared by the selection)", "total")
        self.distribution.addItem("Per item (each selected item gets this force)", "per_item")
        self.distribution.setToolTip("Same as SolidWorks: 'Total' splits the force over everything "
                                     "selected; 'Per item' applies the full force to each selected "
                                     "point, edge or face.")
        if load is not None and load.distribution == "per_item":
            self.distribution.setCurrentIndex(1)
        self.where = QtWidgets.QComboBox()
        self.where.addItem("Selected points / edges / faces", "entities")
        self.where.addItem("A point anywhere on the part (click or type x, y, z)", "location")
        self.loc = [UnitSpin(0.0, "length") for _ in range(project.ndim)]
        loc_row = QtWidgets.QHBoxLayout()
        loc_row.setContentsMargins(0, 0, 0, 0)
        for axis, s_ in zip("xyz", self.loc):
            loc_row.addWidget(QtWidgets.QLabel(axis))
            loc_row.addWidget(s_)
        self.pick_btn = QtWidgets.QPushButton("Pick on model")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip("Then click anywhere on the part in the 3D view")
        self.pick_btn.toggled.connect(self.locationModeChanged.emit)
        loc_row.addWidget(self.pick_btn)
        self.loc_widget = QtWidgets.QWidget()
        self.loc_widget.setLayout(loc_row)
        self.form.addRow("Name", self.name)
        self.form.addRow("Type", self.kind)
        self.form.addRow("Magnitude", self.magnitude_widget)
        self.form.addRow("Force is", self.distribution)
        self.form.addRow("Direction", self.direction)
        self.form.addRow("", self.custom_widget)
        self.form.addRow("Apply to", self.where)
        self.form.addRow("Point", self.loc_widget)
        self.picker = EntityPicker(project, project.allowed_dims("force"))
        self.where.currentIndexChanged.connect(self._where_changed)
        self.info = _help("")
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.direction.currentIndexChanged.connect(self._direction_changed)
        if load:
            self.kind.setCurrentIndex([k for _, k in self.KINDS].index(load.kind))
            if load.direction is not None:
                self._set_direction(load.direction)
            if load.location is not None:
                self.where.setCurrentIndex(1)
                for s_, v in zip(self.loc, load.location):
                    s_.set_model_value(v)
        else:
            self.direction.setCurrentIndex(self.direction.findText("-Y" if project.ndim == 2 else "-Z"))
        self._kind_changed()
        if load and load.display_unit:
            self.set_magnitude_unit(load.display_unit)
        self._direction_changed()
        self._where_changed()
        if load and load.location is None:
            self.picker.set_checked(load.dim, load.tags)
        elif not load:
            self.picker.start_with(selection)
        self._finish_layout(self.picker, "Click the points, edges or faces that carry the load in the 3D "
                                         "view (Ctrl+click for several), or tick them in the list.")
        self.layout().insertWidget(1, self.info)
        self._where_changed()

    def _set_direction(self, vec) -> None:
        for i in range(self.direction.count()):
            d = self.direction.itemData(i)
            if d is not None and all(abs(a - b) < 1e-9 for a, b in zip(d, vec)):
                self.direction.setCurrentIndex(i)
                return
        self.direction.setCurrentIndex(self.direction.count() - 1)
        for s, v in zip(self.custom, vec):
            s.setValue(v)

    def _kind_changed(self) -> None:
        kind = self.kind.currentData()
        pressure = kind == "pressure"
        moment2d = kind == "moment" and self.project.ndim == 2
        self.form.setRowVisible(self.direction, not pressure)
        self.form.setRowVisible(self.where, kind == "force")
        if kind != "force" and self.where.currentData() == "location":
            self.where.setCurrentIndex(0)
        self.form.setRowVisible(self.distribution, kind == "force" and self.where.currentData() == "entities")
        self.form.labelForField(self.direction).setText("Axis" if kind == "moment" else "Direction")
        # moments in 2D turn about z: offer counter-clockwise / clockwise only
        self.direction.blockSignals(True)
        current = self.direction.currentData()
        self.direction.clear()
        if moment2d:
            self.direction.addItem("Counter-clockwise (+Z)", (0, 0, 1))
            self.direction.addItem("Clockwise (-Z)", (0, 0, -1))
        else:
            for label, vec in self.DIRECTIONS:
                if self.project.ndim == 2 and vec is not None and vec[2] != 0:
                    continue
                self.direction.addItem(label, vec)
        idx = next((i for i in range(self.direction.count()) if self.direction.itemData(i) == current), 0)
        self.direction.setCurrentIndex(idx)
        self.direction.blockSignals(False)
        self._update_custom_row()
        self.magnitude.set_quantity({"force": "force", "bearing": "force", "moment": "moment"}.get(kind, "stress"))
        self._fill_units()
        boundary = DIM_NAMES[self.project.model_dim - 1].lower() + "s"
        texts = {
            "force": f"Force. 'Total': spread uniformly over the selected {boundary} "
                     "or split equally between points. 'Per item': every selected item gets the full force.",
            "pressure": f"Pressure on {boundary}, acting normal to the surface. Positive pushes into "
                        "the part, negative pulls (suction).",
            "traction": f"Force per unit area on {boundary}, in the chosen direction"
                        + (f" (in 2D it acts on edge length x thickness = "
                           f"{units.fmt(self.project.thickness, 'length', 5)})."
                           if self.project.ndim == 2 else "."),
            "moment": "Moment (torque) about the chosen axis, right-hand rule, acting about the centre of "
                      "the selected faces / edges / points. It is applied as balanced forces (no net "
                      "force), so it twists or bends the part without pushing it.",
            "bearing": f"Bearing load: a pin or bolt pushing on a round hole. Select the inside of the hole "
                       f"({boundary}); the force acts across the hole and is spread over the half facing "
                       "the load as a cosine pressure (largest in line with the force, zero at the sides).",
        }
        self.info.setText(texts[kind])
        dims = self.project.allowed_dims(kind)
        self.picker.set_dims(dims)
        if kind == "moment" and not self.picker.checked()[1]:
            # moments usually act on a face (3D) or an edge (2D)
            self.picker.dim_combo.setCurrentIndex(self.picker.dims.index(self.project.model_dim - 1))

    def _where_changed(self) -> None:
        location = self.where.currentData() == "location" and self.kind.currentData() == "force"
        if not location and getattr(self, "_in_location", False):
            self._in_location = False
            self._kind_changed()
            return
        self._in_location = location
        self.form.setRowVisible(self.loc_widget, location)
        self.form.setRowVisible(self.distribution, self.kind.currentData() == "force" and not location)
        self.picker.setVisible(not location)
        if location:
            self.info.setText(f"Force in {units.unit('force')} at one point of the part: press 'Pick on "
                              f"model' and click the spot in the 3D view, or type its x, y, z "
                              f"({units.unit('length')}). It acts at the mesh node nearest to that point.")
        if getattr(self, "help_label", None) is not None:
            self.help_label.setVisible(not location)
        if not location and self.pick_btn.isChecked():
            self.pick_btn.setChecked(False)

    def set_location(self, x: float, y: float, z: float) -> None:
        """Called by the main window when a point on the model is clicked in pick mode."""
        for s_, v in zip(self.loc, (x, y, z)):
            s_.set_model_value(v)
        self.pick_btn.setChecked(False)

    def done(self, result: int) -> None:  # leaving the dialog ends point-picking
        if self.pick_btn.isChecked():
            self.pick_btn.setChecked(False)
        super().done(result)

    def _direction_changed(self) -> None:
        self._update_custom_row()

    def _fill_units(self) -> None:
        """The units of the current kind of load, with the magnitude's unit selected."""
        self.magnitude_unit.blockSignals(True)
        self.magnitude_unit.clear()
        self.magnitude_unit.addItems(units.unit_choices(self.magnitude.quantity))
        self.magnitude_unit.setCurrentText(self.magnitude.shown_unit())
        self.magnitude_unit.blockSignals(False)

    def _unit_changed(self, name: str) -> None:
        if name:
            self.magnitude.set_unit(name)

    def set_magnitude_unit(self, name: str) -> None:
        """Show the magnitude in ``name`` (kN, psi, ...), converting the number."""
        self.magnitude.set_unit(name)
        self._fill_units()

    def _display_unit(self) -> str:
        """The unit to keep with the load: "" when it is the SI / US system's own unit."""
        return self.magnitude.unit or ""

    def _update_custom_row(self) -> None:
        show = self.kind.currentData() != "pressure" and self.direction.currentData() is None
        self.form.setRowVisible(self.custom_widget, show)

    def _build(self):
        kind = self.kind.currentData()
        vec = self.direction.currentData()
        if vec is None:
            vec = tuple(s.value() for s in self.custom)
        name = self.name.text().strip() or (self.old.name if self.old else None)
        if kind == "force" and self.where.currentData() == "location":
            loc = tuple(s_.model_value() for s_ in self.loc)
            return self.project.make_load("force", -1, (), self.magnitude.model_value(), vec, name,
                                          location=loc, display_unit=self._display_unit()), self.old
        checked = self.picker.checked()
        if not checked or not checked[1]:
            raise ValueError(_nothing_selected(self.picker.dims))
        return self.project.make_load(kind, checked[0], checked[1], self.magnitude.model_value(),
                                      None if kind == "pressure" else vec, name,
                                      self.distribution.currentData(),
                                      display_unit=self._display_unit()), self.old


class SplitLineDialog(_ItemDialog):
    """Add or edit a split line: divide faces (2D: edges) with a plane or a circle."""

    locationModeChanged = QtCore.Signal(bool)
    pick_prompt = "Click the point on the part that the split line goes through."

    KINDS = [("Plane (straight cut across the faces)", "plane"), ("Circle (round patch on a face)", "circle")]
    NORMALS = [("X", (1.0, 0.0, 0.0)), ("Y", (0.0, 1.0, 0.0)), ("Z", (0.0, 0.0, 1.0)), ("Custom vector", None)]

    def __init__(self, project: Project, split: SplitLine | None = None, selection=None, parent=None) -> None:
        super().__init__(project, "Edit split line" if split else "Add split line", parent)
        self.old = split
        nd = project.ndim
        self.name = QtWidgets.QLineEdit(split.name if split else "")
        self.name.setPlaceholderText("automatic")
        self.kind = QtWidgets.QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.normal = QtWidgets.QComboBox()
        for label, vec in self.NORMALS:
            if nd == 2 and vec is not None and vec[2] != 0:
                continue
            self.normal.addItem(f"{label}  (plane {label} = ...)" if vec else label, vec)
        self.custom = [_spin(v, decimals=4) for v in (1.0, 0.0, 0.0)][:nd]
        self.custom_widget = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.custom_widget)
        row.setContentsMargins(0, 0, 0, 0)
        for axis, sp in zip("xyz", self.custom):
            row.addWidget(QtWidgets.QLabel(axis))
            row.addWidget(sp)
        lo, hi = project.bounding_box()
        mid = (lo + hi) / 2
        self.point = [UnitSpin(float(v), "length") for v in mid][:nd]
        self.point_widget = QtWidgets.QWidget()
        prow = QtWidgets.QHBoxLayout(self.point_widget)
        prow.setContentsMargins(0, 0, 0, 0)
        for axis, sp in zip("xyz", self.point):
            prow.addWidget(QtWidgets.QLabel(axis))
            prow.addWidget(sp)
        self.pick_btn = QtWidgets.QPushButton("Pick on model")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip("Then click the spot on the part in the 3D view")
        self.pick_btn.toggled.connect(self.locationModeChanged.emit)
        prow.addWidget(self.pick_btn)
        self.radius = UnitSpin(max(round(float(project.size) / 20, 2), 0.01), "length", minimum=1e-6)
        self.form.addRow("Name", self.name)
        self.form.addRow("Type", self.kind)
        self.form.addRow("Plane normal", self.normal)
        self.form.addRow("", self.custom_widget)
        self.form.addRow("Through point", self.point_widget)
        self.form.addRow("Radius", self.radius)
        self.info = _help("")
        self.picker = EntityPicker(project, project.allowed_dims("split"))
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.normal.currentIndexChanged.connect(self._kind_changed)
        if split:
            self.kind.setCurrentIndex([k for _, k in self.KINDS].index(split.kind))
            for sp, v in zip(self.point, split.point):
                sp.set_model_value(v)
            if split.normal is not None:
                i = next((i for i in range(self.normal.count()) if self.normal.itemData(i) is not None
                          and np.allclose(self.normal.itemData(i), split.normal)), self.normal.count() - 1)
                self.normal.setCurrentIndex(i)
                for sp, v in zip(self.custom, split.normal):
                    sp.setValue(v)
            if split.radius:
                self.radius.set_model_value(split.radius)
            tags = project.split_entities(split)
            if tags:
                self.picker.set_checked(split.dim, tags)
        else:
            self.picker.start_with(selection)
        self._kind_changed()
        boundary = DIM_NAMES[project.model_dim - 1].lower() + "s"
        self._finish_layout(self.picker, f"Select the {boundary} to split: click them in the 3D view "
                                         "(Ctrl+click for several) or tick them in the list.")
        self.layout().insertWidget(1, self.info)

    def _kind_changed(self, *_args) -> None:
        kind = self.kind.currentData()
        plane = kind == "plane"
        self.form.setRowVisible(self.normal, plane)
        self.form.setRowVisible(self.custom_widget, plane and self.normal.currentData() is None)
        self.form.setRowVisible(self.radius, not plane)
        self.form.labelForField(self.point_widget).setText("Through point" if plane else "Centre")
        two_d = self.project.model_dim == 2
        if plane:
            vec = self.normal.currentData()
            which = ("the plane " + "XYZ"[int(np.argmax(vec))] + " = (that coordinate of the point)") if vec else \
                "the plane through the point, square to the vector"
            self.info.setText(f"Divides the selected {'edges' if two_d else 'faces'} where {which} crosses "
                              "them, so a fixture or load can go on one part only. Use 'Pick on model' to "
                              "click where the cut should go.")
        else:
            self.info.setText("Splits the selected edges where a circle (centre, radius) crosses them." if two_d
                              else "Cuts a round patch (centre, radius) out of the selected face, e.g. the "
                                   "footprint of a load pad or bolt head. The circle lies square to the "
                                   "face at its centre; pick the centre on the face.")

    def set_location(self, x: float, y: float, z: float) -> None:
        for sp, v in zip(self.point, (x, y, z)):
            sp.set_model_value(v)
        self.pick_btn.setChecked(False)

    def done(self, result: int) -> None:
        if self.pick_btn.isChecked():
            self.pick_btn.setChecked(False)
        super().done(result)

    def _build(self):
        checked = self.picker.checked()
        if not checked or not checked[1]:
            raise ValueError(_nothing_selected(self.picker.dims))
        kind = self.kind.currentData()
        normal = self.normal.currentData()
        if kind == "plane" and normal is None:
            normal = tuple(sp.value() for sp in self.custom)
        name = self.name.text().strip() or (self.old.name if self.old else None)
        return self.project.make_split_line(kind, checked[0], checked[1],
                                            tuple(sp.model_value() for sp in self.point),
                                            normal if kind == "plane" else None,
                                            self.radius.model_value() if kind == "circle" else None,
                                            name), self.old


class MeshControlDialog(_ItemDialog):
    """Add or edit a mesh control: smaller elements on chosen points, edges or faces."""

    def __init__(self, project: Project, control: MeshControl | None = None, selection=None, parent=None) -> None:
        super().__init__(project, "Edit mesh control" if control else "Add mesh control", parent)
        self.old = control
        self.name = QtWidgets.QLineEdit(control.name if control else "")
        self.name.setPlaceholderText("automatic")
        coarse = project.mesh_settings.size or project.default_mesh_size()
        self.size = UnitSpin(control.size if control else coarse / 4, "length", minimum=1e-6)
        self.form.addRow("Name", self.name)
        self.form.addRow("Element size", self.size)
        self.picker = EntityPicker(project, project.allowed_dims("control"))
        if control:
            self.picker.set_checked(control.dim, control.tags)
        else:
            self.picker.start_with(selection)
        self._finish_layout(self.picker, "Select where the mesh should be finer: click points, edges or faces "
                                         "in the 3D view (Ctrl+click for several) or tick them in the list.")
        self.layout().insertWidget(1, _help(
            f"Elements of this size on and next to the selection, growing smoothly to the model's element "
            f"size ({units.fmt(coarse, 'length', 4)}) further away - like a SolidWorks mesh control. Use it "
            "at holes, fillets and other places where the stress changes quickly. Mesh again to apply it."))

    def _build(self):
        checked = self.picker.checked()
        if not checked or not checked[1]:
            raise ValueError(_nothing_selected(self.picker.dims))
        name = self.name.text().strip() or (self.old.name if self.old else None)
        return self.project.make_mesh_control(checked[0], checked[1], self.size.model_value(), name), self.old


class BodyPicker(EntityPicker):
    """Pick bodies (3D: volumes, 2D: faces). In 3D a click on a face, edge or point in the view
    selects the body it belongs to."""

    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(project, [project.model_dim], parent)
        self.groups_combo.setVisible(any(g[1] == project.model_dim for g in project.named_groups()))

    def on_view_selection(self, dim: int, tags: list) -> None:
        if not self.sync.isChecked():
            return
        d = self.project.model_dim
        self.set_checked(d, tags if dim == d else self.project.bodies_of(dim, tags))

    def preview(self):
        """What to highlight in the view: the bodies' faces in 3D, the faces themselves in 2D."""
        checked = self.checked()
        if not checked or not checked[1]:
            return None
        d, tags = checked
        return (d - 1, self.project.body_faces(tags)) if d == 3 else (d, tags)


class MaterialAssignmentDialog(_ItemDialog):
    """Give some bodies their own material (the other bodies keep the model's main material)."""

    def __init__(self, project: Project, assignment: MaterialAssignment | None = None, selection=None,
                 material: Material | None = None, parent=None) -> None:
        super().__init__(project, "Edit body material" if assignment else "Material of bodies", parent)
        self.old = assignment
        self.name = QtWidgets.QLineEdit(assignment.name if assignment else "")
        self.name.setPlaceholderText("automatic")
        self.material = QtWidgets.QComboBox()
        self.material.setMinimumWidth(240)
        new = QtWidgets.QPushButton("New...")
        new.setToolTip("Define a custom material")
        new.clicked.connect(self._new_material)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.material, 1)
        row.addWidget(new)
        self.form.addRow("Name", self.name)
        self.form.addRow("Material", row)
        self._fill_materials(assignment.material if assignment else material)
        self.picker = BodyPicker(project)
        if assignment:
            self.picker.set_checked(assignment.dim, assignment.tags)
        elif selection:
            self.picker.on_view_selection(*selection)
        body = "volume" if project.model_dim == 3 else "face"
        self._finish_layout(self.picker, f"Click a {body} of the body in the 3D view (Ctrl+click for several) "
                                         "or tick the bodies in the list.")
        main = project.material.name if project.material else "none yet"
        self.layout().insertWidget(1, _help(
            f"The other bodies keep the model's material ({main}). Bodies that touch are bonded: they "
            "share the nodes on the faces between them. New shape > Two bonded blocks / strips makes a "
            "test model; a STEP file with several solids works too."))

    def _fill_materials(self, current: Material | None) -> None:
        self.material.clear()
        mats = list(MATERIAL_LIBRARY.values()) + list(self.project.custom_materials)
        if current is not None and current not in mats:
            mats.append(current)
        for m in mats:
            self.material.addItem(f"{m.name}  (E {units.fmt(m.E, 'stress', 4)}, "
                                  f"Sy {units.fmt(m.yield_strength, 'stress', 4)})", m)
        if current is not None:
            self.material.setCurrentIndex(mats.index(current))
        elif self.project.material in mats and len(mats) > 1:
            # suggest a material other than the main one
            self.material.setCurrentIndex(1 if mats.index(self.project.material) == 0 else 0)

    def _new_material(self) -> None:
        dlg = CustomMaterialDialog(self)
        if dlg.exec() and dlg.material is not None:
            self.project.custom_materials.append(dlg.material)
            self._fill_materials(dlg.material)

    def _build(self):
        checked = self.picker.checked()
        if not checked or not checked[1]:
            raise ValueError("Select at least one body: click it in the 3D view or tick it in the list.")
        name = self.name.text().strip() or (self.old.name if self.old else None)
        return self.project.make_material_assignment(checked[1], self.material.currentData(), name), self.old


# ---------------------------------------------------------------------------
# Material library
# ---------------------------------------------------------------------------


class CustomMaterialDialog(QtWidgets.QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New custom material")
        form = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit()
        self.E = UnitSpin(200000, "stress", minimum=0, decimals=1)
        self.nu = _spin(0.30, minimum=-0.99, maximum=0.499, decimals=4)
        self.sy = UnitSpin(250, "stress", minimum=0, decimals=1)
        self.use_g = QtWidgets.QCheckBox("Enter shear modulus G (otherwise E/(2(1+ν)))")
        self.G = UnitSpin(76923.1, "stress", minimum=0, decimals=1)
        self.G.setEnabled(False)
        self.use_g.toggled.connect(self.G.setEnabled)
        self.desc = QtWidgets.QLineEdit()
        self.use_rho = QtWidgets.QCheckBox("Enter density (needed for gravity)")
        self.rho = UnitSpin(7850, "density", minimum=1e-9, decimals=6 if units.is_us() else 1)
        self.rho.setEnabled(False)
        self.use_rho.toggled.connect(self.rho.setEnabled)
        self.use_alpha = QtWidgets.QCheckBox("Enter thermal expansion (needed for a temperature change)")
        self.alpha = UnitSpin(12e-6, "expansion", minimum=1e-9, maximum=1e-3, decimals=9)
        self.alpha.setEnabled(False)
        self.use_alpha.toggled.connect(self.alpha.setEnabled)
        form.addRow("Name", self.name)
        form.addRow("Elastic modulus E", self.E)
        form.addRow("Poisson's ratio ν", self.nu)
        form.addRow("Yield strength", self.sy)
        form.addRow(self.use_g)
        form.addRow("Shear modulus G", self.G)
        form.addRow(self.use_rho)
        form.addRow("Density ρ", self.rho)
        form.addRow(self.use_alpha)
        form.addRow("Expansion α", self.alpha)
        form.addRow("Notes", self.desc)
        self.error = QtWidgets.QLabel()
        self.error.setStyleSheet("color: #c0392b;")
        self.error.setWordWrap(True)
        form.addRow(self.error)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.material: Material | None = None

    def _ok(self) -> None:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.material = Material(self.name.text().strip(), E=self.E.model_value(), nu=self.nu.value(),
                                         yield_strength=self.sy.model_value(),
                                         G=self.G.model_value() if self.use_g.isChecked() else None,
                                         description=self.desc.text().strip() or "custom",
                                         density=self.rho.model_value() if self.use_rho.isChecked() else None,
                                         alpha=self.alpha.model_value() if self.use_alpha.isChecked() else None)
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        if caught:
            QtWidgets.QMessageBox.warning(self, "Shear modulus", str(caught[0].message))
        self.accept()


class MaterialLibraryDialog(QtWidgets.QDialog):
    """The material library, laid out like SolidWorks': libraries > categories > materials on
    the left (with a search box), the selected material's properties on the right.

    Libraries: the built-in materials; the libraries installed with SolidWorks, read from its
    installation when it is on this PC (:mod:`fea.sldmat`); and this project's own custom
    materials. Materials that cannot be used (no elastic modulus, ...) are greyed, with the reason.
    """

    assigned = QtCore.Signal(object)

    BUILT_IN = "Built-in materials"
    CUSTOM = "Custom materials (this project)"
    #: categories in SolidWorks' order (others follow in the order met)
    CATEGORY_ORDER = ["Steel", "Iron", "Aluminium Alloys", "Copper Alloys", "Titanium Alloys", "Zinc Alloys",
                      "Other Alloys", "Plastics", "Other Metals", "Other Non-metals"]
    ROLE = QtCore.Qt.UserRole

    def __init__(self, project: Project, parent=None, libraries=None) -> None:
        super().__init__(parent)
        self.project = project
        self.for_bodies: Material | None = None
        self.setWindowTitle("Material")
        if libraries is None:
            try:
                from ..sldmat import solidworks_materials

                libraries = solidworks_materials()
            except Exception:                    # an unreadable SolidWorks library: built-in only
                libraries = []
        self.libraries = list(libraries)
        layout = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter()
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search...")
        self.search.setClearButtonEnabled(True)
        lv.addWidget(self.search)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        lv.addWidget(self.tree, 1)
        split.addWidget(left)
        right = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        self.title = QtWidgets.QLabel()
        font = self.title.font()
        font.setPointSizeF(font.pointSizeF() * 1.25)
        font.setBold(True)
        self.title.setFont(font)
        self.source = QtWidgets.QLabel()
        self.source.setStyleSheet(_HELP_STYLE)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Units:"))
        self.units = QtWidgets.QComboBox()
        self.units.addItems(list(STRESS_UNITS))
        self.units.setCurrentText(units.unit("stress"))
        top.addWidget(self.units)
        top.addStretch(1)
        self.current = QtWidgets.QLabel()
        top.addWidget(self.current)
        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Property", "Value", "Units"])
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)   # the last column stretches
        rv.addLayout(top)
        rv.addWidget(self.title)
        rv.addWidget(self.source)
        rv.addWidget(self.table, 1)
        rv.addWidget(self.note)
        rv.addWidget(_help("The solver uses E, ν (isotropic, linear elastic), the yield strength for the "
                           "factor of safety, density for gravity and α for a temperature change. "
                           "G is E / (2(1+ν)). Double-click a material to apply it."))
        split.addWidget(right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        layout.addWidget(split, 1)
        buttons = QtWidgets.QHBoxLayout()
        self.new_btn = QtWidgets.QPushButton("New custom material...")
        self.bodies_btn = QtWidgets.QPushButton("Assign to bodies...")
        self.bodies_btn.setToolTip("Use the selected material for some bodies only (a part made of several "
                                   "bonded pieces)")
        self.bodies_btn.setEnabled(project.has_model)
        self.assign_btn = QtWidgets.QPushButton("Apply")
        self.assign_btn.setToolTip("Assign the selected material to the model")
        self.assign_btn.setDefault(True)
        close = QtWidgets.QPushButton("Close")
        buttons.addWidget(self.new_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.bodies_btn)
        buttons.addWidget(self.assign_btn)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.new_btn.clicked.connect(self._new)
        self.assign_btn.clicked.connect(self._assign)
        self.bodies_btn.clicked.connect(self._assign_bodies)
        close.clicked.connect(self.accept)
        self.units.currentTextChanged.connect(lambda _u: self._show())
        self.search.textChanged.connect(self._filter)
        self.tree.currentItemChanged.connect(lambda *_: self._show())
        self.tree.itemDoubleClicked.connect(lambda it, _c: self._assign() if it.data(0, self.ROLE) else None)
        self.resize(980, 600)
        split.setSizes([380, 600])
        self._fill()
        if not (project.material is not None and self.select(project.material)):
            self.select(self.BUILT_IN, None)

    # ------------------------------------------------------------------ the tree
    def entries(self):
        """Every material in the tree, as :class:`fea.sldmat.LibraryMaterial` (built-in first)."""
        from ..materials import MATERIAL_CATEGORIES
        from ..sldmat import LibraryMaterial

        out = [LibraryMaterial(self.BUILT_IN, MATERIAL_CATEGORIES.get(n, "Other"), n, m)
               for n, m in MATERIAL_LIBRARY.items()]
        out += self.libraries
        out += [LibraryMaterial(self.CUSTOM, "Custom", m.name, m) for m in self.project.custom_materials]
        return out

    def materials(self) -> list[Material]:
        """The usable materials, in tree order."""
        return [e.material for e in self.entries() if e.material is not None]

    def _category_key(self, name: str):
        return (self.CATEGORY_ORDER.index(name) if name in self.CATEGORY_ORDER else len(self.CATEGORY_ORDER), )

    def _fill(self) -> None:
        self.tree.clear()
        libs: dict[str, QtWidgets.QTreeWidgetItem] = {}
        cats: dict[tuple[str, str], QtWidgets.QTreeWidgetItem] = {}
        grey = self.palette().color(QtGui.QPalette.Disabled, QtGui.QPalette.Text)
        entries = self.entries()
        order = {c: i for i, c in enumerate(dict.fromkeys(e.category for e in entries))}
        groups: dict[str, list] = {}
        for e in entries:
            groups.setdefault(e.library, []).append(e)
        for lib in [self.BUILT_IN] + [k for k in groups if k not in (self.BUILT_IN, self.CUSTOM)] + [self.CUSTOM]:
            top = QtWidgets.QTreeWidgetItem([lib])
            top.setIcon(0, self.style().standardIcon(QtWidgets.QStyle.SP_DirIcon))
            self.tree.addTopLevelItem(top)
            libs[lib] = top
            items = sorted(groups.get(lib, []),
                           key=lambda e: (self._category_key(e.category), order[e.category]))
            for e in items:
                key = (lib, e.category)
                if key not in cats:
                    cats[key] = QtWidgets.QTreeWidgetItem(top, [e.category])
                it = QtWidgets.QTreeWidgetItem(cats[key], [e.name])
                it.setData(0, self.ROLE, e)
                if e.material is None:
                    it.setForeground(0, grey)
                    it.setToolTip(0, f"Cannot be used: {e.problem}")
                elif e.note:
                    it.setToolTip(0, e.note)
            if lib == self.CUSTOM and not groups.get(lib):
                hint = QtWidgets.QTreeWidgetItem(top, ["(none yet - New custom material...)"])
                hint.setForeground(0, grey)
        libs[self.BUILT_IN].setExpanded(True)
        for (lib, _cat), it in cats.items():
            if lib == self.BUILT_IN:
                it.setExpanded(True)
        self.current.setText(f"Assigned: <b>{self.project.material.name}</b>" if self.project.material
                             else "Assigned: <i>none</i>")

    def _leaves(self):
        it = QtWidgets.QTreeWidgetItemIterator(self.tree)
        while it.value():
            item = it.value()
            if item.data(0, self.ROLE) is not None:
                yield item
            it += 1

    def select(self, what, library: str | None = None) -> bool:
        """Select a material (a :class:`Material`, or a name, optionally in ``library``); with
        ``what`` a library name and no material, select that library. True if found."""
        for item in self._leaves():
            e = item.data(0, self.ROLE)
            hit = (e.material == what if isinstance(what, Material) else
                   e.name == what and (library is None or e.library == library))
            if hit:
                parent = item.parent()
                while parent is not None:
                    parent.setHidden(False)
                    parent.setExpanded(True)
                    parent = parent.parent()
                item.setHidden(False)
                self.tree.setCurrentItem(item)
                self.tree.scrollToItem(item)
                return True
        if isinstance(what, str) and library is None:
            for i in range(self.tree.topLevelItemCount()):
                if self.tree.topLevelItem(i).text(0) == what:
                    self.tree.setCurrentItem(self.tree.topLevelItem(i))
                    return True
        return False

    def entry(self):
        """The selected tree entry (:class:`fea.sldmat.LibraryMaterial`), or None."""
        it = self.tree.currentItem()
        return it.data(0, self.ROLE) if it is not None else None

    def _filter(self, text: str) -> None:
        """Show only the materials whose name (or category) contains every word typed."""
        words = [w for w in "".join(c if c.isalnum() else " " for c in text.lower()).split()]

        def visit(item) -> bool:
            e = item.data(0, self.ROLE)
            if e is not None:
                hay = "".join(c for c in f"{e.name} {e.category}".lower() if c.isalnum())
                show = all(w in hay for w in words)
            else:
                show = False
                for i in range(item.childCount()):
                    show = visit(item.child(i)) or show
                if not words:
                    show = True
                elif show:
                    item.setExpanded(True)
            item.setHidden(not show)
            return show

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))

    # ------------------------------------------------------------------ the properties panel
    def _show(self) -> None:
        e = self.entry()
        if e is None:
            it = self.tree.currentItem()
            self.title.setText(it.text(0) if it is not None else "")
            self.source.setText("Select a material to see its properties")
            self.note.setText("")
            self.table.setRowCount(0)
            self.assign_btn.setEnabled(False)
            self.bodies_btn.setEnabled(False)
            return
        m = e.material
        self.title.setText(e.name)
        self.source.setText(f"{e.library} / {e.category}")
        unit = self.units.currentText()
        f = STRESS_UNITS[unit]
        rows = []
        if m is not None:
            dens = (f"{units.to_display(m.density, 'density'):.4g}", units.unit("density")) if m.density else ("-", "")
            alpha = (f"{units.to_display(m.alpha, 'expansion'):.4g}", units.unit("expansion")) if m.alpha else ("-", "")
            rows = [("Elastic modulus E", _fmt(m.E * f), unit), ("Poisson's ratio ν", f"{m.nu:g}", ""),
                    ("Shear modulus G", _fmt(m.G * f), unit),
                    ("Yield strength" + (" (tensile used)" if e.note else ""), _fmt(m.yield_strength * f), unit),
                    ("Tensile strength", _fmt(e.tensile_strength * f) if e.tensile_strength else "-",
                     unit if e.tensile_strength else ""),
                    ("Mass density", *dens), ("Thermal expansion α", *alpha)]
            if m.description and e.library == self.BUILT_IN:
                rows.append(("Condition", m.description, ""))
        self.table.setRowCount(len(rows))
        for r, cells in enumerate(rows):
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if c == 1:
                    item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.table.setItem(r, c, item)
        _fit_table(self, self.table)
        self.table.horizontalHeader().setStretchLastSection(True)
        if m is None:
            self.note.setStyleSheet("color: #c0392b;")
            self.note.setText(f"This material cannot be used: {e.problem}.")
        else:
            self.note.setStyleSheet(_HELP_STYLE)
            self.note.setText(e.note[:1].upper() + e.note[1:] + "." if e.note else "")
        self.assign_btn.setEnabled(m is not None)
        self.bodies_btn.setEnabled(m is not None and self.project.has_model)

    def showEvent(self, e: QtGui.QShowEvent) -> None:
        super().showEvent(e)
        _fit_table(self, self.table)

    # ------------------------------------------------------------------ buttons
    def _new(self) -> None:
        dlg = CustomMaterialDialog(self)
        if dlg.exec() and dlg.material is not None:
            self.project.custom_materials.append(dlg.material)
            self._fill()
            self._filter(self.search.text())
            self.select(dlg.material.name, self.CUSTOM)

    def _selected_material(self) -> Material | None:
        e = self.entry()
        if e is None or e.material is None:
            QtWidgets.QMessageBox.information(self, "Material", "Select a material first." if e is None
                                              else f"{e.name} cannot be used: {e.problem}.")
            return None
        return e.material

    def _assign_bodies(self) -> None:
        m = self._selected_material()
        if m is not None:
            self.for_bodies = m
            self.accept()

    def _assign(self, *_args) -> None:
        m = self._selected_material()
        if m is None:
            return
        self.project.set_material(m)
        self.assigned.emit(m)
        self.current.setText(f"Assigned: <b>{m.name}</b>")


def _fit_table(dialog: QtWidgets.QDialog, table: QtWidgets.QTableWidget, pad: int = 18) -> None:
    """Size the columns to their text plus padding, and widen the dialog to show them all.

    Run it again once the dialog is shown: before that the style's cell padding is not known
    yet and the columns come out too narrow (text cut off with '...').
    """
    table.resizeColumnsToContents()
    for c in range(table.columnCount()):
        table.setColumnWidth(c, table.columnWidth(c) + pad)
    need = (sum(table.columnWidth(c) for c in range(table.columnCount()))
            + table.verticalScrollBar().sizeHint().width() + 2 * table.frameWidth())
    margins = dialog.layout().contentsMargins() if dialog.layout() else QtCore.QMargins()
    need += margins.left() + margins.right()
    screen = dialog.screen()
    if screen is not None:
        need = min(need, screen.availableGeometry().width() - 40)
    if need > dialog.width():
        dialog.resize(need, dialog.height())


def _fmt(v: float) -> str:
    if abs(v) >= 1e9:
        return f"{v:.4g}"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.4g}"


# ---------------------------------------------------------------------------
# Mesh, new shape, 2D settings
# ---------------------------------------------------------------------------


class MeshDialog(QtWidgets.QDialog):
    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Mesh")
        s = project.mesh_settings
        form = QtWidgets.QFormLayout(self)
        t = project.characteristic_thickness()
        self.auto = QtWidgets.QCheckBox(f"Automatic ({units.fmt(project.default_mesh_size(), 'length', 4)})")
        self.auto.setToolTip(f"Half the part's typical section thickness (~{units.fmt(t, 'length', 3)}), so "
                             "there are about 2 elements through the thinnest sections.")
        self.auto.setChecked(s.size is None)
        self.size = UnitSpin(s.size or project.default_mesh_size(), "length", minimum=1e-6)
        self.size.setEnabled(s.size is not None)
        self.auto.toggled.connect(lambda on: self.size.setEnabled(not on))
        self.order = QtWidgets.QComboBox()
        self.order.addItem("Linear (tri3 / quad4 / tet4) - fast, too stiff in bending", 1)
        self.order.addItem("Quadratic (tri6 / quad9 / tet10) - recommended", 2)
        self.order.setCurrentIndex(s.order - 1)
        self.shape = QtWidgets.QComboBox()
        self.shape.addItem("Triangles", False)
        self.shape.addItem("Quadrilaterals", True)
        self.shape.setCurrentIndex(1 if s.quads else 0)
        self.shape.setEnabled(project.model_dim == 2)
        form.addRow(self.auto)
        form.addRow("Max element size", self.size)
        form.addRow("Element order", self.order)
        form.addRow("2D element shape", self.shape)
        form.addRow(_help(f"Typical section thickness ≈ {units.fmt(t, 'length', 3)}. Use quadratic elements "
                          "and about 2 or more elements through the thickness for accurate bending."
                          + (f" {len(project.mesh_controls)} mesh control(s) make it finer in places."
                             if project.mesh_controls else " Model > Mesh control makes it finer in places.")))
        if project.is_mesh_only:
            form.addRow(_help("This model was opened from a .msh file: its mesh is used as it is "
                              "(only the order can be raised)."))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.mesh_btn = buttons.addButton("Mesh", QtWidgets.QDialogButtonBox.AcceptRole)
        self.mesh_btn.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def settings(self) -> MeshSettings:
        return MeshSettings(size=None if self.auto.isChecked() else self.size.model_value(),
                            order=self.order.currentData(), quads=bool(self.shape.currentData()))


class NewShapeDialog(QtWidgets.QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New shape")
        layout = QtWidgets.QVBoxLayout(self)
        self.kind = QtWidgets.QComboBox()
        self.stack = QtWidgets.QStackedWidget()
        self.fields: dict[str, dict[str, QtWidgets.QDoubleSpinBox]] = {}
        for key, (label, _dim, spec) in SHAPES.items():
            self.kind.addItem(label, key)
            page = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(page)
            self.fields[key] = {}
            for name, text, default in spec:
                s = UnitSpin(default, "length", minimum=1e-6, decimals=4 if units.is_us() else 3)
                form.addRow(text.replace(" (mm)", ""), s)
                self.fields[key][name] = s
            self.stack.addWidget(page)
        self.kind.currentIndexChanged.connect(self.stack.setCurrentIndex)
        layout.addWidget(self.kind)
        layout.addWidget(self.stack)
        layout.addWidget(_help("2D shapes lie in the x-y plane; use them for plane stress / strain."))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def shape(self) -> tuple[str, dict[str, float]]:
        key = self.kind.currentData()
        return key, {name: s.model_value() for name, s in self.fields[key].items()}


class ModelSettingsDialog(QtWidgets.QDialog):
    """2D settings: thickness and plane stress / plane strain."""

    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model settings")
        form = QtWidgets.QFormLayout(self)
        self.thickness = UnitSpin(project.thickness, "length", minimum=1e-9)
        self.plane = QtWidgets.QComboBox()
        self.plane.addItem("Plane stress (thin plate)", "stress")
        self.plane.addItem("Plane strain (long body)", "strain")
        self.plane.setCurrentIndex(0 if project.plane == "stress" else 1)
        form.addRow("Thickness", self.thickness)
        form.addRow("2D assumption", self.plane)
        form.addRow(_help("Distributed loads on 2D edges act on edge length × thickness."))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def values(self) -> tuple[float, str]:
        return self.thickness.model_value(), self.plane.currentData()


class SolveDialog(QtWidgets.QDialog):
    """Options for the static solve: gravity (rho g body force) and a uniform temperature change."""

    DIRECTIONS = [("-Y", (0, -1, 0)), ("+Y", (0, 1, 0)), ("-X", (-1, 0, 0)), ("+X", (1, 0, 0)),
                  ("-Z", (0, 0, -1)), ("+Z", (0, 0, 1))]

    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Solve")
        form = QtWidgets.QFormLayout(self)
        m = project.material
        lines = [f"<b>{project.name}</b> ({project.model_dim}D"
                 + (f", plane {project.plane}, thickness {units.fmt(project.thickness, 'length', 5)}"
                    if project.model_dim == 2 else "")
                 + ")",
                 f"Material: {m.name if m else '<i>none</i>'}",
                 f"{len(project.fixtures)} fixture(s), {len(project.loads)} load(s)",
                 f"Mesh: {project.mesh.n_elements} elements, {project.mesh.n_nodes} nodes"
                 if project.mesh is not None else "Mesh: <i>none</i>"]
        info = QtWidgets.QLabel("<br>".join(lines))
        form.addRow(info)
        self.gravity = QtWidgets.QCheckBox("Include gravity (self-weight, ρ·g)")
        self.gravity.setChecked(project.gravity_on)
        density = m.density if m else None
        self.gravity.setEnabled(density is not None)
        if density is None and m is not None:
            self.gravity.setToolTip(f"{m.name} has no density")
        self.direction = QtWidgets.QComboBox()
        current = project.gravity_direction or ((0, -1, 0) if project.ndim == 2 else (0, 0, -1))
        for label, vec in self.DIRECTIONS:
            if project.ndim == 2 and vec[2] != 0:
                continue
            self.direction.addItem(label, vec)
            if all(abs(a - b) < 1e-9 for a, b in zip(vec, current)):
                self.direction.setCurrentIndex(self.direction.count() - 1)
        self.g = UnitSpin(project.gravity_magnitude, "acceleration", minimum=1e-6, decimals=5)
        form.addRow(self.gravity)
        form.addRow("Gravity direction", self.direction)
        form.addRow("g", self.g)
        for w in (self.direction, self.g):
            w.setEnabled(self.gravity.isChecked())
            self.gravity.toggled.connect(w.setEnabled)
        alpha = m.alpha if m else None
        self.thermal = QtWidgets.QCheckBox("Temperature change (thermal expansion, α·ΔT)")
        self.thermal.setChecked(bool(project.delta_T))
        self.thermal.setEnabled(alpha is not None or bool(project.delta_T))
        if alpha is None and m is not None:
            self.thermal.setToolTip(f"{m.name} has no thermal expansion coefficient")
        self.delta_T = UnitSpin(project.delta_T or 50.0, "temperature_change", minimum=-2000, maximum=2000,
                                decimals=3)
        alpha_text = (f"α = {units.to_display(alpha, 'expansion'):.4g} {units.unit('expansion')}"
                      if alpha is not None else "the material has no α")
        self.alpha_label = QtWidgets.QLabel(alpha_text)
        form.addRow(self.thermal)
        form.addRow("ΔT (whole part)", self.delta_T)
        form.addRow("", self.alpha_label)
        self.delta_T.setEnabled(self.thermal.isChecked())
        self.thermal.toggled.connect(self.delta_T.setEnabled)
        form.addRow(_help("Static linear-elastic solve: equilibrium (weak form, element by element), "
                          "strain-displacement, Hooke's law with thermal strain α·ΔT; then equilibrium "
                          "and compatibility checks. A free part only grows with ΔT; supports that stop "
                          "it growing cause thermal stress."))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.solve_btn = buttons.addButton("Solve", QtWidgets.QDialogButtonBox.AcceptRole)
        self.solve_btn.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def apply(self) -> None:
        self.project.set_gravity(self.gravity.isChecked(), self.direction.currentData(), self.g.model_value())
        dt = self.delta_T.model_value() if self.thermal.isChecked() else 0.0
        if dt != self.project.delta_T:
            self.project.set_temperature_change(dt)


class VerificationDialog(QtWidgets.QDialog):
    """Results of the verification benchmarks (``python -m fea verify``) as a table."""

    COLUMNS = ["Case", "Quantity", "Expected", "FEA", "Unit", "Error %", "Limit %", "Result", "Reference"]

    def __init__(self, checks: list[dict], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Verification benchmarks")
        layout = QtWidgets.QVBoxLayout(self)
        failed = [c for c in checks if not c["passed"]]
        self.summary = QtWidgets.QLabel(
            f"<b>{len(checks) - len(failed)} of {len(checks)} checks passed.</b> Each benchmark is built, "
            "meshed and solved like a model in the app, then compared with its hand calculation. Constant "
            "stress states and force totals must match to round-off; beam theory, Heywood's Kt and Lamé to "
            "a few percent (theory approximations plus mesh error).")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QtWidgets.QTableWidget(len(checks), len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        dark = self.palette().color(QtGui.QPalette.Base).lightness() < 128
        good, bad = ("#3fb950", "#ff7b72") if dark else ("#0a7a1e", "#b3261e")
        for r, c in enumerate(checks):
            cells = [c["case"], c["quantity"], f"{c['expected']:.6g}", f"{c['computed']:.6g}", c["unit"],
                     f"{c['error_percent']:.3g}", f"{c['tolerance']:g}", "pass" if c["passed"] else "FAIL",
                     c["reference"]]
            for col, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if 2 <= col <= 6:
                    item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                if col == 7:
                    item.setForeground(QtGui.QColor(good if c["passed"] else bad))
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(r, col, item)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        text = "\t".join(self.COLUMNS) + "\n" + "\n".join(
            "\t".join(self.table.item(r, col).text() for col in range(len(self.COLUMNS)))
            for r in range(len(checks)))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        copy = buttons.addButton("Copy table", QtWidgets.QDialogButtonBox.ActionRole)
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(text))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(1100, 480)
        _fit_table(self, self.table)

    def showEvent(self, e: QtGui.QShowEvent) -> None:
        super().showEvent(e)
        _fit_table(self, self.table)


class ReportDialog(QtWidgets.QDialog):
    """Read-only text (the solver report)."""

    def __init__(self, title: str, text: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QtWidgets.QVBoxLayout(self)
        view = QtWidgets.QPlainTextEdit(text)
        view.setReadOnly(True)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        view.setFont(font)
        layout.addWidget(view)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        copy = buttons.addButton("Copy", QtWidgets.QDialogButtonBox.ActionRole)
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(text))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(820, 420)


class MathDialog(QtWidgets.QDialog):
    """Show the math: D, one element's B and k_e, K, F, the reduced system, u, strain, stress and
    the reactions of the solved model, with its own numbers (see :mod:`fea.explain`)."""

    def __init__(self, result, parent=None) -> None:
        super().__init__(parent)
        from .. import explain

        self._explain = explain
        self.result = result
        self.setWindowTitle("Show the math")
        layout = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.block = QtWidgets.QComboBox()
        for name, n in explain.element_count(result):
            self.block.addItem(f"{name} ({n})", n)
        self.element = QtWidgets.QSpinBox()
        self.element.setMinimum(1)
        self.element.setToolTip("Element number within the chosen type")
        top.addWidget(QtWidgets.QLabel("Element type"))
        top.addWidget(self.block)
        top.addWidget(QtWidgets.QLabel("Element"))
        top.addWidget(self.element)
        top.addStretch(1)
        layout.addLayout(top)
        n = result.load_case.n_dofs
        layout.addWidget(_help(
            f"The steps of the solve with this model's numbers, in the solver's units (mm, N, MPa). "
            f"Whole matrices are printed up to {explain.MAX_SIZE} rows; this model has {n} unknowns"
            + (". " if n <= explain.MAX_SIZE else " - mesh a 2D shape coarsely with linear elements to see all "
               "of K. ")
            + "Pick an element to see its B, kₑ, strains and stresses."))
        self.view = QtWidgets.QTextBrowser()
        self.view.setOpenExternalLinks(False)
        layout.addWidget(self.view, 1)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        copy = buttons.addButton("Copy", QtWidgets.QDialogButtonBox.ActionRole)
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.view.toPlainText()))
        self.save_btn = buttons.addButton("Save HTML...", QtWidgets.QDialogButtonBox.ActionRole)
        self.save_btn.clicked.connect(lambda: self.save())
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.block.currentIndexChanged.connect(self._block_changed)
        self.element.valueChanged.connect(lambda _v: self._show())
        self.resize(900, 700)
        self._block_changed()

    def _block_changed(self, *_args) -> None:
        self.element.blockSignals(True)
        self.element.setMaximum(max(1, int(self.block.currentData() or 1)))
        self.element.setValue(1)
        self.element.blockSignals(False)
        self._show()

    def html(self) -> str:
        return self._explain.explain_html(self.result, block=max(0, self.block.currentIndex()),
                                          element=self.element.value() - 1)

    def _show(self) -> None:
        try:
            page = self.html()
        except Exception as exc:          # e.g. an element type the page cannot explain
            page = f"<p style='color:#c0392b'>Cannot show this element: {exc}</p>"
        bar = self.view.verticalScrollBar().value()
        self.view.setHtml(page)
        self.view.verticalScrollBar().setValue(bar)

    def save(self, path: str | None = None) -> str | None:
        if not path:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the math", "fea math.html",
                                                            "Web page (*.html)")
            if not path:
                return None
        from pathlib import Path

        Path(path).write_text(self.html(), encoding="utf-8")
        return str(path)


class ConvergenceDialog(QtWidgets.QDialog):
    """Settings for the automatic mesh convergence study."""

    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Mesh convergence")
        form = QtWidgets.QFormLayout(self)
        form.addRow(_help("Solves the model on finer and finer meshes until the results stop changing. "
                          "Adaptive refinement makes elements smaller only where the estimated error is "
                          "high (like SolidWorks' h-adaptive); uniform refinement shrinks every element."))
        self.method = QtWidgets.QComboBox()
        self.method.addItem("Adaptive (refine where the error is high)", True)
        self.method.addItem("Uniform (refine everywhere)", False)
        self.tol = _spin(2.0, minimum=0.01, maximum=50, decimals=2, suffix=" %")
        self.target = _spin(5.0, minimum=0.1, maximum=50, decimals=1, suffix=" %")
        self.iters = QtWidgets.QSpinBox()
        self.iters.setRange(2, 15)
        self.iters.setValue(6)
        self.max_el = QtWidgets.QSpinBox()
        self.max_el.setRange(1000, 2_000_000)
        self.max_el.setSingleStep(10_000)
        self.max_el.setValue(40_000)
        self.c_disp = QtWidgets.QCheckBox("Max displacement")
        self.c_energy = QtWidgets.QCheckBox("Strain energy")
        self.c_stress = QtWidgets.QCheckBox("Max von Mises stress")
        for c in (self.c_disp, self.c_energy, self.c_stress):
            c.setChecked(True)
        crit = QtWidgets.QVBoxLayout()
        for c in (self.c_disp, self.c_energy, self.c_stress):
            crit.addWidget(c)
        form.addRow("Refinement", self.method)
        form.addRow("Converged when changes <", self.tol)
        form.addRow("Converge on", crit)
        form.addRow("Target error (adaptive)", self.target)
        form.addRow("Max iterations", self.iters)
        form.addRow("Max elements", self.max_el)
        form.addRow(_help("Peak stresses at sharp inside corners, point loads and fixed edges never "
                          "converge (stress singularities); the study detects this and judges convergence "
                          "on displacement and energy instead."))
        self.error = QtWidgets.QLabel()
        self.error.setStyleSheet("color: #c0392b;")
        form.addRow(self.error)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        run = buttons.addButton("Run", QtWidgets.QDialogButtonBox.AcceptRole)
        run.setDefault(True)
        buttons.accepted.connect(self._ok)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _ok(self) -> None:
        if not self.criteria():
            self.error.setText("choose at least one quantity to converge on")
            return
        self.accept()

    def criteria(self) -> tuple[str, ...]:
        return tuple(name for name, box in (("displacement", self.c_disp), ("energy", self.c_energy),
                                            ("stress", self.c_stress)) if box.isChecked())

    def options(self) -> dict:
        return dict(adaptive=bool(self.method.currentData()), tolerance=self.tol.value() / 100,
                    target_error=self.target.value() / 100, max_iterations=self.iters.value(),
                    max_elements=self.max_el.value(), criteria=self.criteria())


class ConvergenceResultsDialog(QtWidgets.QDialog):
    """Table and small-multiple charts of a convergence study."""

    def __init__(self, study, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Mesh convergence results")
        layout = QtWidgets.QVBoxLayout(self)
        status = QtWidgets.QLabel(("<b style='color:#0aac23'>Converged</b>: " if study.converged
                                   else "<b style='color:#dc3c3d'>Not converged</b>: ") + study.reason)
        status.setWordWrap(True)
        layout.addWidget(status)
        L, E, S = units.unit("length"), units.unit("energy"), units.unit("stress")
        cols = ["Iteration", "Elements", "Unknowns", f"Max |u| ({L})", "Δ", f"Strain energy ({E})", "Δ",
                f"Max von Mises ({S})", "Δ", "Est. error (%)", "Time (s)"]
        table = QtWidgets.QTableWidget(len(study.steps), len(cols))
        table.setHorizontalHeaderLabels(cols)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)

        def pct(x):
            return "" if x is None else f"{100 * x:.2f} %"
        for r, s in enumerate(study.steps):
            cells = [str(s.iteration), f"{s.n_elements:,}", f"{s.dofs:,}",
                     f"{units.to_display(s.max_displacement, 'length'):.6g}", pct(s.change_displacement),
                     f"{units.to_display(s.strain_energy, 'energy'):.6g}", pct(s.change_energy),
                     f"{units.to_display(s.max_von_mises, 'stress'):.5g}", pct(s.change_von_mises),
                     f"{s.error_percent:.2f}", f"{s.seconds:.1f}"]
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                table.setItem(r, c, item)
        table.resizeColumnsToContents()
        table.setMaximumHeight(table.verticalHeader().length() + table.horizontalHeader().height() + 6)
        layout.addWidget(table)
        try:
            layout.addWidget(self._charts(study), 1)
        except Exception as exc:  # matplotlib missing: the table is still there
            layout.addWidget(QtWidgets.QLabel(f"(charts unavailable: {exc})"))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        copy = buttons.addButton("Copy table", QtWidgets.QDialogButtonBox.ActionRole)
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(study.table()))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(1050, 780)

    @staticmethod
    def _charts(study):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        ink, muted, grid, series = "#30343b", "#6b7078", "#e3e6ea", "#257de0"
        x = [s.dofs for s in study.steps]
        panels = [(f"Max displacement ({units.unit('length')})",
                   [units.to_display(s.max_displacement, "length") for s in study.steps]),
                  (f"Strain energy ({units.unit('energy')})",
                   [units.to_display(s.strain_energy, "energy") for s in study.steps]),
                  (f"Max von Mises stress ({units.unit('stress')})",
                   [units.to_display(s.max_von_mises, "stress") for s in study.steps]),
                  ("Estimated error (%)", [s.error_percent for s in study.steps])]
        fig = Figure(figsize=(10, 5.6), dpi=100, facecolor="white", layout="constrained")
        axes = fig.subplots(2, 2)
        for ax, (title, y) in zip(axes.ravel(), panels):
            ax.plot(x, y, color=series, linewidth=2, marker="o", markersize=7,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.set_title(title, fontsize=10, color=ink, loc="left")
            ax.set_xlabel("unknowns (degrees of freedom)", fontsize=8.5, color=muted)
            ax.tick_params(colors=muted, labelsize=8.5)
            ax.grid(True, color=grid, linewidth=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(grid)
            ax.annotate(f"{y[-1]:.4g}", (x[-1], y[-1]), textcoords="offset points", xytext=(6, 6),
                        fontsize=8.5, color=ink)
            ax.margins(x=0.12, y=0.18)
        return FigureCanvasQTAgg(fig)


class GraphDialog(QtWidgets.QDialog):
    """Graph of a result along the part: e.g. the deflection curve of a beam.

    The part is cut into slices along the chosen axis; each point of the graph is one slice
    (by default the value with the largest magnitude in it, which gives the deflection curve).
    """

    STATS = [("Largest magnitude (keeps sign)", "absmax"), ("Average", "mean"),
             ("Maximum", "max"), ("Minimum", "min")]

    def __init__(self, result, parent=None) -> None:
        super().__init__(parent)
        self.result = result
        self.setWindowTitle("Result graph")
        layout = QtWidgets.QVBoxLayout(self)
        controls = QtWidgets.QHBoxLayout()
        self.quantity = QtWidgets.QComboBox()
        self.quantity.addItems(result.available_fields())
        self.axis = QtWidgets.QComboBox()
        axes = "XYZ"[: result.ndim]
        self.axis.addItems([f"along {a}" for a in axes])
        mesh = result.mesh
        ext = np.ptp(mesh.nodes[:, : result.ndim], axis=0)
        self.axis.setCurrentIndex(int(np.argmax(ext)))
        comps = [f"Displacement {a}" for a in axes]
        biggest = max(comps, key=lambda c: float(np.abs(result.field(c)).max()))
        self.quantity.setCurrentText(biggest)
        self.stat = QtWidgets.QComboBox()
        for label, key in self.STATS:
            self.stat.addItem(label, key)
        self.slices = QtWidgets.QSpinBox()
        self.slices.setRange(5, 500)
        self.slices.setValue(60)
        self.slices.setSuffix(" slices")
        for w, lab in ((self.quantity, "Show"), (self.axis, ""), (self.stat, "Per slice"), (self.slices, "")):
            if lab:
                controls.addWidget(QtWidgets.QLabel(lab))
            controls.addWidget(w)
        controls.addStretch(1)
        layout.addLayout(controls)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure

        self.figure = Figure(figsize=(8.5, 4.6), dpi=100, facecolor="white", layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        layout.addWidget(self.canvas, 1)
        self.note = _help("")
        layout.addWidget(self.note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        export = buttons.addButton("Export CSV...", QtWidgets.QDialogButtonBox.ActionRole)
        export.clicked.connect(self._export)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for w in (self.quantity, self.axis, self.stat):
            w.currentIndexChanged.connect(self._draw)
        self.slices.valueChanged.connect(self._draw)
        self.resize(980, 640)
        self._draw()

    def curve(self) -> tuple[np.ndarray, np.ndarray]:
        """(slice centre positions, statistic of the quantity in each slice)."""
        r = self.result
        q = self.quantity.currentText()
        x = units.to_display(r.mesh.nodes[:, self.axis.currentIndex()], "length")
        v = units.to_display(np.asarray(r.field(q), dtype=float), units.field_quantity(q))
        used = np.zeros(r.mesh.n_nodes, dtype=bool)
        for b in r.mesh.domain_blocks():
            used[b.connectivity.ravel()] = True
        x, v = x[used & np.isfinite(v)], v[used & np.isfinite(v)]
        n = self.slices.value()
        edges = np.linspace(x.min(), x.max(), n + 1)
        which = np.clip(np.digitize(x, edges) - 1, 0, n - 1)
        stat = self.stat.currentData()
        pos, val = [], []
        for k in range(n):
            vk = v[which == k]
            if vk.size == 0:
                continue
            pos.append((edges[k] + edges[k + 1]) / 2)
            if stat == "absmax":
                val.append(vk[np.argmax(np.abs(vk))])
            else:
                val.append(getattr(np, stat)(vk))
        return np.asarray(pos), np.asarray(val)

    def _draw(self, *_args) -> None:
        pos, val = self.curve()
        q = self.quantity.currentText()
        unit = units.unit(units.field_quantity(q))
        axis = "XYZ"[self.axis.currentIndex()]
        ink, muted, grid, series = "#30343b", "#6b7078", "#e3e6ea", "#257de0"
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.plot(pos, val, color=series, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.8, label=q)
        if val.size and val.min() < 0 < val.max():
            ax.axhline(0, color=muted, linewidth=0.8)
        self.yield_state = self._draw_yield(ax, q, val, unit)
        ax.set_title(f"{q} along {axis}", loc="left", fontsize=11, color=ink)
        ax.set_xlabel(f"position {axis} ({units.unit('length')})", fontsize=9, color=muted)
        ax.set_ylabel(f"{q}" + (f" ({unit})" if unit else ""), fontsize=9, color=muted)
        ax.tick_params(colors=muted, labelsize=8.5)
        ax.grid(True, color=grid, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        if val.size:
            k = int(np.argmax(np.abs(val)))
            ax.annotate(f"{val[k]:.4g}{(' ' + unit) if unit else ''} at {axis} = {pos[k]:.4g}",
                        (pos[k], val[k]), textcoords="offset points", xytext=(8, 8), fontsize=9, color=ink)
        self.canvas.draw_idle()
        self.note.setText(f"Each point is one of {self.slices.value()} slices along {axis}; the value is the "
                          f"{self.stat.currentText().lower()} of the nodes in that slice.")

    #: one colour and dash per material (in the order of result.materials), never cycled past 4
    _YIELD_STYLES = [("#c62828", "--"), ("#6a1b9a", "-."), ("#ef6c00", ":"), ("#00695c", (0, (5, 2, 1, 2)))]

    def _draw_yield(self, ax, q: str, val: np.ndarray, unit: str) -> dict | None:
        """Yield strength as a dashed line with a legend entry, for von Mises and Tresca stress;
        a model of several materials gets a line per material, each compared with the highest
        stress inside that material.

        A yield strength far above the curve would squash it, so then only the legend says it.
        """
        r = self.result
        mats = list(getattr(r, "materials", None) or [getattr(r, "material", None)])
        if q not in ("von Mises stress", "Tresca stress") or not val.size or not all(
                getattr(m, "yield_strength", None) for m in mats):
            return None
        u = f" {unit}" if unit else ""
        top = max(float(np.max(val)), 0.0)
        if len(mats) == 1:
            groups = [(mats[0], float(np.max(val)), "Yield strength")]
        else:
            groups = []
            for i, (m, nodes) in enumerate(zip(mats, r.region_nodes())):
                own = units.to_display(np.asarray(r.material_field(q, i), dtype=float), "stress")
                groups.append((m, float(np.max(own[nodes])) if len(nodes) else 0.0, f"Yield {m.name}"))
            top = max([top] + [g[1] for g in groups])
        lines = []
        for k, (m, vmax, name) in enumerate(groups):
            sy = float(units.to_display(m.yield_strength, "stress"))
            exceeded = vmax > sy
            if exceeded:
                label = f"{name} {sy:.4g}{u}: exceeded (max {vmax:.4g}{u})"
            else:
                label = f"{name} {sy:.4g}{u}: not reached" + (f" (factor of safety {sy / vmax:.3g})"
                                                              if vmax > 0 else "")
            drawn = sy <= 1.5 * top
            color, dash = self._YIELD_STYLES[min(k, len(self._YIELD_STYLES) - 1)]
            style = dict(color=color, linestyle=dash, linewidth=1.5, label=label)
            if drawn:
                ax.axhline(sy, **style)
            else:
                ax.plot([], [], **style)                  # legend entry only
            lines.append({"value": sy, "max": vmax, "exceeded": exceeded, "drawn": drawn, "label": label,
                          "material": m.name})
        ax.legend(loc="best", fontsize=8.5, frameon=False)
        state = dict(lines[0])
        state.update(lines=lines, exceeded=any(x["exceeded"] for x in lines),
                     drawn=any(x["drawn"] for x in lines))
        return state

    def _export(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export graph data", "graph.csv", "CSV (*.csv)")
        if not path:
            return
        pos, val = self.curve()
        axis = "XYZ"[self.axis.currentIndex()]
        with open(path, "w", encoding="utf-8") as f:
            q = self.quantity.currentText()
            u = units.unit(units.field_quantity(q))
            f.write(f"position_{axis}_{units.unit('length')},{q}" + (f" ({u})" if u else "") + "\n")
            for a, b in zip(pos, val):
                f.write(f"{a:.9g},{b:.9g}\n")
