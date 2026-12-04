"""Dialogs: fixtures, loads, material library, mesh settings, new shape, 2D settings."""

from __future__ import annotations

import warnings

from PySide6 import QtCore, QtGui, QtWidgets

from ..materials import MATERIAL_LIBRARY, STRESS_UNITS, Material
from .project import DIM_NAMES, SHAPES, Fixture, Load, MeshSettings, Project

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
        layout.addWidget(_help(help_text))
        layout.addWidget(self.error)
        layout.addWidget(self.buttons)
        picker.changed.connect(lambda: self.previewChanged.emit(picker.checked()))
        self.resize(420, 560)

    def _submit(self) -> None:
        try:
            new, old = self._build()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.submitted.emit(new, old)
        self.accept()


class FixtureDialog(_ItemDialog):
    """Add or edit a fixture (fully fixed, or fixed in chosen directions)."""

    def __init__(self, project: Project, fixture: Fixture | None = None, selection=None, parent=None) -> None:
        super().__init__(project, "Edit fixture" if fixture else "Add fixture", parent)
        self.old = fixture
        self.name = QtWidgets.QLineEdit(fixture.name if fixture else "")
        self.name.setPlaceholderText("automatic")
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(["Fixed (all directions)", "Fixed in selected directions (roller / slider)"])
        self.boxes = {}
        row = QtWidgets.QHBoxLayout()
        for c in "xyz"[: project.ndim]:
            cb = QtWidgets.QCheckBox(c.upper())
            cb.setChecked(True)
            self.boxes[c] = cb
            row.addWidget(cb)
        row.addStretch(1)
        self.form.addRow("Name", self.name)
        self.form.addRow("Type", self.kind)
        self.form.addRow("Directions", row)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        if fixture and len(fixture.components) < project.ndim:
            self.kind.setCurrentIndex(1)
            for c, cb in self.boxes.items():
                cb.setChecked(c in fixture.components)
        self._kind_changed()
        self.picker = EntityPicker(project, project.allowed_dims("fixture"))
        if fixture:
            self.picker.set_checked(fixture.dim, fixture.tags)
        elif selection and selection[1]:
            self.picker.set_checked(*selection)
        self._finish_layout(self.picker, "Click points, edges or faces in the 3D view (Ctrl+click for "
                                         "several), or tick them in the list. A fixture sets the chosen "
                                         "displacement components to zero.")

    def _kind_changed(self) -> None:
        partial = self.kind.currentIndex() == 1
        for cb in self.boxes.values():
            cb.setEnabled(partial)
            if not partial:
                cb.setChecked(True)

    def _build(self):
        checked = self.picker.checked()
        if not checked:
            raise ValueError("nothing selected")
        comps = "".join(c for c, cb in self.boxes.items() if cb.isChecked())
        name = self.name.text().strip() or (self.old.name if self.old else None)
        return self.project.make_fixture(checked[0], checked[1], comps, name), self.old


class LoadDialog(_ItemDialog):
    """Add or edit a force, pressure or traction load."""

    DIRECTIONS = [("+X", (1, 0, 0)), ("-X", (-1, 0, 0)), ("+Y", (0, 1, 0)), ("-Y", (0, -1, 0)),
                  ("+Z", (0, 0, 1)), ("-Z", (0, 0, -1)), ("Custom vector", None)]
    KINDS = [("Force (N)", "force"), ("Pressure (MPa)", "pressure"), ("Traction (MPa)", "traction")]

    def __init__(self, project: Project, load: Load | None = None, selection=None, parent=None) -> None:
        super().__init__(project, "Edit load" if load else "Add load", parent)
        self.old = load
        self.name = QtWidgets.QLineEdit(load.name if load else "")
        self.name.setPlaceholderText("automatic")
        self.kind = QtWidgets.QComboBox()
        for label, key in self.KINDS:
            self.kind.addItem(label, key)
        self.magnitude = _spin(load.magnitude if load else 1000.0, decimals=4)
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
        self.form.addRow("Name", self.name)
        self.form.addRow("Type", self.kind)
        self.form.addRow("Magnitude", self.magnitude)
        self.form.addRow("Force is", self.distribution)
        self.form.addRow("Direction", self.direction)
        self.form.addRow("", self.custom_widget)
        self.picker = EntityPicker(project, project.allowed_dims("force"))
        self.info = _help("")
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.direction.currentIndexChanged.connect(self._direction_changed)
        if load:
            self.kind.setCurrentIndex([k for _, k in self.KINDS].index(load.kind))
            if load.direction is not None:
                self._set_direction(load.direction)
        else:
            self.direction.setCurrentIndex(self.direction.findText("-Y" if project.ndim == 2 else "-Z"))
        self._kind_changed()
        self._direction_changed()
        if load:
            self.picker.set_checked(load.dim, load.tags)
        elif selection and selection[1]:
            self.picker.set_checked(*selection)
        self._finish_layout(self.picker, "Click the points, edges or faces that carry the load in the 3D "
                                         "view (Ctrl+click for several), or tick them in the list.")
        self.layout().insertWidget(1, self.info)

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
        self.form.setRowVisible(self.direction, not pressure)
        self.form.setRowVisible(self.distribution, kind == "force")
        self._update_custom_row()
        self.magnitude.setSuffix(" N" if kind == "force" else " MPa")
        boundary = DIM_NAMES[self.project.model_dim - 1].lower() + "s"
        texts = {
            "force": f"Force in N. 'Total': spread uniformly over the selected {boundary} or split "
                     "equally between points. 'Per item': every selected item gets the full force.",
            "pressure": f"Pressure on {boundary}, acting normal to the surface. Positive pushes into "
                        "the part, negative pulls (suction).",
            "traction": f"Force per unit area on {boundary}, in the chosen direction"
                        + (f" (in 2D it acts on edge length x thickness = {self.project.thickness:g} mm)."
                           if self.project.ndim == 2 else "."),
        }
        self.info.setText(texts[kind])
        self.picker.set_dims(self.project.allowed_dims(kind))

    def _direction_changed(self) -> None:
        self._update_custom_row()

    def _update_custom_row(self) -> None:
        show = self.kind.currentData() != "pressure" and self.direction.currentData() is None
        self.form.setRowVisible(self.custom_widget, show)

    def _build(self):
        checked = self.picker.checked()
        if not checked:
            raise ValueError("nothing selected")
        kind = self.kind.currentData()
        vec = self.direction.currentData()
        if vec is None:
            vec = tuple(s.value() for s in self.custom)
        name = self.name.text().strip() or (self.old.name if self.old else None)
        return self.project.make_load(kind, checked[0], checked[1], self.magnitude.value(),
                                      None if kind == "pressure" else vec, name,
                                      self.distribution.currentData()), self.old


# ---------------------------------------------------------------------------
# Material library
# ---------------------------------------------------------------------------


class CustomMaterialDialog(QtWidgets.QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New custom material")
        form = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit()
        self.E = _spin(200000, minimum=0, decimals=1, suffix=" MPa")
        self.nu = _spin(0.30, minimum=-0.99, maximum=0.499, decimals=4)
        self.sy = _spin(250, minimum=0, decimals=1, suffix=" MPa")
        self.use_g = QtWidgets.QCheckBox("Enter shear modulus G (otherwise E/(2(1+ν)))")
        self.G = _spin(76923.1, minimum=0, decimals=1, suffix=" MPa")
        self.G.setEnabled(False)
        self.use_g.toggled.connect(self.G.setEnabled)
        self.desc = QtWidgets.QLineEdit()
        self.use_rho = QtWidgets.QCheckBox("Enter density (needed for gravity)")
        self.rho = _spin(7850, minimum=1e-6, decimals=1, suffix=" kg/m³")
        self.rho.setEnabled(False)
        self.use_rho.toggled.connect(self.rho.setEnabled)
        form.addRow("Name", self.name)
        form.addRow("Elastic modulus E", self.E)
        form.addRow("Poisson's ratio ν", self.nu)
        form.addRow("Yield strength", self.sy)
        form.addRow(self.use_g)
        form.addRow("Shear modulus G", self.G)
        form.addRow(self.use_rho)
        form.addRow("Density ρ", self.rho)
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
                self.material = Material(self.name.text().strip(), E=self.E.value(), nu=self.nu.value(),
                                         yield_strength=self.sy.value(),
                                         G=self.G.value() if self.use_g.isChecked() else None,
                                         description=self.desc.text().strip() or "custom",
                                         density=self.rho.value() if self.use_rho.isChecked() else None)
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        if caught:
            QtWidgets.QMessageBox.warning(self, "Shear modulus", str(caught[0].message))
        self.accept()


class MaterialLibraryDialog(QtWidgets.QDialog):
    """Browse the material library, add custom materials and assign one to the model."""

    assigned = QtCore.Signal(object)

    COLUMNS = ["Material", "E", "ν", "G", "Yield strength", "Density", "Condition"]

    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Material library")
        layout = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Units:"))
        self.units = QtWidgets.QComboBox()
        self.units.addItems(list(STRESS_UNITS))
        self.units.setCurrentText("MPa")
        top.addWidget(self.units)
        top.addStretch(1)
        self.current = QtWidgets.QLabel()
        top.addWidget(self.current)
        layout.addLayout(top)
        self.table = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.doubleClicked.connect(self._assign)
        layout.addWidget(self.table, 1)
        layout.addWidget(_help("Typical room-temperature values (MatWeb / ASM). G = E / (2(1+ν)); density is used for gravity. "
                               "Units of the solver: mm, N, MPa. Double-click a row to assign it."))
        buttons = QtWidgets.QHBoxLayout()
        self.new_btn = QtWidgets.QPushButton("New custom material...")
        self.assign_btn = QtWidgets.QPushButton("Assign to model")
        self.assign_btn.setDefault(True)
        close = QtWidgets.QPushButton("Close")
        buttons.addWidget(self.new_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.assign_btn)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.new_btn.clicked.connect(self._new)
        self.assign_btn.clicked.connect(self._assign)
        close.clicked.connect(self.accept)
        self.units.currentTextChanged.connect(self._fill)
        self._fill()
        self.resize(820, 460)

    def materials(self) -> list[Material]:
        return list(MATERIAL_LIBRARY.values()) + list(self.project.custom_materials)

    def _fill(self) -> None:
        unit = self.units.currentText()
        mats = self.materials()
        self.table.setRowCount(len(mats))
        self.table.setHorizontalHeaderLabels(
            [c if c in ("Material", "ν", "Condition") else ("Density (kg/m³)" if c == "Density" else f"{c} ({unit})")
             for c in self.COLUMNS])
        for r, m in enumerate(mats):
            v = m.in_units(unit)
            cells = [m.name, _fmt(v["E"]), f"{m.nu:g}", _fmt(v["G"]), _fmt(v["yield_strength"]),
                     f"{m.density:,.0f}" if m.density else "-", m.description]
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if 1 <= c <= 5:
                    item.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                if m is self.project.material:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.current.setText(f"Assigned: <b>{self.project.material.name}</b>" if self.project.material
                             else "Assigned: <i>none</i>")

    def _new(self) -> None:
        dlg = CustomMaterialDialog(self)
        if dlg.exec() and dlg.material is not None:
            self.project.custom_materials.append(dlg.material)
            self._fill()
            self.table.selectRow(self.table.rowCount() - 1)

    def _assign(self, *_args) -> None:
        row = self.table.currentRow()
        if row < 0:
            QtWidgets.QMessageBox.information(self, "Material library", "Select a material first.")
            return
        m = self.materials()[row]
        self.project.set_material(m)
        self.assigned.emit(m)
        self._fill()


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
        self.auto = QtWidgets.QCheckBox(f"Automatic ({project.default_mesh_size():g} mm)")
        self.auto.setToolTip(f"Half the part's typical section thickness (~{t:.3g} mm), so there are "
                             "about 2 elements through the thinnest sections.")
        self.auto.setChecked(s.size is None)
        self.size = _spin(s.size or project.default_mesh_size(), minimum=1e-6, decimals=4, suffix=" mm")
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
        form.addRow(_help(f"Typical section thickness ≈ {t:.3g} mm. Use quadratic elements and about "
                          "2 or more elements through the thickness for accurate bending."))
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
        return MeshSettings(size=None if self.auto.isChecked() else self.size.value(),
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
                s = _spin(default, minimum=1e-6, decimals=3, suffix=" mm")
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
        return key, {name: s.value() for name, s in self.fields[key].items()}


class ModelSettingsDialog(QtWidgets.QDialog):
    """2D settings: thickness and plane stress / plane strain."""

    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Model settings")
        form = QtWidgets.QFormLayout(self)
        self.thickness = _spin(project.thickness, minimum=1e-9, decimals=4, suffix=" mm")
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
        return self.thickness.value(), self.plane.currentData()


class SolveDialog(QtWidgets.QDialog):
    """Options for the static solve: gravity (rho g body force)."""

    DIRECTIONS = [("-Y", (0, -1, 0)), ("+Y", (0, 1, 0)), ("-X", (-1, 0, 0)), ("+X", (1, 0, 0)),
                  ("-Z", (0, 0, -1)), ("+Z", (0, 0, 1))]

    def __init__(self, project: Project, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Solve")
        form = QtWidgets.QFormLayout(self)
        m = project.material
        lines = [f"<b>{project.name}</b> ({project.model_dim}D"
                 + (f", plane {project.plane}, thickness {project.thickness:g} mm" if project.model_dim == 2 else "")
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
        self.g = _spin(project.gravity_magnitude, minimum=1e-6, decimals=5, suffix=" m/s²")
        form.addRow(self.gravity)
        form.addRow("Gravity direction", self.direction)
        form.addRow("g", self.g)
        for w in (self.direction, self.g):
            w.setEnabled(self.gravity.isChecked())
            self.gravity.toggled.connect(w.setEnabled)
        form.addRow(_help("Static linear-elastic solve: equilibrium (weak form, element by element), "
                          "strain-displacement, Hooke's law; then equilibrium and compatibility "
                          "checks. Thermal strain uses ΔT = 0."))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.solve_btn = buttons.addButton("Solve", QtWidgets.QDialogButtonBox.AcceptRole)
        self.solve_btn.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def apply(self) -> None:
        self.project.set_gravity(self.gravity.isChecked(), self.direction.currentData(), self.g.value())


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
        self.max_el.setValue(60_000 if project.model_dim == 3 else 40_000)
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
        cols = ["Iteration", "Elements", "Unknowns", "Max |u| (mm)", "Δ", "Strain energy (N·mm)", "Δ",
                "Max von Mises (MPa)", "Δ", "Est. error (%)", "Time (s)"]
        table = QtWidgets.QTableWidget(len(study.steps), len(cols))
        table.setHorizontalHeaderLabels(cols)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)

        def pct(x):
            return "" if x is None else f"{100 * x:.2f} %"
        for r, s in enumerate(study.steps):
            cells = [str(s.iteration), f"{s.n_elements:,}", f"{s.dofs:,}", f"{s.max_displacement:.6g}",
                     pct(s.change_displacement), f"{s.strain_energy:.6g}", pct(s.change_energy),
                     f"{s.max_von_mises:.5g}", pct(s.change_von_mises), f"{s.error_percent:.2f}", f"{s.seconds:.1f}"]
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
        panels = [("Max displacement (mm)", [s.max_displacement for s in study.steps]),
                  ("Strain energy (N·mm)", [s.strain_energy for s in study.steps]),
                  ("Max von Mises stress (MPa)", [s.max_von_mises for s in study.steps]),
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
