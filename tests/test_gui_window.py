"""Smoke tests of the Qt main window (rendered in a hidden window)."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")

from PySide6 import QtCore, QtWidgets  # noqa: E402

from fea.gui.main_window import MainWindow  # noqa: E402
from fea.gui.project import Fixture, Load, MeshSettings  # noqa: E402
from fea.materials import get_material  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app):
    w = MainWindow()
    w._ask_to_save = False                                 # no "save changes?" box in the hidden window
    w.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)   # render without popping up a window
    w.resize(1200, 800)
    w.show()
    app.processEvents()
    yield w
    w.close()
    app.processEvents()


def display_point(viewer, xyz):
    ren = viewer.plotter.renderer
    ren.SetWorldPoint(*xyz, 1.0)
    ren.WorldToDisplay()
    x, y, _ = ren.GetDisplayPoint()
    return int(round(x)), int(round(y))


def test_empty_window(window):
    assert not window.act_mesh.isEnabled()
    assert "No model" in window.checks.item(0).text()


def test_shape_pick_fixture_load_mesh(window, app):
    window.project.new_shape("rectangle", width=100, height=20)
    window._after_model_loaded()
    assert window.act_mesh.isEnabled()
    assert window.viewer.mode == 1                                # 2D -> edge selection

    # click-picking: left edge midpoint in edge mode, the plate centre in face mode
    left = [e.tag for e in window.project.entities(1) if abs(e.centroid[0]) < 1e-5][0]
    assert window.viewer.pick(*display_point(window.viewer, (0.0, 10.0, 0.0))) == left
    window.set_selection_mode(2)
    assert window.viewer.pick(*display_point(window.viewer, (50.0, 10.0, 0.0))) == 1
    window.set_selection_mode(1)

    received = []
    window.viewer.selectionChanged.connect(lambda d, t: received.append((d, t)))
    window.viewer.set_selection(1, [left], emit=True)
    assert received[-1] == (1, [left])

    # fixture dialog follows the view selection and submits a Fixture
    window.add_fixture()
    dlg = window._open_dialog
    assert dlg.picker.checked() == (1, [left])
    dlg._submit()
    app.processEvents()
    assert len(window.project.fixtures) == 1 and isinstance(window.project.fixtures[0], Fixture)

    # load dialog: force on the right edge
    right = [e.tag for e in window.project.entities(1) if abs(e.centroid[0] - 100) < 1e-5][0]
    window.add_load()
    dlg = window._open_dialog
    dlg.picker.set_checked(1, [right])
    dlg.magnitude.setValue(250)
    dlg.direction.setCurrentIndex(dlg.direction.findText("-Y"))
    dlg._submit()
    app.processEvents()
    load = window.project.loads[0]
    assert isinstance(load, Load) and load.direction == (0.0, -1.0, 0.0) and load.magnitude == 250

    window.project.set_material(get_material("A36"))
    window.project.generate_mesh(MeshSettings(size=5))
    window.refresh(redraw=True)
    assert window.viewer.data.is_mesh
    tree_text = "\n".join(window.tree.topLevelItem(i).child(j).text(0)
                          for i in range(window.tree.topLevelItemCount())
                          for j in range(window.tree.topLevelItem(i).childCount()))
    assert "Fixture-1" in tree_text and "Load-1" in tree_text and "A36" in tree_text and "nodes" in tree_text
    assert all("Mesh" not in window.checks.item(i).text() or "elements" in window.checks.item(i).text()
               for i in range(window.checks.count()))


def test_load_dialog_kinds(window):
    window.project.new_shape("box")
    window._after_model_loaded()
    window.add_load()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(1)                                   # pressure
    assert dlg.picker.dims == [2]
    assert not dlg.form.isRowVisible(dlg.direction)
    dlg.kind.setCurrentIndex(0)                                   # force
    assert dlg.picker.dims == [0, 2]
    dlg.direction.setCurrentIndex(dlg.direction.count() - 1)      # custom vector
    assert dlg.form.isRowVisible(dlg.custom_widget)
    dlg._submit()                                                 # nothing selected -> error text
    assert "select at least one point / face" in dlg.error.text()
    dlg.close()


def test_material_dialog_assigns(window, app):
    from fea.gui.dialogs import MaterialLibraryDialog

    window.project.new_shape("box")
    dlg = MaterialLibraryDialog(window.project, window)
    assert dlg.select("Aluminum 6061-T6")
    dlg._assign()
    assert window.project.material.name == "Aluminum 6061-T6"
    dlg.units.setCurrentText("GPa")
    assert dlg.table.item(0, 1).text() == "68.9"            # elastic modulus
    dlg.close()


def test_solve_and_results_view(window, app, monkeypatch):
    import fea.gui.main_window as mw

    monkeypatch.setattr(mw.SolveDialog, "exec", lambda self: True)       # accept the dialog
    p = window.project
    p.new_shape("rectangle", width=100, height=20)
    window._after_model_loaded()
    left = [e.tag for e in p.entities(1) if abs(e.centroid[0]) < 1e-5]
    right = [e.tag for e in p.entities(1) if abs(e.centroid[0] - 100) < 1e-5]
    p.add_fixture(1, left)
    p.add_load("force", 1, right, 100, (0, -1, 0))
    p.set_material(get_material("6061"))
    p.generate_mesh(MeshSettings(size=4, order=2))
    window.refresh(redraw=True)
    window.solve()
    app.processEvents()
    assert p.result_is_current and window.showing_results
    assert window.results_box.isVisibleTo(window)
    assert window.field_combo.currentText() == "von Mises stress"
    assert window.viewer.plotter.scalar_bars                              # coloured result with a scale bar
    for field in ("Displacement Y", "Factor of safety", "Max principal stress (σ1)"):
        window.field_combo.setCurrentText(field)
        app.processEvents()
    window.scale_spin.setValue(10.0)
    window.deformed.setChecked(False)
    tree = [window.tree.topLevelItem(i) for i in range(window.tree.topLevelItemCount())]
    results = next(it for it in tree if it.text(0) == "Results")
    assert "Max displacement" in results.child(0).text(0)
    # changing the model makes the result stale and returns to the model view
    p.add_load("force", 1, right, 50, (1, 0, 0))
    window.refresh()
    assert not window.showing_results and not window.results_box.isVisibleTo(window)


def test_solve_without_material_explains(window, monkeypatch):
    messages = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a: messages.append(a[2]))
    window.project.new_shape("box")
    window._after_model_loaded()
    window.solve()
    assert messages and "material" in messages[0] and "fixture" in messages[0]



def test_load_dialog_per_item(window, app):
    window.project.new_shape("box")
    window._after_model_loaded()
    faces = [e.tag for e in window.project.entities(2)][:2]
    window.add_load()
    dlg = window._open_dialog
    assert dlg.form.isRowVisible(dlg.distribution)
    dlg.picker.set_checked(2, faces)
    dlg.distribution.setCurrentIndex(1)
    dlg._submit()
    app.processEvents()
    assert window.project.loads[0].distribution == "per_item"
    window.add_load(window.project.loads[0])                  # editing keeps the choice
    assert window._open_dialog.distribution.currentData() == "per_item"
    window._open_dialog.kind.setCurrentIndex(1)               # pressure: no Total/Per item row
    assert not window._open_dialog.form.isRowVisible(window._open_dialog.distribution)
    window._open_dialog.close()


def test_solve_offers_quadratic_remesh(window, app, monkeypatch):
    import fea.gui.main_window as mw

    monkeypatch.setattr(mw.SolveDialog, "exec", lambda self: True)
    chosen = {}

    def fake_exec(box):
        chosen["text"] = box.text()
        box_buttons = {b.text(): b for b in box.buttons()}
        box.clickedButton = lambda: box_buttons["Re-mesh quadratic"]
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", fake_exec)
    p = window.project
    p.new_shape("box", length=100, width=10, height=10)
    window._after_model_loaded()
    p.add_fixture(2, [e.tag for e in p.entities(2) if abs(e.centroid[0]) < 1e-5])
    p.add_load("force", 2, [e.tag for e in p.entities(2) if abs(e.centroid[0] - 100) < 1e-5], 10, (0, 0, -1))
    p.set_material(get_material("A36"))
    p.generate_mesh(MeshSettings(size=5, order=1))
    window.solve()
    assert "linear elements" in chosen["text"]
    assert not p.has_linear_elements() and p.result_is_current


def test_convergence_button(window, app, monkeypatch):
    import fea.gui.main_window as mw

    shown = []
    monkeypatch.setattr(mw.ConvergenceDialog, "exec", lambda self: True)
    monkeypatch.setattr(mw.ConvergenceResultsDialog, "exec", lambda self: shown.append(self) or 0)
    p = window.project
    p.new_shape("rectangle", width=100, height=20)
    window._after_model_loaded()
    p.add_fixture(1, [e.tag for e in p.entities(1) if abs(e.centroid[0]) < 1e-5])
    p.add_load("force", 1, [e.tag for e in p.entities(1) if abs(e.centroid[0] - 100) < 1e-5], 100, (0, -1, 0))
    p.set_material(get_material("A36"))
    window.convergence()
    app.processEvents()
    assert shown and p.convergence is not None and window.showing_results
    tree = "\n".join(window.tree.topLevelItem(i).child(j).text(0)
                     for i in range(window.tree.topLevelItemCount())
                     for j in range(window.tree.topLevelItem(i).childCount()))
    assert "meshes" in tree and "refinement" in tree


def test_fixture_dialog_kinds(window, app):
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    left = [e.tag for e in p.entities(2) if abs(e.centroid[0]) < 1e-5]
    window.add_fixture()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(dlg.kind.findData("roller"))
    assert dlg.picker.dims == [2] and not dlg.axial.isVisibleTo(dlg)
    dlg.picker.set_checked(2, left)
    dlg._submit()
    app.processEvents()
    assert p.fixtures[-1].kind == "roller"
    window.add_fixture()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(dlg.kind.findData("hinge"))
    assert dlg.axial.isVisibleTo(dlg)
    dlg.picker.set_checked(2, left)                               # a flat face is not a hole
    dlg._submit()
    assert "round hole" in dlg.error.text()
    dlg.close()


def test_load_dialog_point_on_model(window, app):
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    window.add_load()
    dlg = window._open_dialog
    dlg.where.setCurrentIndex(dlg.where.findData("location"))
    assert dlg.form.isRowVisible(dlg.loc_widget) and not dlg.picker.isVisibleTo(dlg)
    dlg.pick_btn.setChecked(True)                                 # "Pick on model" -> view picks points
    assert window.viewer.location_mode
    window.viewer.locationPicked.emit(60.0, 20.0, 20.0)           # as a click on the part does
    assert [s.value() for s in dlg.loc] == [60.0, 20.0, 20.0]
    assert not dlg.pick_btn.isChecked() and not window.viewer.location_mode
    dlg.direction.setCurrentIndex(dlg.direction.findText("-Z"))
    dlg.magnitude.setValue(500)
    dlg._submit()
    app.processEvents()
    assert p.loads[-1].location == (60.0, 20.0, 20.0) and p.loads[-1].direction == (0.0, 0.0, -1.0)
    # a moment load defaults to faces
    window.add_load()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(dlg.kind.findData("moment"))
    assert dlg.picker.dim_combo.currentData() == 2
    dlg.close()
    app.processEvents()
    assert not window.viewer.location_mode


def test_result_colors_minmax_and_graph(window, app, monkeypatch):
    import fea.gui.main_window as mw
    from fea.gui.dialogs import GraphDialog
    from fea.gui.viewer import result_style

    monkeypatch.setattr(mw.SolveDialog, "exec", lambda self: True)
    p = window.project
    p.new_shape("rectangle", width=100, height=20)
    window._after_model_loaded()
    p.add_fixture(1, [e.tag for e in p.entities(1) if abs(e.centroid[0]) < 1e-5])
    p.add_load("force", 1, [e.tag for e in p.entities(1) if abs(e.centroid[0] - 100) < 1e-5], 100, (0, -1, 0))
    p.set_material(get_material("6061"))
    p.generate_mesh(MeshSettings(size=4, order=2))
    window.refresh(redraw=True)
    window.solve()
    app.processEvents()
    actors = window.viewer.plotter.actors
    assert window.colors_combo.currentData() == "solidworks"
    assert {"minmax-labels", "minmax-points", "minmax_text"} <= set(actors)
    window.minmax_box.setChecked(False)
    app.processEvents()
    assert not {"minmax-labels", "minmax-points", "minmax_text"} & set(window.viewer.plotter.actors)
    window.colors_combo.setCurrentIndex(window.colors_combo.findData("accessible"))
    app.processEvents()
    assert window.viewer.plotter.scalar_bars
    window.minmax_box.setChecked(True)
    app.processEvents()
    assert "minmax-labels" in window.viewer.plotter.actors
    window.view_btn.click()                                        # back to the model view
    app.processEvents()
    assert not window.showing_results
    assert not {"minmax-labels", "minmax-points", "minmax_text"} & set(window.viewer.plotter.actors)
    window.view_btn.click()

    vm = p.result.field("von Mises stress")
    cmap, (lo, hi) = result_style("von Mises stress", vm, "solidworks")
    assert (lo, hi) == (vm.min(), vm.max())
    low, high = cmap(0.0), cmap(1.0)
    assert low[2] > 0.9 > low[0] and high[0] > 0.9 > high[2]     # blue (low) to red (high)
    fos = p.result.field("Factor of safety")
    cmap, _ = result_style("Factor of safety", fos, "solidworks")
    assert cmap(0.0)[0] > 0.9 > cmap(0.0)[2]                      # low safety = red

    g = GraphDialog(p.result, window)                             # cantilever deflection curve
    assert g.quantity.currentText() == "Displacement Y" and g.axis.currentText() == "along X"
    pos, val = g.curve()
    assert np.all(np.diff(pos) > 0) and np.all(np.diff(val) <= 1e-12)
    assert val[-1] == pytest.approx(p.result.displacement[:, 1].min(), rel=1e-9)
    g.stat.setCurrentIndex(g.stat.findData("mean"))
    assert g.curve()[1].size == pos.size
    g.close()


def test_split_line_dialog_and_sidebar(window, app, monkeypatch):
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    top = [e.tag for e in p.entities(2) if abs(e.centroid[2] - 20) < 1e-6]
    window.viewer.set_selection(2, top, emit=True)
    window.add_split_line()
    dlg = window._open_dialog
    assert dlg.picker.checked() == (2, top)
    assert dlg.form.isRowVisible(dlg.normal) and not dlg.form.isRowVisible(dlg.radius)
    dlg.pick_btn.setChecked(True)
    assert window.viewer.location_mode
    window.viewer.locationPicked.emit(40.0, 20.0, 20.0)
    assert [s.value() for s in dlg.point] == [40.0, 20.0, 20.0] and not window.viewer.location_mode
    dlg._submit()
    app.processEvents()
    assert [s.describe() for s in p.split_lines] == ["Plane X = 40 mm on 1 face"]
    assert len(p.entities(2)) == 7
    tree = [window.tree.topLevelItem(i).text(0) for i in range(window.tree.topLevelItemCount())]
    assert "Split lines (1)" in tree
    # a circle that misses the face: a warning, nothing changes
    errors = []
    monkeypatch.setattr(type(window), "_error", lambda self, title, exc: errors.append(str(exc)))
    right = [e.tag for e in p.entities(2) if abs(e.centroid[2] - 20) < 1e-6 and e.centroid[0] > 40]
    window.viewer.set_selection(2, right, emit=True)
    window.add_split_line()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(dlg.kind.findData("circle"))
    assert dlg.form.isRowVisible(dlg.radius) and not dlg.form.isRowVisible(dlg.normal)
    for s, v in zip(dlg.point, (500.0, 20.0, 20.0)):
        s.setValue(v)
    dlg._submit()
    app.processEvents()
    assert errors and "does not cross" in errors[0] and len(p.split_lines) == 1
    # delete from the sidebar
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    window.remove_item(p.split_lines[0])
    app.processEvents()
    assert not p.split_lines and len(p.entities(2)) == 6


def test_split_line_unavailable_for_mesh_files(window, monkeypatch, tmp_path):
    import gmsh

    window.project.new_shape("box")
    window.project.generate_mesh(MeshSettings(size=5, order=1))
    msh = tmp_path / "part.msh"
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    gmsh.write(str(msh))
    gmsh.option.setNumber("Mesh.SaveAll", 0)
    window.project.open(msh)
    window._after_model_loaded()
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **k: shown.append(a[2]))
    window.add_split_line()
    assert shown and ".msh" in shown[0] and window._open_dialog is None


def _mouse_click(window, app, xyz, ctrl=False):
    """A real Qt press + release on the 3D view at world point ``xyz`` (goes through VTK's events)."""
    from PySide6.QtTest import QTest

    v = window.viewer
    ren = v.plotter.renderer
    ren.SetWorldPoint(*xyz, 1.0)
    ren.WorldToDisplay()
    xd, yd, _ = ren.GetDisplayPoint()
    dpr = v.plotter.devicePixelRatioF()
    pos = QtCore.QPoint(int(round(xd / dpr)), int(round((v.plotter.ren_win.GetSize()[1] - yd) / dpr)))
    mods = QtCore.Qt.ControlModifier if ctrl else QtCore.Qt.NoModifier
    QTest.mousePress(v.plotter, QtCore.Qt.LeftButton, mods, pos)
    QTest.mouseRelease(v.plotter, QtCore.Qt.LeftButton, mods, pos)
    app.processEvents()


def test_mouse_clicks_select_faces_for_a_fixture(window, app):
    """Regression: clicks never selected anything (pyvista's style swallowed the release event),
    and the fixture / load dialogs switched the view to points when nothing was selected."""
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    assert window.viewer.plotter.iren is not None
    faces = {e.tag: e.centroid for e in p.entities(2)}
    top = next(t for t, c in faces.items() if abs(c[2] - 20) < 1e-6)
    side = next(t for t, c in faces.items() if abs(c[1] - 40) < 1e-6)        # visible in the iso view
    window.add_fixture()
    dlg = window._open_dialog
    assert dlg.picker.dim_combo.currentData() == 2 and window.viewer.mode == 2
    _mouse_click(window, app, faces[top])
    assert window.viewer.selection == (2, [top]) and dlg.picker.checked() == (2, [top])
    _mouse_click(window, app, faces[side], ctrl=True)
    assert dlg.picker.checked() == (2, sorted([top, side]))
    dlg._submit()
    app.processEvents()
    assert p.fixtures[-1].tags == tuple(sorted([top, side]))
    # the load dialog also opens on faces, and "Pick on model" gets the clicked point
    window.add_load()
    dlg = window._open_dialog
    assert dlg.picker.dim_combo.currentData() == 2
    dlg.where.setCurrentIndex(dlg.where.findData("location"))
    dlg.pick_btn.setChecked(True)
    _mouse_click(window, app, faces[top])
    assert np.allclose([s.value() for s in dlg.loc], faces[top], atol=0.5)       # within a pixel
    dlg.close()


def test_view_follows_dialog_entity_kind(window, app):
    p = window.project
    p.new_shape("box")
    window._after_model_loaded()
    window.set_selection_mode(0)
    window.add_fixture()
    dlg = window._open_dialog
    assert dlg.picker.dim_combo.currentData() == 0                 # opens on what the view picks
    dlg.kind.setCurrentIndex(dlg.kind.findData("roller"))         # rollers go on faces only
    app.processEvents()
    assert dlg.picker.dim_combo.currentData() == 2 and window.viewer.mode == 2
    dlg.close()


def _solved_box(window, size=8.0):
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    faces = {e.tag: e.centroid for e in p.entities(2)}
    p.add_fixture(2, [t for t, c in faces.items() if abs(c[0]) < 1e-6])
    p.add_load("force", 2, [t for t, c in faces.items() if abs(c[0] - 100) < 1e-6], 1000, (0, 0, -1))
    p.set_material(get_material("A36"))
    p.generate_mesh(MeshSettings(size=size))
    window._scale = None
    p.solve()
    window.field_combo.blockSignals(True)
    window.field_combo.clear()
    window.field_combo.addItems(p.result.available_fields())
    window.field_combo.setCurrentText("von Mises stress")
    window.field_combo.blockSignals(False)
    window.showing_results = True
    window.refresh()
    return p


def test_probe_click_reads_results(window, app):
    p = _solved_box(window)
    window.deformed.setChecked(False)
    window.viewer.reset_view()
    app.processEvents()
    window.probe_btn.setChecked(True)
    assert window.viewer.probe_mode
    _mouse_click(window, app, (50.0, 20.0, 20.0))             # middle of the top face
    assert len(window.viewer.probes) == 1
    node = window.viewer.probes[0]
    assert np.linalg.norm(p.result.mesh.nodes[node] - (50, 20, 20)) < 8.0
    text = window.probe_list.item(0).text()
    vm = p.result.von_mises[node]
    assert text.startswith("P1 (") and f"von Mises stress {vm:.4g} MPa" in text and "FoS" in text
    assert window.viewer.plotter.actors.get("probes-labels") is not None
    window.field_combo.setCurrentText("Displacement magnitude")      # probes stay, show the new field
    assert window.probe_list.item(0).text().count("Displacement magnitude") == 1
    _mouse_click(window, app, (0.0, 0.0, 0.0))                       # empty space: nothing added
    window._clear_probes()
    assert not window.viewer.probes and not window.probe_list.isVisible()
    window.show_model_view()
    assert not window.probe_btn.isChecked() and not window.viewer.probe_mode


def test_section_view_cuts_the_part(window, app):
    p = _solved_box(window)
    assert window.section_box.isEnabled() and not window.section_slider.isEnabled()
    window.section_box.setChecked(True)
    window.section_axis.setCurrentIndex(0)
    window.section_slider.setValue(50)                               # x = 25
    window._section_timer.stop()
    window._show_results()
    assert window.section() == (0, pytest.approx(25.0), False)
    bounds = window.viewer.plotter.actors["result"].GetBounds()
    assert bounds[1] < 25.0 + 1.0 and bounds[0] < 1.0                # only x <= 25 is left
    assert "X = 25" in window.section_label.text()
    window.section_flip.setChecked(True)
    window._section_timer.stop()
    window._show_results()
    bounds = window.viewer.plotter.actors["result"].GetBounds()
    assert bounds[0] > 25.0 - 1.0 and bounds[1] > 99.0
    # the interior values are the solution's: the cut face carries stress
    assert np.nanmax(window.viewer._result_values) == pytest.approx(p.result.von_mises.max())
    window.section_box.setChecked(False)


def test_save_picture_and_report(window, app, monkeypatch, tmp_path):
    _solved_box(window)
    picture = tmp_path / "view.png"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(picture), ""))
    window.save_picture()
    assert picture.stat().st_size > 1000
    html = window.save_report(str(tmp_path / "report.html"))
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert html and "data:image/png;base64," in page and "Max von Mises stress" in page
    pdf = window.save_report(str(tmp_path / "report.pdf"))
    data = (tmp_path / "report.pdf").read_bytes()
    assert pdf and data.startswith(b"%PDF") and len(data) > 20_000      # with the picture


def test_us_units_switch(window, app):
    from fea.gui import units

    p = _solved_box(window)
    try:
        window.set_units("US")
        assert window.unit_actions["US"].isChecked()
        texts = []
        it = QtWidgets.QTreeWidgetItemIterator(window.tree)
        while it.value():
            texts.append(it.value().text(0))
            it += 1
        assert any("lbf" in t for t in texts) and any("psi" in t for t in texts) and any(" in" in t for t in texts)
        bar = list(window.viewer.plotter.scalar_bars.keys())[0]
        assert "psi" in bar
        vm = p.result.von_mises.max() * 145.0377
        assert np.nanmax(window.viewer._result_values) == pytest.approx(vm, rel=1e-5)
        window.add_load()                                             # dialogs type US units
        dlg = window._open_dialog
        assert dlg.magnitude.suffix() == " lbf" and dlg.magnitude.value() == pytest.approx(1000.0)
        assert dlg.magnitude.model_value() == pytest.approx(4448.2216, rel=1e-6)
        dlg.close()
    finally:
        window.set_units("SI")
    assert units.system() == "SI"


def test_undo_redo_actions(window, app):
    p = window.project
    p.new_shape("box")
    window._after_model_loaded()
    assert not window.act_undo.isEnabled()
    p.add_fixture(2, [p.entities(2)[0].tag])
    window.refresh()
    assert window.act_undo.isEnabled() and window.act_undo.text() == "Undo add Fixture-1"
    window.act_undo.trigger()
    assert not p.fixtures and window.act_redo.text() == "Redo add Fixture-1"
    window.act_redo.trigger()
    assert len(p.fixtures) == 1 and window.windowTitle().endswith(" *")


def test_mesh_control_dialog_and_sidebar(window, app):
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    end = [e.tag for e in p.entities(2) if abs(e.centroid[0]) < 1e-6]
    window.viewer.set_selection(2, end, emit=True)
    window.add_mesh_control()
    dlg = window._open_dialog
    assert dlg.picker.checked() == (2, end)
    dlg.size.setValue(2.5)
    dlg._submit()
    app.processEvents()
    assert p.mesh_controls[0].size == 2.5 and p.mesh_controls[0].tags == tuple(end)
    items = window.tree.findItems("Mesh control-1", QtCore.Qt.MatchStartsWith | QtCore.Qt.MatchRecursive)
    assert items and items[0].data(0, QtCore.Qt.UserRole + 1)[0] == "control"


def test_save_and_open_project_in_window(window, app, monkeypatch, tmp_path):
    p = _solved_box(window)
    path = tmp_path / "beam.feaproj"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    assert window.save_project()
    assert path.is_file() and window.windowTitle() == "MEGN453 FEA - beam.feaproj"
    p.new_shape("box")
    window._after_model_loaded()
    window.open_file(str(path))
    assert window.project.project_path == path and len(window.project.loads) == 1
    assert not window.showing_results and "beam.feaproj" in window.windowTitle()


def test_stl_unit_question(window, app, monkeypatch, tmp_path):
    import gmsh

    p = window.project
    p.new_shape("box", length=50, width=20, height=10)
    p.display_data()
    gmsh.write(str(tmp_path / "box.stl"))
    asked = []

    def get_item(parent, title, label, items, current, editable):
        asked.append((label, items, current))
        return next(i for i in items if i.startswith("inches")), True
    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", get_item)
    window._ask_stl_unit = True
    window.setAttribute(QtCore.Qt.WA_DontShowOnScreen, False)
    try:
        window.open_file(str(tmp_path / "box.stl"))
    finally:
        window.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)
    assert len(asked) == 1 and "50 × 20 × 10" in asked[0][0]
    assert any("1270 × 508 × 254 mm" in i for i in asked[0][1])
    assert p.stl_unit == "in" and np.allclose(p.bounding_box()[1], [1270, 508, 254])
    # hidden windows do not ask: SI takes mm
    window._ask_stl_unit = False
    window.open_file(str(tmp_path / "box.stl"))
    assert p.stl_unit == "mm" and np.allclose(p.bounding_box()[1], [50, 20, 10])


def test_recent_files_menu(window, app, monkeypatch, tmp_path):
    from fea.gui import app_settings

    app_settings.clear_recent_files()
    p = _solved_box(window)
    path = tmp_path / "recent.feaproj"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    assert window.save_project()
    assert app_settings.recent_files() == [str(path.resolve())]
    window._fill_recent_menu()
    entries = [a for a in window.recent_menu.actions() if a.text().startswith("&1")]
    assert len(entries) == 1 and "recent.feaproj" in entries[0].text()
    p.new_shape("box")
    window._after_model_loaded()
    entries[0].trigger()                                  # re-opens the project
    assert window.project.project_path == path.resolve() and len(window.project.loads) == 1
    window._clear_recent()
    assert app_settings.recent_files() == []
    path.unlink()                                          # missing files drop out of the list
    app_settings.add_recent_file(tmp_path)                 # (a folder is not a file either)
    assert app_settings.recent_files() == []


def test_units_choice_is_remembered(window):
    from fea.gui import app_settings, units

    window.set_units("US")
    try:
        assert app_settings.value("units") == "US"
    finally:
        window.set_units("SI")
    assert app_settings.value("units") == "SI" and units.system() == "SI"


def test_enforced_displacement_and_temperature_dialogs(window, app, monkeypatch):
    import fea.gui.main_window as mw
    from fea.gui.dialogs import SolveDialog

    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    faces = {e.tag: e.centroid for e in p.entities(2)}
    for axis in range(3):
        p.add_fixture(2, [t for t, c in faces.items() if abs(c[axis]) < 1e-6], kind="roller")
    right = [t for t, c in faces.items() if abs(c[0] - 100) < 1e-6]
    window.add_fixture()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(dlg.kind.findData("displacement"))
    assert dlg.form.isRowVisible(dlg.move_widget) and not dlg.form.isRowVisible(dlg.dirs_widget)
    dlg.move_boxes["y"].setChecked(False)
    dlg.move_boxes["z"].setChecked(False)
    assert not dlg.move_values["y"].isEnabled()
    dlg.move_values["x"].setValue(0.2)
    dlg.picker.set_checked(2, right)
    dlg._submit()
    app.processEvents()
    f = p.fixtures[-1]
    assert f.kind == "displacement" and f.components == "x" and f.values == (0.2,)
    window.refresh(redraw=True)                                   # draws the motion arrows
    window.add_fixture(f)                                         # edit: the dialog shows the values
    dlg = window._open_dialog
    assert dlg.kind.currentData() == "displacement" and dlg.move_values["x"].model_value() == 0.2
    assert not dlg.move_boxes["y"].isChecked()
    dlg.close()

    p.set_material(get_material("A36"))
    sd = SolveDialog(p, window)
    assert sd.thermal.isEnabled() and "α = 1.17e-05" in sd.alpha_label.text()
    sd.thermal.setChecked(True)
    sd.delta_T.setValue(30)
    sd.apply()
    assert p.delta_T == 30.0
    window.refresh()
    assert any("Temperature change" in window.tree.topLevelItem(i).child(j).text(0)
               for i in range(window.tree.topLevelItemCount())
               for j in range(window.tree.topLevelItem(i).childCount()))
    monkeypatch.setattr(mw.SolveDialog, "exec", lambda self: True)
    p.generate_mesh(MeshSettings(size=15, order=2))           # (linear elements would ask first)
    window.solve()
    m = p.material
    assert p.result is not None
    sx = p.result.field("Stress XX")
    np.testing.assert_allclose(sx, m.E * (0.2 / 100 - m.alpha * 30.0), rtol=1e-7)


def test_bearing_load_dialog(window, app):
    p = window.project
    p.new_shape("plate_with_hole")
    window._after_model_loaded()
    hole = [e.tag for e in p.entities(1) if np.allclose(e.centroid[:2], (50, 25))]
    window.add_load()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(dlg.kind.findData("bearing"))
    assert dlg.picker.dims == [1] and dlg.magnitude.quantity == "force"
    assert not dlg.form.isRowVisible(dlg.where) and "cosine" in dlg.info.text()
    dlg.picker.set_checked(1, hole)
    dlg.direction.setCurrentIndex(dlg.direction.findText("+X"))
    dlg.magnitude.setValue(1500)
    dlg._submit()
    app.processEvents()
    ld = p.loads[-1]
    assert ld.kind == "bearing" and ld.magnitude == 1500 and ld.direction == (1.0, 0.0, 0.0)
    window.refresh(redraw=True)                     # draws arrows on the loaded half of the hole
    app.processEvents()


def test_animate_deformation(window, app):
    _solved_box(window)
    window._show_results()
    v = window.viewer
    assert window.anim_btn.isEnabled() and v.can_animate
    ds = v.plotter.actors["result"].mapper.dataset
    full = np.array(ds.points)
    window.anim_btn.setChecked(True)
    assert v.animating and window.anim_btn.text() == "Stop"
    assert not v.plotter.actors["minmax-labels"].GetVisibility()
    v.set_deformation_fraction(0.0)
    _, base, shift = v._anim
    np.testing.assert_allclose(np.array(ds.points), base)
    v.set_deformation_fraction(0.5)
    np.testing.assert_allclose(np.array(ds.points), base + 0.5 * shift)
    window.field_combo.setCurrentText("Displacement magnitude")   # redraw keeps animating
    assert v.animating and v.plotter.actors["result"].mapper.dataset is v._anim[0]
    window.anim_btn.setChecked(False)
    assert not v.animating and v.plotter.actors["minmax-labels"].GetVisibility()
    np.testing.assert_allclose(np.array(v._anim[0].points), full, atol=1e-9)
    window.section_box.setChecked(True)                             # a section view animates too
    window._show_results()
    assert v.can_animate and v._anim[0].n_points < len(full)
    v.set_deformation_fraction(0.0)
    window.section_box.setChecked(False)
    window._show_results()
    window.deformed.setChecked(False)                               # nothing to animate
    assert not window.anim_btn.isEnabled()
    window.deformed.setChecked(True)
    window.anim_btn.setChecked(True)
    window.show_model_view()
    assert not window.anim_btn.isChecked() and not v.animating


def test_save_and_open_project_with_results(window, app, monkeypatch, tmp_path):
    from fea.gui import app_settings

    p = _solved_box(window)
    u = p.result.displacement.copy()
    path = tmp_path / "solved.feaproj"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    window.act_save_results.setChecked(True)
    try:
        assert app_settings.value("save_results", False, bool)
        assert window.save_project()
    finally:
        window.act_save_results.setChecked(False)
    assert not app_settings.value("save_results", False, bool)
    p.new_shape("box")
    window._after_model_loaded()
    window.open_file(str(path))
    assert window.project.result_is_current and window.showing_results
    assert window.field_combo.currentText() == "von Mises stress"
    np.testing.assert_allclose(window.project.result.displacement, u, atol=1e-13)
    assert "with its mesh and results" in window.statusBar().currentMessage()


def test_background_jobs(window, app):
    import threading

    from fea.gui.main_window import JobCancelled

    assert window._run_job("quick", lambda st: 42, title="Job") == 42          # no dialog at all
    with pytest.raises(ZeroDivisionError):
        window._run_job("fails", lambda st: 1 / 0, title="Job")

    release = threading.Event()

    def slow(state):
        state.message = "working"
        release.wait(10)
        return "late"

    seen = {}

    def press_cancel():
        dlg = window._job_dialog
        seen["shown"] = dlg is not None and "working" in dlg.labelText()
        dlg.canceled.emit()                  # (what the Cancel button sends)
    QtCore.QTimer.singleShot(400, press_cancel)
    with pytest.raises(JobCancelled):
        window._run_job("slow", slow, title="Job", cancel="abandon")
    release.set()
    assert seen["shown"] and window._job_dialog is None

    def steps(state):                       # stops by itself once cancelled
        n = 0
        while not state.cancelled and n < 200:
            state.value = min(n, 5)
            n += 1
            threading.Event().wait(0.02)
        return n
    QtCore.QTimer.singleShot(400, lambda: window._job_dialog.canceled.emit())
    n = window._run_job("steps", steps, title="Job", cancel="stop", maximum=5)
    assert 0 < n < 200


def test_solve_runs_in_the_background(window, app, monkeypatch):
    import fea.gui.main_window as mw

    monkeypatch.setattr(mw.SolveDialog, "exec", lambda self: True)
    threads = []
    real = window.project.prepare_solve

    def prepare():
        run = real()

        def wrapped():
            import threading
            threads.append(threading.current_thread().name)
            return run()
        return wrapped
    monkeypatch.setattr(window.project, "prepare_solve", prepare)
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    faces = {e.tag: e.centroid for e in p.entities(2)}
    p.add_fixture(2, [t for t, c in faces.items() if abs(c[0]) < 1e-6])
    p.add_load("force", 2, [t for t, c in faces.items() if abs(c[0] - 100) < 1e-6], 1000, (0, 0, -1))
    p.set_material(get_material("A36"))
    p.generate_mesh(MeshSettings(size=8))
    window.solve()
    assert threads == ["fea-job"] and p.result_is_current and window.showing_results


def test_verification_menu(window, app):
    window.project.new_shape("box")
    window._after_model_loaded()
    window.verification()                         # runs in a separate process: the model stays
    dlg = window._verification_dialog
    assert dlg.table.rowCount() == len(window._last_verification) >= 10
    assert all(c["passed"] for c in window._last_verification)
    assert "checks passed" in dlg.summary.text()
    assert window.project.name.startswith("Box") or window.project.model_dim == 3
    dlg.close()


def test_dialogs_fit_their_content(window, app):
    """Extra rows make an item dialog taller, and table columns show their whole text."""
    from fea.gui.dialogs import MaterialLibraryDialog, VerificationDialog

    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    window.add_fixture()
    dlg = window._open_dialog
    dlg.kind.setCurrentIndex(dlg.kind.findData("displacement"))   # three more rows
    for _ in range(5):
        app.processEvents()
    lay = dlg.layout()
    assert dlg.height() >= min(lay.totalHeightForWidth(dlg.width()),
                               dlg.screen().availableGeometry().height() - 60)
    picker = dlg.picker
    assert picker.sync.geometry().top() >= picker.list.geometry().bottom()   # no overlap
    dlg.reject()

    checks = [{"case": "Thick cylinder, inside pressure (2D)", "quantity": "radial displacement at the bore",
               "expected": 0.0009408, "computed": 0.000940748, "unit": "mm", "error_percent": 0.00552,
               "tolerance": 1.0, "passed": True, "reference": "Lamé, plane strain"}]
    for d in (MaterialLibraryDialog(p, window), VerificationDialog(checks, window)):
        d.setAttribute(QtCore.Qt.WA_DontShowOnScreen, True)
        d.show()
        app.processEvents()
        t = d.table
        # the Windows 11 style draws cells with more padding than its size hint allows for, so
        # a column only as wide as the hint cuts its text off ("200,...")
        for c in range(t.columnCount() - 1):                  # the last column stretches
            assert t.columnWidth(c) >= t.sizeHintForColumn(c) + 12, (type(d).__name__, c)
        d.close()


def test_load_dialog_units(window, app):
    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    end = [e.tag for e in p.entities(2) if abs(e.centroid[0] - 100) < 1e-6]
    window.add_load()
    dlg = window._open_dialog
    assert dlg.magnitude_unit.currentText() == "N" and dlg.magnitude_unit.findText("kN") >= 0
    dlg.magnitude.setValue(2500)
    dlg.magnitude_unit.setCurrentText("kN")                  # converts: the load stays 2500 N
    assert dlg.magnitude.value() == pytest.approx(2.5) and dlg.magnitude.suffix() == " kN"
    dlg.magnitude.setValue(4)                                # 4 kN
    dlg.picker.set_checked(2, end)
    dlg._submit()
    app.processEvents()
    ld = p.loads[-1]
    assert ld.magnitude == pytest.approx(4000) and ld.display_unit == "kN"
    assert "4 kN" in ld.describe()

    window.add_load(ld)                                      # editing shows it in kN again
    dlg = window._open_dialog
    assert dlg.magnitude_unit.currentText() == "kN" and dlg.magnitude.value() == pytest.approx(4)
    dlg.kind.setCurrentIndex(dlg.kind.findData("pressure"))  # another quantity: its own units
    assert dlg.magnitude_unit.currentText() == "MPa" and dlg.magnitude_unit.findText("psi") >= 0
    dlg.magnitude_unit.setCurrentText("kPa")
    dlg.magnitude.setValue(250)
    dlg._submit()
    app.processEvents()
    ld = p.loads[-1]
    assert ld.kind == "pressure" and ld.magnitude == pytest.approx(0.25) and ld.display_unit == "kPa"


def test_yield_strength_on_the_legend(window, app):
    from fea.gui.dialogs import GraphDialog

    p = window.project
    p.new_shape("box", length=100, width=40, height=20)
    window._after_model_loaded()
    faces = {e.tag: e.centroid for e in p.entities(2)}
    p.add_fixture(2, [t for t, c in faces.items() if abs(c[0]) < 1e-6])
    p.add_load("force", 2, [t for t, c in faces.items() if abs(c[0] - 100) < 1e-6], 8000, (0, 0, -1))
    p.set_material(get_material("A36"))                     # yield strength 250 MPa
    p.generate_mesh(MeshSettings(size=8.0))
    p.solve()
    window._show_new_result(p.result)
    window.field_combo.setCurrentText("von Mises stress")
    for _ in range(5):
        app.processEvents()
    v = window.viewer
    marker = v.yield_marker
    assert marker["value"] == 250 and marker["exceeded"] and marker["on_bar"]
    assert marker["max"] > 250 and "exceeds the yield strength" in marker["text"]
    x0, y, x1 = v.yield_line_points()                       # across the colour bar, at 250 MPa
    bar = v.plotter.scalar_bars["von Mises stress (MPa)"]
    rect = [0, 0, 0, 0]
    bar.GetScalarBarRect(rect, v.plotter.renderer)
    lo, hi = float(p.result.von_mises.min()), float(p.result.von_mises.max())
    assert x0 < rect[0] and x1 > rect[0] + rect[2]
    assert y == pytest.approx(rect[1] + (250 - lo) / (hi - lo) * rect[3], abs=1.0)

    graph = GraphDialog(p.result, window)
    graph.quantity.setCurrentText("von Mises stress")
    assert graph.yield_state["exceeded"] and graph.yield_state["drawn"]
    labels = [t.get_text() for t in graph.figure.axes[0].get_legend().get_texts()]
    assert any(t.startswith("Yield strength 250 MPa: exceeded") for t in labels)
    graph.quantity.setCurrentText("Displacement Z")          # not a stress: no yield line
    assert graph.yield_state is None
    graph.close()

    window.field_combo.setCurrentText("Stress XX")           # components are not compared with yield
    app.processEvents()
    assert v.yield_marker is None and v.yield_line_points() is None

    p.loads[0] = p.make_load("force", 2, p.loads[0].tags, 1000, (0, 0, -1))
    p._changed()
    p.solve()
    window._show_new_result(p.result)
    window.field_combo.setCurrentText("von Mises stress")
    app.processEvents()
    marker = v.yield_marker
    assert not marker["exceeded"] and not marker["on_bar"] and v.yield_line_points() is None
    assert "factor of safety" in marker["text"]


# ---------------------------------------------------------------------------- several materials
def _two_materials(window, force=100e3, bend=False):
    """Bonded blocks: soft (yield 100) then stiff (yield 250), pulled with 125 MPa, or (bend)
    a cantilever fixed at x = 0 with a downward end load."""
    from fea.materials import Material

    p = window.project
    p.new_shape("bonded_blocks", length1=50, length2=50, width=40, height=20)
    window._after_model_loaded()
    if bend:
        p.add_fixture(2, [e.tag for e in p.entities(2) if abs(e.centroid[0]) < 1e-6])
    else:
        for axis in range(3):
            p.add_fixture(2, [e.tag for e in p.entities(2) if abs(e.centroid[axis]) < 1e-6], kind="roller")
    p.add_load("force", 2, [e.tag for e in p.entities(2) if abs(e.centroid[0] - 100) < 1e-6], force,
               (0, 0, -1) if bend else (1, 0, 0))
    soft = Material("Soft alloy", E=70e3, nu=0.0, yield_strength=100)
    stiff = Material("Stiff alloy", E=210e3, nu=0.0, yield_strength=250)
    p.set_material(soft)
    p.custom_materials.append(stiff)
    return p, soft, stiff


def test_material_of_bodies_dialog_and_sidebar(window, app, monkeypatch):
    import fea.gui.main_window as mw

    p, soft, stiff = _two_materials(window)
    right = max(p.bodies(), key=lambda b: b.centroid[0]).tag
    window.add_body_material(material=stiff)
    dlg = window._open_dialog
    assert isinstance(dlg, mw.MaterialAssignmentDialog) and dlg.material.currentData() is stiff
    end = [e.tag for e in p.entities(2) if abs(e.centroid[0] - 100) < 1e-6]
    window.viewer.set_selection(2, end, emit=True)         # a click on the end face picks its block
    app.processEvents()
    assert dlg.picker.checked() == (3, [right])
    assert window.viewer.mode == 2                          # the view still picks faces
    dlg._submit()
    app.processEvents()
    (ma,) = p.material_assignments
    assert ma.material is stiff and ma.tags == (right,)
    items = [window.tree.topLevelItem(i) for i in range(window.tree.topLevelItemCount())]
    mat = next(it for it in items if it.text(0) == "Material")
    kids = [mat.child(i) for i in range(mat.childCount())]
    body_item = next(k for k in kids if k.data(0, mw.ROLE_ITEM)[0] == "bodymat")
    assert "Stiff alloy" in body_item.text(0)
    window.tree.setCurrentItem(body_item)                   # highlights the block's faces
    window._tree_double_click(body_item, 0)                 # edit
    assert isinstance(window._open_dialog, mw.MaterialAssignmentDialog) and window._open_dialog.old is ma
    window._close_item_dialog()
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *a, **k: QtWidgets.QMessageBox.Yes)
    window.remove_item(ma)
    assert p.material_assignments == []
    window.undo()
    assert [m.material for m in p.material_assignments] == [stiff]


def test_two_yield_lines_and_factor_of_safety_line(window, app):
    # bending: about 116 MPa at the root of the soft block, 56 MPa in the stiff one
    p, soft, stiff = _two_materials(window, force=3000, bend=True)
    p.assign_material([max(p.bodies(), key=lambda b: b.centroid[0]).tag], stiff)
    p.generate_mesh(MeshSettings(size=10.0, order=2))
    p.solve()
    window._show_new_result(p.result)
    window.field_combo.setCurrentText("von Mises stress")
    for _ in range(5):
        app.processEvents()
    v = window.viewer
    marker = v.yield_marker
    assert [value for value, _ in marker["lines"]] == [100, 250]
    assert marker["exceeded"] and "Soft alloy" in marker["text"]
    assert marker["shown"] == [100]                         # 250 is above the stress range
    vm_max = float(p.result.von_mises.max())
    assert 100 < vm_max < 250
    assert [round(x[0]) for x in v.limit_line_points()] == [100]

    window.field_combo.setCurrentText("Factor of safety")
    for _ in range(5):
        app.processEvents()
    marker = v.yield_marker
    assert marker["lines"] == [(1.0, "FoS 1 (yield)")] and marker["exceeded"]
    assert marker["min"] == pytest.approx(100 / vm_max, rel=1e-6) and "< 1" in marker["text"]
    assert [x[0] for x in v.limit_line_points()] == [1.0]


def test_export_results_and_show_the_math(window, app, monkeypatch, tmp_path):
    import fea.gui.main_window as mw

    p = _solved_box(window, size=20.0)
    csv = window.export_results(str(tmp_path / "r.csv"))
    assert csv and (tmp_path / "r.csv").read_text(encoding="utf-8-sig").startswith("node,x (mm)")
    from fea.gui import units

    units.set_system("US")
    try:
        assert window.export_results(str(tmp_path / "r.vtu"))
        text = (tmp_path / "r.vtu").read_text(encoding="utf-8")
        assert 'Name="Displacement (in)"' in text and "von Mises stress (psi)" in text
    finally:
        units.set_system("SI")
    shown = []
    monkeypatch.setattr(mw.MathDialog, "exec", lambda self: shown.append(self.view.toPlainText()) or 0)
    window.show_math()
    assert shown and "k" in shown[0] and p.result.material.name in shown[0]
    assert window.act_math.isEnabled() and window.act_export.isEnabled()


def _beam_items(window):
    tree = [window.tree.topLevelItem(i) for i in range(window.tree.topLevelItemCount())]
    results = next(it for it in tree if it.text(0) == "Results")
    kids = [results.child(i) for i in range(results.childCount())]
    return {" ".join(c.text(0).split()[1:3]): c for c in kids if c.text(0).startswith("Max ")}


def test_beam_results_in_the_tree(window, app):
    _solved_box(window)                        # cantilever 100 mm along X, 1000 N at the free end
    items = _beam_items(window)
    for name in ("bending moment", "shear force", "bending stress", "transverse shear", "axial strain",
                 "shear strain"):
        assert name in items, name
    moment = items["bending moment"].text(0)
    assert "N·mm" in moment and float(moment.split()[3]) == pytest.approx(1000 * 100, rel=0.02)
    assert float(items["shear force"].text(0).split()[3]) == pytest.approx(1000, rel=1e-6)
    assert "X = " in items["bending moment"].toolTip(0)
    for name, shown in (("bending stress", ("Stress XX",)), ("transverse shear", ("Stress XY", "Stress XZ")),
                        ("axial strain", ("Strain XX",))):
        window._tree_double_click(_beam_items(window)[name], 0)          # the tree is rebuilt each time
        app.processEvents()
        assert window.field_combo.currentText() in shown
