"""Several materials in one model, result export (CSV / ParaView) and "show the math"."""

import codecs
import importlib
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from fea.gui.project import MeshSettings, Project
from fea.materials import Material

# nu = 0: the two pieces do not contract sideways, so the bar is exactly uniaxial and the
# 1D series formula u = F L1 / (E1 A) + F L2 / (E2 A) holds to round-off
SOFT = Material("soft", E=70e3, nu=0.0, yield_strength=100, density=2700, alpha=23e-6)
STIFF = Material("stiff", E=210e3, nu=0.0, yield_strength=250, density=7850, alpha=12e-6)
F = 8000.0                      # N
A = 40.0 * 20.0                 # mm^2


@pytest.fixture
def project():
    p = Project()
    yield p
    p.close()


def faces_at(project, axis, value):
    return [e.tag for e in project.entities(2) if abs(e.centroid[axis] - value) < 1e-5]


def right_body(project):
    return max(project.bodies(), key=lambda b: b.centroid[0]).tag


def series_bar(project, order=1, force=F):
    """Two 50 mm blocks (soft, then stiff) on symmetry rollers, pulled at x = 100."""
    project.new_shape("bonded_blocks", length1=50, length2=50, width=40, height=20)
    for axis in range(3):
        project.add_fixture(2, faces_at(project, axis, 0.0), kind="roller")
    project.add_load("force", 2, faces_at(project, 0, 100.0), force, (1, 0, 0))
    project.set_material(SOFT)
    project.assign_material([right_body(project)], STIFF)
    project.generate_mesh(MeshSettings(size=10, order=order))
    return project.solve()


# ---------------------------------------------------------------------------- materials
def test_bonded_shapes_have_two_connected_bodies(project):
    for kind, dim in (("bonded_strips", 2), ("bonded_blocks", 3)):
        project.new_shape(kind)
        bodies = project.bodies()
        assert project.model_dim == dim and len(bodies) == 2
        shared = set(project.body_faces([bodies[0].tag])) & set(project.body_faces([bodies[1].tag]))
        assert len(shared) == 1                      # bonded: one face (2D: edge) between them
        assert project.bodies_of(dim - 1, list(shared)) == sorted(b.tag for b in bodies)


def test_two_materials_in_series(project):
    r = series_bar(project)
    assert [m.name for m in r.materials] == ["soft", "stiff"]
    end = np.abs(r.mesh.nodes[:, 0] - 100) < 1e-9
    mid = np.abs(r.mesh.nodes[:, 0] - 50) < 1e-9
    u_mid, u_end = F * 50 / (SOFT.E * A), F * 50 / (SOFT.E * A) + F * 50 / (STIFF.E * A)
    np.testing.assert_allclose(r.displacement[mid, 0], u_mid, rtol=1e-9)
    np.testing.assert_allclose(r.displacement[end, 0], u_end, rtol=1e-9)
    np.testing.assert_allclose(r.field("Stress XX"), F / A, rtol=1e-9)        # same force in both
    # each piece is checked against its own yield strength (the interface: the weaker one)
    left = r.mesh.nodes[:, 0] < 50 - 1e-9
    right = r.mesh.nodes[:, 0] > 50 + 1e-9
    fos = r.field("Factor of safety")
    np.testing.assert_allclose(fos[left], SOFT.yield_strength / (F / A), rtol=1e-9)
    np.testing.assert_allclose(fos[right], STIFF.yield_strength / (F / A), rtol=1e-9)
    np.testing.assert_allclose(fos[mid], SOFT.yield_strength / (F / A), rtol=1e-9)
    regions = r.region_nodes()
    assert len(regions) == 2 and set(regions[0]) & set(regions[1]) == set(np.flatnonzero(mid))
    assert "soft" in r.summary() and "stiff" in r.summary()


def test_body_material_replaces_the_main_one(project):
    """A part made of one body with a body material: the main material is not needed."""
    project.new_shape("box", length=100, width=40, height=20)
    for axis in range(3):
        project.add_fixture(2, faces_at(project, axis, 0.0), kind="roller")
    project.add_load("force", 2, faces_at(project, 0, 100.0), F, (1, 0, 0))
    project.assign_material([project.bodies()[0].tag], STIFF)
    assert project.material is None and project.used_materials() == [STIFF]
    assert not [m for lvl, m in project.issues() if lvl == "error"]
    project.generate_mesh(MeshSettings(size=20, order=1))
    r = project.solve()
    np.testing.assert_allclose(r.field("Stress XX"), F / A, rtol=1e-9)
    assert r.material is STIFF


def test_unassigned_body_needs_the_main_material(project):
    project.new_shape("bonded_blocks")
    project.add_fixture(2, faces_at(project, 0, 0.0), kind="fixed")
    project.add_load("force", 2, faces_at(project, 0, 100.0), F, (1, 0, 0))
    project.assign_material([right_body(project)], STIFF)
    project.generate_mesh(MeshSettings(size=20, order=1))
    with pytest.raises(ValueError, match="material"):
        project.solve()


def test_gravity_and_temperature_need_every_material(project):
    project.new_shape("bonded_blocks")
    project.add_fixture(2, faces_at(project, 0, 0.0), kind="fixed")
    project.set_material(SOFT)
    project.assign_material([right_body(project)], Material("bare", E=1e5, nu=0.3, yield_strength=100))
    project.set_temperature_change(30.0)
    assert any("bare" in m and "thermal expansion" in m for _, m in project.issues())
    project.generate_mesh(MeshSettings(size=20, order=1))
    with pytest.raises(ValueError, match="thermal expansion"):
        project.solve()


def test_heated_bar_of_two_materials(project):
    """Bar of two materials heated with its sides held by rollers (nu = 0): each piece grows
    along the bar by its own alpha dT and pushes on the rollers with its own -E alpha dT."""
    project.new_shape("bonded_blocks", length1=50, length2=50, width=40, height=20)
    project.add_fixture(2, faces_at(project, 0, 0.0), kind="roller")
    for axis, far in ((1, 40.0), (2, 20.0)):
        project.add_fixture(2, faces_at(project, axis, 0.0) + faces_at(project, axis, far), kind="roller")
    project.set_material(SOFT)
    project.assign_material([right_body(project)], STIFF)
    project.set_temperature_change(40.0)
    project.generate_mesh(MeshSettings(size=10, order=1))
    r = project.solve()
    x = r.mesh.nodes[:, 0]
    grow = 50 * SOFT.alpha * 40 + 50 * STIFF.alpha * 40
    np.testing.assert_allclose(r.displacement[np.abs(x - 100) < 1e-9, 0], grow, rtol=1e-9)
    np.testing.assert_allclose(r.field("Stress XX"), 0.0, atol=1e-8)
    syy = r.field("Stress YY")
    np.testing.assert_allclose(syy[x < 50 - 1e-9], -SOFT.E * SOFT.alpha * 40, rtol=1e-9)
    np.testing.assert_allclose(syy[x > 50 + 1e-9], -STIFF.E * STIFF.alpha * 40, rtol=1e-9)


def test_assignment_survives_split_save_and_undo(project, tmp_path):
    project.new_shape("bonded_blocks")
    project.set_material(SOFT)
    tag = right_body(project)
    ma = project.assign_material([tag], STIFF, name="Right block")
    assert ma.describe() == f"stiff on body {tag}" and len(ma.sizes) == 1
    assert project.undo_text() == "Right block" or project.can_undo
    top = faces_at(project, 2, 20.0)
    project.add_split_line("plane", 2, top, (75, 0, 0), (1, 0, 0))
    assert [m.material for m in project.material_assignments] == [STIFF]
    assert project.used_materials() == [SOFT, STIFF]
    path = project.save_project(tmp_path / "two.feaproj")
    other = Project()
    try:
        other.open(path)
        (got,) = other.material_assignments
        assert got.name == "Right block" and got.material == STIFF
        assert got.tags == (right_body(other),)
    finally:
        other.close()
    project.undo()                                    # the split line
    assert [m.material for m in project.material_assignments] == [STIFF]
    project.undo()                                    # the assignment
    assert project.material_assignments == []
    project.redo()
    assert [m.name for m in project.material_assignments] == ["Right block"]
    project.remove_item(project.material_assignments[0])
    assert project.material_assignments == []


def test_make_material_assignment_checks(project):
    project.new_shape("bonded_strips")
    with pytest.raises(ValueError):
        project.make_material_assignment([], STIFF)
    with pytest.raises(ValueError):
        project.make_material_assignment([99], STIFF)
    with pytest.raises(ValueError, match="material"):
        project.make_material_assignment([1], None)


def test_report_lists_body_materials(project):
    from fea.gui import report

    series_bar(project)
    page = report.build_html(project)
    assert "soft" in page and "stiff" in page and "bonded" in page


# ---------------------------------------------------------------------------- export
def test_export_csv_and_vtu(project, tmp_path):
    from fea.export import export_csv, export_vtu

    r = series_bar(project, order=2)
    csv = export_csv(r, tmp_path / "r.csv")
    assert csv.read_bytes().startswith(codecs.BOM_UTF8)          # BOM, for Excel
    lines = csv.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split(",")
    assert header[:4] == ["node", "x (mm)", "y (mm)", "z (mm)"]
    assert "von Mises stress (MPa)" in header and "Factor of safety" in header
    used = {int(n) for b in r.mesh.domain_blocks() for n in b.connectivity.ravel()}
    assert len(lines) - 1 == len(used)
    row = np.array([float(v) for v in lines[1].split(",")])
    i = int(np.flatnonzero(np.asarray(r.mesh.node_tags) == row[0])[0])
    assert row[header.index("Displacement X (mm)")] == pytest.approx(r.displacement[i, 0], rel=1e-8)

    vtu = export_vtu(r, tmp_path / "r.vtu", convert=lambda v, u: (v / 25.4, "in") if u == "mm" else (v, u))
    root = ET.parse(vtu).getroot()
    piece = root.find("UnstructuredGrid/Piece")
    n_cells = sum(len(b) for b in r.mesh.domain_blocks())
    assert int(piece.get("NumberOfPoints")) == r.mesh.n_nodes and int(piece.get("NumberOfCells")) == n_cells
    names = [a.get("Name") for a in piece.find("PointData")]
    assert names[0] == "Displacement (in)" and "von Mises stress (MPa)" in names
    mats = next(a for a in piece.find("CellData") if a.get("Name") == "Material")
    assert set(int(x) for x in mats.text.split()) == {0, 1}
    pts = np.array(piece.find("Points/DataArray").text.split(), float).reshape(-1, 3)
    np.testing.assert_allclose(pts, r.mesh.nodes / 25.4)


def test_vtu_opens_in_vtk(project, tmp_path):
    from fea.export import export_vtu

    try:
        import pyvista as pv
        importlib.import_module("vtkmodules.vtkIOXML")
    except ImportError as exc:                       # not installed, or blocked by the system
        pytest.skip(f"VTK cannot load: {exc}")
    r = series_bar(project, order=1)
    grid = pv.read(export_vtu(r, tmp_path / "r.vtu"))
    assert grid.n_points == r.mesh.n_nodes and grid.n_cells == sum(len(b) for b in r.mesh.domain_blocks())
    assert grid.volume == pytest.approx(100 * 40 * 20, rel=1e-9)        # cells drawn the right way round


# ---------------------------------------------------------------------------- show the math
def test_element_stiffness_matrices_add_up_to_K(project):
    from fea import explain

    project.new_shape("bonded_strips", width1=20, width2=20, height=10)
    project.add_fixture(1, [e.tag for e in project.entities(1) if abs(e.centroid[0]) < 1e-6], kind="fixed")
    project.add_load("force", 1, [e.tag for e in project.entities(1) if abs(e.centroid[0] - 40) < 1e-6],
                     1000.0, (1, 0, 0))
    project.set_material(SOFT)
    project.assign_material([max(project.bodies(), key=lambda b: b.centroid[0]).tag], STIFF)
    project.generate_mesh(MeshSettings(size=10, order=1, quads=True))
    r = project.solve()
    ndof = r.mesh.n_nodes * r.ndim
    K = np.zeros((ndof, ndof))
    for b, (_name, n) in enumerate(explain.element_count(r)):
        for e in range(n):
            m = explain.element_matrices(r, b, e)
            K[np.ix_(m["dofs"], m["dofs"])] += m["ke"]
            np.testing.assert_allclose(m["ke"], m["ke"].T, atol=1e-9 * abs(m["ke"]).max())
            assert m["material"].name in ("soft", "stiff")
    np.testing.assert_allclose(K, r.K.toarray(), atol=1e-12 * abs(K).max())     # the solver's K
    page = explain.explain_html(r)
    assert "k<sub>e</sub>" in page or "kₑ" in page
    assert "soft" in page and "stiff" in page


# ---------------------------------------------------------------------------- dialogs (no 3D view)
@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_material_assignment_dialog(app, project):
    from fea.gui.dialogs import MaterialAssignmentDialog

    project.new_shape("bonded_blocks")
    project.set_material(SOFT)
    project.custom_materials.append(STIFF)
    right = right_body(project)
    end = faces_at(project, 0, 100.0)
    dlg = MaterialAssignmentDialog(project, selection=(2, end), material=STIFF)
    try:
        assert dlg.picker.checked() == (3, [right])              # a clicked face picks its body
        assert dlg.picker.preview() == (2, project.body_faces([right]))
        dlg.picker.on_view_selection(1, [e.tag for e in project.entities(1)])    # every edge: both
        assert dlg.picker.checked() == (3, sorted(b.tag for b in project.bodies()))
        dlg.picker.set_checked(3, [right])
        got = []
        dlg.submitted.connect(lambda new, old: got.append((new, old)))
        dlg._submit()
        (new, old), = got
        assert old is None and new.material is STIFF and new.tags == (right,)
    finally:
        dlg.deleteLater()
    project.add_item(new)
    edit = MaterialAssignmentDialog(project, new)
    try:
        assert edit.picker.checked() == (3, [right]) and edit.material.currentData() is STIFF
        edit.picker.set_checked(3, [])
        edit._submit()
        assert "Select at least one body" in edit.error.text()
    finally:
        edit.deleteLater()


def test_body_picker_in_2d(app, project):
    from fea.gui.dialogs import BodyPicker

    project.new_shape("bonded_strips")
    picker = BodyPicker(project)
    left = min(project.bodies(), key=lambda b: b.centroid[0]).tag
    edge = [e.tag for e in project.entities(1) if abs(e.centroid[0]) < 1e-6]
    picker.on_view_selection(1, edge)
    assert picker.checked() == (2, [left]) and picker.preview() == (2, [left])
    picker.deleteLater()


def test_material_library_assign_to_bodies(app, project):
    from fea.gui.dialogs import MaterialLibraryDialog

    project.new_shape("bonded_blocks")
    dlg = MaterialLibraryDialog(project)
    try:
        assert dlg.select("Aluminum 6061-T6")
        dlg._assign_bodies()
        assert dlg.for_bodies.name == "Aluminum 6061-T6" and project.material is None
    finally:
        dlg.deleteLater()


def test_math_dialog(app, project, tmp_path):
    from fea.gui.dialogs import MathDialog

    project.new_shape("bonded_strips", width1=20, width2=20, height=10)
    project.add_fixture(1, [e.tag for e in project.entities(1) if abs(e.centroid[0]) < 1e-6], kind="fixed")
    project.add_load("force", 1, [e.tag for e in project.entities(1) if abs(e.centroid[0] - 40) < 1e-6],
                     1000.0, (1, 0, 0))
    project.set_material(SOFT)
    project.assign_material([right_body(project)], STIFF)
    project.generate_mesh(MeshSettings(size=10, order=1, quads=True))
    r = project.solve()
    dlg = MathDialog(r)
    try:
        first = dlg.view.toPlainText()
        assert "soft" in first and "stiff" in first
        assert dlg.element.maximum() == len(r.elements[0].block)
        dlg.element.setValue(dlg.element.maximum())
        assert dlg.view.toPlainText() != first                    # another element's B and k_e
        saved = dlg.save(str(tmp_path / "math.html"))
        assert "<table" in (tmp_path / "math.html").read_text(encoding="utf-8") and saved
    finally:
        dlg.deleteLater()


def test_graph_has_a_yield_line_per_material(app, project):
    pytest.importorskip("matplotlib")
    from fea.gui.dialogs import GraphDialog

    r = series_bar(project, force=100e3)                  # 125 MPa: above soft (100), below stiff (250)
    dlg = GraphDialog(r)
    try:
        dlg.quantity.setCurrentText("von Mises stress")
        state = dlg.yield_state
        assert [x["material"] for x in state["lines"]] == ["soft", "stiff"]
        soft, stiff = state["lines"]
        assert soft["exceeded"] and not stiff["exceeded"] and state["exceeded"]
        assert soft["max"] == pytest.approx(125.0) and stiff["value"] == pytest.approx(250.0)
        assert "factor of safety 2" in stiff["label"]
    finally:
        dlg.deleteLater()


# ---------------------------------------------------------------------------- review fixes
def test_unused_main_material_is_left_out(project):
    """Every body has its own material: the main one (here without density) is not used, so
    gravity works and the result lists only the materials in the model."""
    project.new_shape("bonded_blocks")
    project.add_fixture(2, faces_at(project, 0, 0.0))
    project.set_material(Material("no density", E=1e5, nu=0.3, yield_strength=100))
    project.assign_material([b.tag for b in project.bodies()], STIFF)
    project.set_gravity(True, (0, 0, -1), 9.80665)
    project.generate_mesh(MeshSettings(size=20, order=1))
    r = project.solve()
    assert r.materials == [STIFF] and r.material == STIFF
    weight = STIFF.density * 100 * 40 * 20 * 1e-9 * 9.80665
    assert float(r.reactions.sum(axis=0)[2]) == pytest.approx(weight, rel=1e-9)


def test_stress_is_not_averaged_across_a_bond(project):
    """Bending across a bond: each material keeps its own stress at the shared nodes."""
    project.new_shape("bonded_blocks", length1=50, length2=50, width=40, height=20)
    project.add_fixture(2, faces_at(project, 0, 0.0))
    project.add_load("force", 2, faces_at(project, 0, 100.0), 2000.0, (0, 0, -1))
    project.set_material(Material("A", E=70e3, nu=0.33, yield_strength=100))
    project.assign_material([right_body(project)], Material("B", E=210e3, nu=0.28, yield_strength=250))
    project.generate_mesh(MeshSettings(size=10, order=2))
    r = project.solve()
    bond = np.flatnonzero(np.abs(r.mesh.nodes[:, 0] - 50) < 1e-9)
    vm_a, vm_b = (r.material_field("von Mises stress", i)[bond] for i in range(2))
    assert not np.allclose(vm_a, vm_b, rtol=1e-3)                 # the stress jumps at the bond
    np.testing.assert_allclose(r.von_mises[bond], np.maximum(vm_a, vm_b), rtol=1e-12)
    fos = np.minimum(100 / vm_a, 250 / vm_b)
    np.testing.assert_allclose(r.field("Factor of safety")[bond], fos, rtol=1e-12)
    # away from the bond the fields are those of the one material there
    a_only = np.setdiff1d(r.region_nodes()[0], bond)
    np.testing.assert_allclose(r.von_mises[a_only], r.material_field("von Mises stress", 0)[a_only])


def test_error_estimate_recovers_within_each_material(project):
    from fea.adaptivity import zz_error

    r = series_bar(project)                       # uniform stress in both: no error anywhere
    est = zz_error(r)
    assert est.relative_error < 1e-8


def _open_geo(project, tmp_path, text):
    path = tmp_path / "model.geo"
    path.write_text('SetFactory("OpenCASCADE");\n' + text, encoding="utf-8")
    project.open(path)


def test_concentric_bodies_keep_their_materials(project, tmp_path):
    """A disk in a ring has the same centre: bodies are told apart by their bounding box."""
    _open_geo(project, tmp_path, "Disk(1) = {0, 0, 0, 10};\nDisk(2) = {0, 0, 0, 20};\n"
                                 "BooleanFragments{ Surface{1, 2}; Delete; }{}\n")
    bodies = project.bodies()
    assert len(bodies) == 2 and len(project.body_pieces()) == 1
    ring = max(bodies, key=lambda b: b.measure).tag
    project.set_material(SOFT)
    project.assign_material([ring], STIFF)
    path = project.save_project(tmp_path / "ring.feaproj")
    other = Project()
    try:
        other.open(path)
        (ma,) = other.material_assignments
        assert ma.tags == (max(other.bodies(), key=lambda b: b.measure).tag,)
    finally:
        other.close()


def test_overlapping_and_separate_solids_are_reported(project, tmp_path):
    _open_geo(project, tmp_path, "Rectangle(1) = {0, 0, 0, 20, 10};\nRectangle(2) = {15, 0, 0, 20, 10};\n")
    assert len(project.bodies()) == 3                       # the overlap is a body of its own
    assert "overlap" in project.load_note
    assert any("overlap" in m for lvl, m in project.issues() if lvl == "warning")
    _open_geo(project, tmp_path, "Rectangle(1) = {0, 0, 0, 20, 10};\nRectangle(2) = {30, 0, 0, 20, 10};\n")
    assert project.load_note == "" and len(project.body_pieces()) == 2
    assert any("2 separate pieces" in m for lvl, m in project.issues() if lvl == "warning")


def test_report_matches_equal_materials(project):
    from dataclasses import replace

    from fea.gui import report

    project.new_shape("bonded_blocks")
    project.set_material(SOFT)
    left, right = sorted(b.tag for b in project.bodies())
    project.assign_material([left], STIFF)
    project.assign_material([right], replace(STIFF))       # equal, but another object (as after a reload)
    page = report.build_html(project)
    assert f"<td>{left}, {right}</td>" in page


def test_unit_change_keeps_the_exact_load(app):
    from fea.gui.dialogs import UnitSpin

    spin = UnitSpin(50.0, "force")
    spin.set_unit("kip")
    assert spin.model_value() == 50.0
    spin.set_unit("N")
    assert spin.model_value() == 50.0 and spin.value() == 50.0
    spin.setValue(60.0)                                     # typed by the user
    assert spin.model_value() == 60.0


def test_material_of_a_cylinder_survives_a_split_on_its_curved_face(project):
    project.new_shape("cylinder")
    body = project.bodies()[0].tag
    project.set_material(SOFT)
    project.assign_material([body], STIFF)
    curved = max(project.entities(2), key=lambda e: e.measure)
    project.add_split_line("circle", 2, [curved.tag], curved.centroid, radius=3.0)
    assert [m.material for m in project.material_assignments] == [STIFF]
    assert project.used_materials() == [STIFF]


def test_bodies_of_a_mesh_file_are_connected_through_their_nodes(project, tmp_path):
    """A .msh with only the elements of two volumes that share nodes: one piece, no warning."""
    project.new_shape("bonded_blocks")
    project.generate_mesh(MeshSettings(size=20, order=1))
    gmsh = project._gmsh
    gmsh.model.removePhysicalGroups()
    for b in project.bodies():
        gmsh.model.addPhysicalGroup(3, [b.tag])            # save only the volume elements
    path = tmp_path / "two.msh"
    gmsh.option.setNumber("Mesh.SaveAll", 0)
    gmsh.write(str(path))
    project.open(path)
    assert len(project.bodies()) == 2 and len(project.body_pieces()) == 1
    assert not any("separate pieces" in m for _, m in project.issues())
