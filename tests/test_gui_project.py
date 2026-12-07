"""Tests for the GUI's model layer (fea.gui.project) - no Qt needed."""

import os
from pathlib import Path

import numpy as np
import pytest

from fea.gui.project import SHAPES, MeshSettings, Project
from fea.materials import get_material

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "examples" / "geometry"


@pytest.fixture
def project():
    p = Project()
    yield p
    p.close()


def edges_at(project, x=None, y=None, centre=None):
    out = []
    for e in project.entities(1):
        c = e.centroid
        if x is not None and abs(c[0] - x) < 1e-5:
            out.append(e.tag)
        elif y is not None and abs(c[1] - y) < 1e-5 and x is None:
            out.append(e.tag)
        elif centre is not None and np.allclose(c[:2], centre, atol=1e-5):
            out.append(e.tag)
    return out


@pytest.mark.parametrize("kind", list(SHAPES))
def test_shapes_build_and_display(project, kind):
    project.new_shape(kind)
    assert project.model_dim == SHAPES[kind][1]
    d = project.display_data()
    assert len(d.faces) > 0 and len(d.lines) > 0
    assert d.face_entity.shape == (len(d.faces),)
    assert d.line_entity.shape == (len(d.lines),)
    assert not d.is_mesh
    for dim in range(project.model_dim + 1):
        assert project.entities(dim)


def test_entity_labels_and_measures(project):
    project.new_shape("box", length=100, width=40, height=20)
    faces = project.entities(2)
    assert sorted(round(f.measure) for f in faces) == [800, 800, 2000, 2000, 4000, 4000]
    assert "Face" in faces[0].label and "mm²" in faces[0].label
    assert project.size == pytest.approx(np.sqrt(100**2 + 40**2 + 20**2), rel=1e-5)


def test_plate_workflow_to_load_case(project):
    project.new_shape("plate_with_hole", width=100, height=50, radius=10)
    left, right, hole = edges_at(project, x=0), edges_at(project, x=100), edges_at(project, centre=(50, 25))
    assert len(left) == len(right) == len(hole) == 1
    project.add_fixture(1, left)
    project.add_load("force", 1, right, 1000, (1, 0, 0))
    project.add_load("pressure", 1, hole, 5.0)
    project.set_material(get_material("6061"))
    project.set_2d_settings(thickness=5)
    mesh = project.generate_mesh(MeshSettings(size=4, order=2))
    assert mesh.dim == 2 and "tri6" in mesh.element_types
    lc = project.build_load_case()
    assert lc.thickness == 5
    forces = {d.label: d for d in lc.distributed_loads}
    np.testing.assert_allclose(forces["fea_load_0"].resultant, [1000, 0], atol=1e-9)
    np.testing.assert_allclose(forces["fea_load_1"].resultant, [0, 0], atol=1e-9)
    assert lc.constrained_dofs()[0].size == 2 * mesh.group_nodes("fea_fixture_0").size
    issues = project.issues()
    assert all(level == "ok" for level, _ in issues[:-1])
    assert "Not solved" in issues[-1][1]
    result = project.solve()
    assert project.result_is_current
    assert result.plane == "stress" and result.load_case.thickness == 5
    np.testing.assert_allclose(result.reactions.sum(axis=0), [-1000, 0], atol=1e-8)
    assert all(level == "ok" for level, _ in project.issues())
    project.add_load("force", 1, right, 10, (0, 1, 0))          # any change makes the result stale
    assert not project.result_is_current
    assert "solve again" in project.issues()[-1][1]


def test_solve_requirements_and_gravity(project):
    project.new_shape("box", length=100, width=10, height=10)
    with pytest.raises(ValueError, match="material"):
        project.solve()
    project.set_material(get_material("A36"))
    with pytest.raises(ValueError, match="mesh"):
        project.solve()
    project.generate_mesh(MeshSettings(size=4))
    with pytest.raises(ValueError, match="fixture"):
        project.solve()
    left = [e.tag for e in project.entities(2) if abs(e.centroid[0]) < 1e-5]
    project.add_fixture(2, left)
    with pytest.raises(ValueError, match="load"):
        project.solve()
    project.set_gravity(True)                                     # self-weight only, -z
    r = project.solve()
    weight = 7850 * 9.80665e-9 * 100 * 10 * 10
    np.testing.assert_allclose(r.reactions.sum(axis=0), [0, 0, weight], rtol=1e-9, atol=1e-9)
    assert r.displacement[:, 2].min() < 0
    project.set_gravity(True, direction=(1, 0, 0))
    r = project.solve()
    assert r.reactions.sum(axis=0)[0] == pytest.approx(-weight)
    custom = __import__("fea").Material("no density", E=1e5, nu=0.3, yield_strength=100)
    project.set_material(custom)
    with pytest.raises(ValueError, match="density"):
        project.solve()


def test_quads_and_rebuild_after_editing(project):
    project.new_shape("rectangle", width=100, height=20)
    project.add_fixture(1, edges_at(project, x=0), components="x")
    mesh = project.generate_mesh(MeshSettings(size=5, quads=True))
    assert "quad9" in mesh.element_types            # quadratic by default
    lc = project.build_load_case()
    assert lc.constrained_dofs()[0].size == mesh.group_nodes("fea_fixture_0").size   # x only
    # editing fixtures/loads after meshing does not need a re-mesh
    f = project.fixtures[0]
    project.replace_item(f, project.make_fixture(1, f.tags, "xy", f.name))
    project.add_load("traction", 1, edges_at(project, x=100), 2.0, (0, -1, 0))
    lc = project.build_load_case()
    np.testing.assert_allclose(lc.distributed_loads[0].resultant, [0, -2.0 * 20], atol=1e-9)
    assert project.mesh_is_current
    project.set_mesh_settings(MeshSettings(size=2))
    assert not project.mesh_is_current
    assert any("re-mesh" in msg for _, msg in project.issues())


def test_point_force_split_between_points(project):
    project.new_shape("box")
    top_corners = [e.tag for e in project.entities(0) if abs(e.centroid[2] - 20) < 1e-6]
    assert len(top_corners) == 4
    project.add_fixture(2, [min(project.entities(2), key=lambda e: e.centroid[2]).tag])
    project.add_load("force", 0, top_corners, 400, (0, 0, -1))
    project.generate_mesh()
    lc = project.build_load_case()
    assert len(lc.point_loads) == 4
    np.testing.assert_allclose(sum(p.force for p in lc.point_loads), [0, 0, -400])


def test_validation_errors(project):
    with pytest.raises(ValueError, match="open or create"):
        project.add_fixture(1, [1])
    project.new_shape("rectangle")
    with pytest.raises(ValueError, match="select at least one"):
        project.add_fixture(1, [])
    with pytest.raises(ValueError, match="does not exist"):
        project.add_fixture(1, [999])
    with pytest.raises(ValueError, match="2D model has no z"):
        project.add_fixture(1, [1], components="z")
    with pytest.raises(ValueError, match="edges"):
        project.add_load("pressure", 0, [1], 1.0)
    with pytest.raises(ValueError, match="2D model has no z"):
        project.add_load("force", 1, [1], 10, (0, 0, 1))
    with pytest.raises(ValueError, match="non-zero"):
        project.add_load("force", 1, [1], 0, (1, 0, 0))
    with pytest.raises(ValueError, match="non-zero vector"):
        project.add_load("force", 1, [1], 5, (0, 0, 0))
    with pytest.raises(ValueError, match="moment acts about the z axis"):
        project.add_load("moment", 1, [1], 5, (1, 0, 0))
    with pytest.raises(ValueError, match="unknown load"):
        project.add_load("torque", 1, [1], 5, (0, 0, 1))
    with pytest.raises(ValueError):
        project.set_mesh_settings(MeshSettings(size=-1))
    with pytest.raises(ValueError):
        project.new_shape("plate_with_hole", width=10, height=10, radius=6)
    with pytest.raises(ValueError):
        project.new_shape("sphere")


def test_negative_force_flips_direction(project):
    project.new_shape("rectangle")
    load = project.add_load("force", 1, [1], -50, (0, 1, 0))
    assert load.magnitude == 50 and load.direction == (0.0, -1.0, 0.0)
    assert "-Y" in load.describe()


def test_inward_directions(project):
    project.new_shape("plate_with_hole", width=100, height=50, radius=10)
    hole = edges_at(project, centre=(50, 25))[0]
    pts = np.array([[60.0, 25, 0], [50, 15.0, 0], [100, 25, 0]])
    nrm = np.array([[1.0, 0, 0], [0, 1.0, 0], [1.0, 0, 0]])
    tags = [hole, hole, edges_at(project, x=100)[0]]
    p, inward = project.inward_directions(pts, nrm, 1, tags)
    np.testing.assert_allclose(inward, [[1, 0, 0], [0, -1, 0], [-1, 0, 0]], atol=1e-9)


def test_open_geo_with_named_groups(project):
    project.open(GEOMETRY / "plate_with_hole.geo")
    names = {g[0] for g in project.named_groups()}
    assert {"left", "right", "hole", "plate"} <= names
    project.generate_mesh()
    assert {"left", "right"}.isdisjoint(g[0] for g in project.named_groups() if g[0].startswith("fea_"))


def test_open_step_and_msh(project, tmp_path):
    import gmsh

    gmsh.model.add("w")
    gmsh.model.occ.addBox(0, 0, 0, 1, 2, 3)
    gmsh.model.occ.synchronize()
    step = tmp_path / "part 1.step"
    gmsh.write(str(step))
    project.open(step)
    assert project.model_dim == 3 and len(project.entities(2)) == 6
    lo, hi = project.bounding_box()
    np.testing.assert_allclose(hi - lo, [1, 2, 3], atol=1e-5)
    project.generate_mesh(MeshSettings(size=0.5))
    msh = tmp_path / "part.msh"
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    gmsh.write(str(msh))
    project.open(msh)
    assert project.is_mesh_only and project.model_dim == 3
    assert project.display_data().is_mesh
    mesh = project.generate_mesh()
    assert mesh.n_elements > 0


def test_open_stl(project, tmp_path):
    import gmsh

    gmsh.model.add("s")
    gmsh.model.occ.addBox(0, 0, 0, 10, 10, 10)
    gmsh.model.occ.synchronize()
    gmsh.model.mesh.generate(2)
    stl = tmp_path / "box.stl"
    gmsh.write(str(stl))
    project.open(stl)
    assert project.model_dim == 3
    faces = project.entities(2)
    assert len(faces) >= 6
    project.add_fixture(2, [faces[0].tag])
    mesh = project.generate_mesh(MeshSettings(size=2.5, order=1))
    assert "tet4" in mesh.element_types
    vol = sum(abs(v) for v in mesh.signed_measures("tet4"))
    assert vol == pytest.approx(1000, rel=1e-6)
    assert project.build_load_case().constrained_dofs()[0].size > 0


def test_open_errors(project, tmp_path):
    with pytest.raises(FileNotFoundError):
        project.open(tmp_path / "missing.step")
    bad = tmp_path / "x.dwg"
    bad.write_text("nope")
    with pytest.raises(ValueError, match="unsupported"):
        project.open(bad)
    broken = tmp_path / "broken.geo"
    broken.write_text("Point(1) = {0,0,0;\n")
    with pytest.raises(RuntimeError, match="could not read"):
        project.open(broken)
    project.new_shape("box")                                # still usable afterwards
    assert project.model_dim == 3


def test_sldprt_without_solidworks(project, tmp_path, monkeypatch):
    import fea.cad_import as cad

    part = tmp_path / "part.SLDPRT"
    part.write_bytes(b"not really a part")
    monkeypatch.setattr(cad, "solidworks_available", lambda: False)
    with pytest.raises(RuntimeError, match="STEP"):
        project.open(part)


@pytest.mark.skipif(not os.environ.get("FEA_TEST_SLDPRT"),
                    reason="starts SolidWorks; set FEA_TEST_SLDPRT=<path to a .sldprt solid part> to run")
def test_sldprt_with_solidworks(project, tmp_path):
    import shutil

    from fea.cad_import import solidworks_available

    if not solidworks_available():
        pytest.skip("SolidWorks is not installed")
    part = tmp_path / Path(os.environ["FEA_TEST_SLDPRT"]).name     # work on a copy
    shutil.copy(os.environ["FEA_TEST_SLDPRT"], part)
    project.open(part)
    assert project.model_dim == 3 and project.name == part.name
    assert len(project.entities(2)) > 0
    project.add_fixture(2, [project.entities(2)[0].tag])
    assert project.generate_mesh().n_elements > 0



def test_quadratic_by_default_and_thickness_based_size(project):
    project.new_shape("box", length=1000, width=40, height=20)
    assert project.mesh_settings.order == 2
    t = project.characteristic_thickness()
    assert t == pytest.approx(2 * 1000 * 40 * 20 / (2 * (1000 * 40 + 1000 * 20 + 40 * 20)), rel=1e-6)
    assert project.default_mesh_size() == pytest.approx(t / 2, rel=0.05)      # ~2 elements through
    project.new_shape("rectangle", width=100, height=20)
    assert project.characteristic_thickness() == pytest.approx(2 * 100 * 20 / 240, rel=1e-6)
    assert project.default_mesh_size() <= project.size / 20


def test_auto_mesh_matches_beam_theory(project):
    L, W, H, P = 200.0, 20.0, 10.0, 100.0
    project.new_shape("box", length=L, width=W, height=H)
    project.add_fixture(2, [e.tag for e in project.entities(2) if abs(e.centroid[0]) < 1e-5])
    tip = [e.tag for e in project.entities(2) if abs(e.centroid[0] - L) < 1e-5]
    project.add_load("force", 2, tip, P, (0, 0, -1))
    project.set_material(get_material("1018"))
    mesh = project.generate_mesh()                       # all defaults
    r = project.solve()
    E, nu = 205e3, 0.29
    I, G = W * H ** 3 / 12, E / (2 * (1 + nu))
    exact = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * W * H)
    defl = -r.displacement[np.abs(mesh.nodes[:, 0] - L) < 1e-6, 2].mean()
    assert defl == pytest.approx(exact, rel=0.03)
    assert not [m for lvl, m in project.issues() if lvl == "warning"]


def test_linear_and_coarse_mesh_warnings(project):
    project.new_shape("box", length=1000, width=40, height=20)
    project.generate_mesh(MeshSettings(order=1))
    assert project.has_linear_elements()
    assert any("Linear elements" in m for _, m in project.issues())
    project.generate_mesh(MeshSettings(size=40))
    assert not project.has_linear_elements()
    assert any("coarse" in m for _, m in project.issues())


def test_force_total_vs_per_item(project):
    project.new_shape("box", length=100, width=10, height=10)
    project.add_fixture(2, [e.tag for e in project.entities(2) if abs(e.centroid[0]) < 1e-5])
    project.set_material(get_material("1018"))
    corners = [e.tag for e in project.entities(0) if abs(e.centroid[0] - 100) < 1e-5]
    faces = [e.tag for e in project.entities(2) if abs(e.centroid[0] - 100) < 1e-5 or abs(e.centroid[2] - 10) < 1e-5]
    assert len(corners) == 4 and len(faces) == 2
    project.generate_mesh(MeshSettings(size=4))
    for dim, tags in ((0, corners), (2, faces)):
        for dist, total in (("total", 100.0), ("per_item", 100.0 * len(tags))):
            project.loads.clear()
            load = project.add_load("force", dim, tags, 100, (0, 0, -1), distribution=dist)
            assert load.total_magnitude == pytest.approx(total)
            r = project.solve()
            assert r.reactions.sum(axis=0)[2] == pytest.approx(total, rel=1e-9)
    assert "per item (total 200 N)" in load.describe()
    assert project.make_load("pressure", 2, faces, 1.0, distribution="per_item").distribution == "total"
    with pytest.raises(ValueError, match="distribution"):
        project.make_load("force", 2, faces, 1.0, (0, 0, 1), distribution="each")


def test_folded_quadratic_elements_are_repaired(project):
    import gmsh

    from fea.gui.project import from_gmsh_model
    from fea.solver import invalid_elements

    project.new_shape("box", length=20, width=10, height=10)
    project.generate_mesh(MeshSettings(size=4, order=2))
    assert not invalid_elements(project.mesh)
    # fold one tet10: drag a mid-side node far through the opposite face
    _, nodes = gmsh.model.mesh.getElementsByType(11)
    tags = np.asarray(nodes, dtype=np.int64).reshape(-1, 10)
    corner_tags, mid = tags[0, :4], int(tags[0, 4])            # node 4 sits on edge 0-1
    xyz = np.array([gmsh.model.mesh.getNode(int(t))[0] for t in corner_tags])
    pushed = xyz[[0, 1]].mean(axis=0) + 3.0 * (xyz[[2, 3]].mean(axis=0) - xyz[[0, 1]].mean(axis=0))
    _, _, dim, tag = gmsh.model.mesh.getNode(mid)
    gmsh.model.mesh.setNode(mid, list(pushed), [])
    project.mesh = from_gmsh_model()
    assert invalid_elements(project.mesh)                       # the check finds it
    project._repair_invalid_elements()
    assert not invalid_elements(project.mesh)                   # ... and the repair fixes it
    assert project.mesh_repair_note and "still inverted" not in project.mesh_repair_note


def _plate_with_holes_files(tmp_path):
    """A small block with two round through-holes, as STEP and as STL."""
    import gmsh

    gmsh.model.add("holes")
    occ = gmsh.model.occ
    box = occ.addBox(0, 0, 0, 200, 40, 10)
    cyl = [occ.addCylinder(x, 20, -1, 0, 0, 12, 6) for x in (60, 140)]
    occ.cut([(3, box)], [(3, c) for c in cyl])
    occ.synchronize()
    step = tmp_path / "holes.step"
    gmsh.write(str(step))
    gmsh.option.setNumber("Mesh.MeshSizeMax", 4)
    gmsh.model.mesh.generate(2)
    stl = tmp_path / "holes.stl"
    gmsh.write(str(stl))
    gmsh.model.mesh.clear()
    return step, stl


def test_parts_with_holes_mesh_without_folded_elements(project, tmp_path):
    from fea.solver import invalid_elements

    step, stl = _plate_with_holes_files(tmp_path)
    counts = {}
    for path in (step, stl):
        project.open(path)
        mesh = project.generate_mesh(MeshSettings(size=5))
        assert "tet10" in mesh.element_types
        assert not invalid_elements(mesh)
        counts[path.suffix] = mesh.n_elements
        lo, hi = project.bounding_box()
        faces = project.entities(2)
        project.add_fixture(2, [e.tag for e in faces if abs(e.centroid[0] - lo[0]) < 1e-3])
        project.add_load("force", 2, [e.tag for e in faces if abs(e.centroid[0] - hi[0]) < 1e-3], 100, (0, 0, -1))
        project.set_material(get_material("A36"))
        r = project.solve()
        assert r.displacement[:, 2].min() < 0
    # STL: no curvature over-refinement at the faceted holes (similar element count to STEP)
    assert counts[".stl"] < 2.0 * counts[".step"]


def test_stl_uses_straight_sided_quadratic_elements(project, tmp_path):
    _, stl = _plate_with_holes_files(tmp_path)
    project.open(stl)
    mesh = project.generate_mesh(MeshSettings(size=3, order=2))
    blk = mesh.block("tet10")
    corners = mesh.nodes[blk.connectivity[:, :4]]
    mids = mesh.nodes[blk.connectivity[:, 4:]]
    # Gmsh tet10 edge order: (0,1) (1,2) (2,0) (3,0) (3,2) (3,1)
    pairs = [(0, 1), (1, 2), (2, 0), (3, 0), (3, 2), (3, 1)]
    expected = np.stack([(corners[:, a] + corners[:, b]) / 2 for a, b in pairs], axis=1)
    np.testing.assert_allclose(mids, expected, atol=1e-9)


def test_stl_gets_same_thickness_and_size_as_step(project, tmp_path):
    step, stl = _plate_with_holes_files(tmp_path)
    project.open(step)
    v_step, a_step = project._measures()
    t_step, h_step = project.characteristic_thickness(), project.default_mesh_size()
    project.open(stl)
    v_stl, a_stl = project._measures()                       # from the STL triangles
    assert v_stl == pytest.approx(v_step, rel=0.02) and a_stl == pytest.approx(a_step, rel=0.02)
    assert project.characteristic_thickness() == pytest.approx(t_step, rel=0.02)
    assert project.default_mesh_size() == pytest.approx(h_step, rel=0.05)


@pytest.mark.slow
def test_adaptive_refinement_keeps_refining_on_curved_part_with_hole(project, tmp_path):
    import gmsh

    gmsh.model.add("tube")
    occ = gmsh.model.occ
    outer = occ.addCylinder(0, 0, 0, 60, 0, 0, 10)
    inner = occ.addCylinder(-1, 0, 0, 62, 0, 0, 7)
    tube, _ = occ.cut([(3, outer)], [(3, inner)])
    hole = occ.addCylinder(30, 0, -12, 0, 0, 24, 2.5)
    occ.cut(tube, [(3, hole)])
    occ.synchronize()
    path = tmp_path / "tube.step"
    gmsh.write(str(path))
    project.open(path)

    def ends(x):
        return [t for _, t in gmsh.model.getEntitiesInBoundingBox(x - 1e-3, -11, -11, x + 1e-3, 11, 11, 2)]

    project.add_fixture(2, ends(0))
    project.add_load("force", 2, ends(60), 1000, (1, 0, 0))
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=3))
    st = project.run_convergence(max_iterations=3, max_elements=12_000, tolerance=0.001)
    counts = [s.n_elements for s in st.steps]
    assert all(b > a for a, b in zip(counts, counts[1:])), counts   # never coarser on curved walls
    assert all(s.max_displacement > 0 for s in st.steps)


# --------------------------------------------------------------------------- supports, moments, point loads
def faces_at(project, axis, value):
    return [e.tag for e in project.entities(2) if abs(e.centroid[axis] - value) < 1e-5]


def test_roller_supports_on_box_give_uniaxial_tension(project):
    project.new_shape("box", length=100, width=40, height=20)
    for axis in range(3):
        f = project.add_fixture(2, faces_at(project, axis, 0.0), kind="roller")
        assert f.kind == "roller" and f.describe().startswith("Roller")
    project.add_load("force", 2, faces_at(project, 0, 100.0), 8000.0, (1, 0, 0))
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=10, order=1))
    r = project.solve()
    E, A = project.material.E, 40 * 20
    end = np.abs(r.mesh.nodes[:, 0] - 100) < 1e-6
    np.testing.assert_allclose(r.displacement[end, 0], 8000 * 100 / (A * E), rtol=1e-9)


def test_fixture_kind_validation(project):
    project.new_shape("box", length=100, width=40, height=20)
    with pytest.raises(ValueError, match="faces"):
        project.add_fixture(1, [1], kind="roller")                # rollers go on faces in 3D
    with pytest.raises(ValueError, match="round hole"):
        project.add_fixture(2, faces_at(project, 0, 0.0), kind="hinge")
    with pytest.raises(ValueError):
        project.add_fixture(2, faces_at(project, 0, 0.0), kind="glued")


def test_2d_hinge_and_moment(project):
    project.new_shape("plate_with_hole", width=100, height=50, radius=10)
    hole = edges_at(project, centre=(50, 25))
    f = project.add_fixture(1, hole, kind="hinge")
    assert "Pin / hinge" in f.describe(2) and "axial" not in f.describe(2)
    axis, centre, radius = project.hinge_geometry(1, hole)
    np.testing.assert_allclose(axis, (0, 0, 1))
    np.testing.assert_allclose(centre[:2], (50, 25), atol=1e-6)
    assert radius == pytest.approx(10, rel=1e-3)
    project.add_fixture(1, edges_at(project, x=0), "x")
    m = project.add_load("moment", 1, edges_at(project, x=100), 5000.0, (0, 0, -1))
    assert m.describe().startswith("Moment 5000 N·mm about -Z")
    project.set_material(get_material("6061"))
    project.generate_mesh(MeshSettings(size=4, order=2))
    r = project.solve()
    nodes = r.mesh.nodes
    on_hole = np.abs(np.linalg.norm(nodes[:, :2] - (50, 25), axis=1) - 10) < 1e-6
    rel = nodes[on_hole, :2] - (50, 25)
    radial = rel / np.linalg.norm(rel, axis=1, keepdims=True)
    u = r.displacement[on_hole]
    assert np.abs((u * radial).sum(axis=1)).max() < 1e-9 * np.abs(r.displacement).max()
    # moment about the pin from the reactions of the left support balances the applied -5000 N mm
    left = np.abs(nodes[:, 0]) < 1e-6
    mz = -((nodes[left, 1] - 25) * r.reactions[left, 0]).sum()
    assert mz == pytest.approx(5000.0, rel=1e-6)


@pytest.mark.filterwarnings("ignore:point load")
def test_point_load_at_any_location(project):
    project.new_shape("box", length=100, width=40, height=20)
    project.add_fixture(2, faces_at(project, 0, 0.0))
    load = project.add_point_load((60.0, 20.0, 20.0), 500.0, (0, 0, -1))
    assert load.location == (60.0, 20.0, 20.0)
    assert load.describe() == "Force 500 N -Z at point (60, 20, 20)"
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=8, order=2))
    r = project.solve()
    loaded = np.flatnonzero(np.abs(r.applied).sum(axis=1) > 0)
    assert loaded.size == 1
    assert np.linalg.norm(r.mesh.nodes[loaded[0]] - (60, 20, 20)) < 8
    np.testing.assert_allclose(r.applied.sum(axis=0), (0, 0, -500), atol=1e-9)
    np.testing.assert_allclose(r.reactions.sum(axis=0), (0, 0, 500), atol=1e-6)
    with pytest.raises(ValueError):
        project.add_point_load((60.0, 20.0, 20.0), 500.0, (0, 0, 0))


# --------------------------------------------------------------------------- split lines
def top_faces(project, z=20.0):
    return [e for e in project.entities(2) if abs(e.centroid[2] - z) < 1e-6]


def test_split_line_plane_keeps_loads_on_both_halves(project):
    project.new_shape("box", length=100, width=40, height=20)
    project.add_fixture(2, faces_at(project, 0, 0.0))
    top = [e.tag for e in top_faces(project)]
    project.add_load("pressure", 2, top, 1.0)
    s = project.add_split_line("plane", 2, top, (50, 0, 0), (1, 0, 0))
    assert s.describe() == "Plane X = 50 mm on 1 face"
    halves = top_faces(project)
    assert len(project.entities(3)) == 1                          # still one solid
    assert sorted(round(e.measure) for e in halves) == [2000, 2000]
    assert sorted(project.loads[0].tags) == sorted(e.tag for e in halves)
    assert project.fixtures[0].tags == tuple(faces_at(project, 0, 0.0))
    assert project.split_lines == [s] and project.geometry_note == ""


def test_split_line_circle_patch_and_solve(project):
    project.new_shape("box", length=100, width=40, height=20)
    project.add_fixture(2, faces_at(project, 2, 0.0))
    top = [e.tag for e in top_faces(project)]
    project.add_split_line("circle", 2, top, (60, 20, 20), radius=8)
    patch = min(top_faces(project), key=lambda e: e.measure)
    assert patch.measure == pytest.approx(np.pi * 64, rel=1e-6)
    assert sum(e.measure for e in top_faces(project)) == pytest.approx(4000, rel=1e-9)
    project.add_load("pressure", 2, [patch.tag], 2.0)
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=4, order=2))
    r = project.solve()
    assert r.applied.sum(axis=0)[2] == pytest.approx(-2.0 * np.pi * 64, rel=2e-3)
    assert r.checks["global"] < 1e-9


def test_split_line_that_misses_changes_nothing(project):
    project.new_shape("box", length=100, width=40, height=20)
    top = [e.tag for e in top_faces(project)]
    project.generate_mesh(MeshSettings(size=10, order=1))
    with pytest.raises(ValueError, match="does not cross"):
        project.add_split_line("plane", 2, top, (500, 0, 0), (1, 0, 0))
    assert len(project.entities(2)) == 6 and not project.split_lines
    assert project.mesh is not None and project.mesh_is_current      # mesh kept
    with pytest.raises(ValueError, match="radius"):
        project.make_split_line("circle", 2, top, (50, 20, 20), radius=0)
    with pytest.raises(ValueError, match="faces"):
        project.make_split_line("plane", 1, [1], (50, 0, 0), (1, 0, 0))


def test_delete_and_edit_split_lines(project):
    project.new_shape("box", length=100, width=40, height=20)
    top = [e.tag for e in top_faces(project)]
    s1 = project.add_split_line("plane", 2, top, (50, 0, 0), (1, 0, 0))
    right = [e.tag for e in top_faces(project) if e.centroid[0] > 50]
    s2 = project.add_split_line("circle", 2, right, (75, 20, 20), radius=5)
    patch = min(top_faces(project), key=lambda e: e.measure)
    left = [e.tag for e in top_faces(project) if e.centroid[0] < 50]
    project.add_load("pressure", 2, [patch.tag], 1.0)
    project.add_fixture(2, left)
    # move the plane: rebuilt from the original geometry, the patch and its load survive
    s1b = project.make_split_line("plane", 2, [project.split_entities(s1)[0]], (30, 0, 0), (1, 0, 0), name="Split-1")
    project.replace_item(s1, s1b)
    assert [s.name for s in project.split_lines] == ["Split-1", "Split-2"]
    assert sorted(round(e.measure, 2) for e in top_faces(project)) == [78.54, 1200.0, 2721.46]
    loaded = [e for e in project.entities(2) if e.tag in project.loads[0].tags]
    assert [round(e.measure, 2) for e in loaded] == [78.54]
    # deleting the plane merges the halves; the fixture on the old left half covers the merged face
    project.remove_item(s1b)
    assert project.split_lines == [s2]
    assert sorted(round(e.measure, 2) for e in top_faces(project)) == [78.54, 3921.46]
    assert [round(e.measure, 2) for e in project.entities(2) if e.tag in project.fixtures[0].tags] == [3921.46]
    project.remove_item(s2)
    assert len(project.entities(2)) == 6 and not project.split_lines
    assert [round(e.measure) for e in project.entities(2) if e.tag in project.loads[0].tags] == [4000]


def test_split_edges_in_2d(project):
    project.new_shape("rectangle", width=100, height=20)
    top = edges_at(project, y=20)
    project.add_load("force", 1, top, 100, (0, -1, 0))
    with pytest.raises(ValueError, match="normal X or Y"):
        project.make_split_line("plane", 1, top, (30, 0, 0), (0, 0, 1))
    project.add_split_line("plane", 1, top, (30, 0, 0), (1, 0, 0))
    assert sorted(round(e.measure) for e in project.entities(1) if abs(e.centroid[1] - 20) < 1e-6) == [30, 70]
    assert len(project.loads[0].tags) == 2
    right = [e.tag for e in project.entities(1) if abs(e.centroid[1] - 20) < 1e-6 and e.centroid[0] > 30]
    project.add_split_line("circle", 1, right, (60, 20, 0), radius=5)
    assert sorted(round(e.measure) for e in project.entities(1) if abs(e.centroid[1] - 20) < 1e-6) == [10, 25, 30, 35]
    assert len(project.loads[0].tags) == 4


def test_split_lines_need_cad_geometry(project, tmp_path):
    import gmsh

    gmsh.model.add("s")
    gmsh.model.occ.addBox(0, 0, 0, 10, 10, 10)
    gmsh.model.occ.synchronize()
    gmsh.model.mesh.generate(2)
    stl = tmp_path / "box.stl"
    gmsh.write(str(stl))
    project.open(stl)
    assert "STL" in project.split_unavailable_reason()
    with pytest.raises(ValueError, match="STL"):
        project.add_split_line("plane", 2, [project.entities(2)[0].tag], (5, 0, 0), (1, 0, 0))


# ---------------------------------------------------------------------------- mesh controls
def _edge_lengths_near(mesh, axis, value, tol):
    """Edge lengths of surface triangles whose centre lies within ``tol`` of the plane."""
    out = []
    for b in mesh.blocks_of_dim(2):
        c = b.corner_connectivity
        x = mesh.nodes[c]
        near = np.abs(x.mean(axis=1)[:, axis] - value) < tol
        e = np.linalg.norm(x[near] - np.roll(x[near], 1, axis=1), axis=2)
        out.append(e.ravel())
    return np.concatenate(out)


def test_mesh_control_refines_near_a_face(project):
    project.new_shape("box", length=100, width=40, height=20)
    project.set_mesh_settings(MeshSettings(size=8.0))
    coarse = project.generate_mesh()
    end = faces_at(project, 0, 0.0)
    mc = project.add_mesh_control(2, end, 2.0)
    assert mc.name == "Mesh control-1" and mc.describe() == "Element size 2 mm on face " + str(end[0])
    assert not project.mesh_is_current                        # a new control asks for a new mesh
    fine = project.generate_mesh()
    assert fine.n_elements > coarse.n_elements
    near = _edge_lengths_near(fine, 0, 0.0, 1e-6)             # triangles on the controlled face
    far = _edge_lengths_near(fine, 0, 100.0, 1e-6)            # and on the opposite end
    assert np.median(near) < 3.0 and np.median(far) > 5.0
    # the background fields are gone afterwards: removing the control gives the coarse mesh back
    project.remove_item(mc)
    assert project.generate_mesh().n_elements == coarse.n_elements


def test_mesh_control_checks_and_edges(project):
    project.new_shape("plate_with_hole", width=100, height=50, radius=10)
    hole = edges_at(project, centre=(50, 25))
    with pytest.raises(ValueError, match="positive"):
        project.make_mesh_control(1, hole, 0.0)
    with pytest.raises(ValueError, match="mesh control can be applied"):
        project.make_mesh_control(2, [1], 1.0)
    project.set_mesh_settings(MeshSettings(size=5.0))
    n0 = project.generate_mesh().n_elements
    project.add_mesh_control(1, hole, 0.8)
    assert project.generate_mesh().n_elements > 2 * n0


def test_mesh_control_follows_split_lines(project):
    project.new_shape("box", length=100, width=40, height=20)
    top = [e.tag for e in top_faces(project)]
    project.add_mesh_control(2, top, 3.0)
    project.add_split_line("plane", 2, top, (50, 0, 0), (1, 0, 0))
    assert len(project.mesh_controls[0].tags) == 2            # both halves of the split face


# ---------------------------------------------------------------------------- undo / redo
def test_undo_redo_items_material_and_settings(project):
    project.new_shape("box", length=100, width=40, height=20)
    assert not project.can_undo and not project.can_redo
    f = project.add_fixture(2, faces_at(project, 0, 0.0))
    project.add_load("force", 2, faces_at(project, 0, 100.0), 500, (0, 0, -1))
    project.set_material(get_material("A36"))
    project.set_material(get_material("A36"))                 # no change: no history entry
    project.set_mesh_settings(MeshSettings(size=6.0))
    assert project.undo_text() == "mesh settings"
    assert project.undo() == "mesh settings" and project.mesh_settings.size is None
    assert project.undo() == "material" and project.material is None
    assert project.undo() == "add Load-1" and not project.loads
    assert project.redo_text() == "add Load-1"
    assert project.redo() == "add Load-1" and project.loads[0].magnitude == 500
    project.replace_item(f, project.make_fixture(2, f.tags, "x", name=f.name))
    assert project.undo_text() == "edit Fixture-1"
    assert not project.can_redo                               # a new change drops the redo list
    project.undo()
    assert project.fixtures == [f]
    while project.can_undo:
        project.undo()
    assert not project.fixtures and not project.loads
    project.add_fixture(2, faces_at(project, 0, 0.0))
    assert project.fixtures[0].name == "Fixture-1"            # names are given out again


def test_undo_across_split_lines_restores_entities(project):
    project.new_shape("box", length=100, width=40, height=20)
    project.add_fixture(2, faces_at(project, 0, 0.0))
    top = [e.tag for e in top_faces(project)]
    load = project.add_load("pressure", 2, top, 1.0)
    project.add_split_line("plane", 2, top, (50, 0, 0), (1, 0, 0))
    halves = project.loads[0].tags
    assert len(halves) == 2
    # a load on one half only, then undo it and the split line
    left = [t for t in halves if project.entities(2) and
            next(e for e in project.entities(2) if e.tag == t).centroid[0] < 50]
    project.add_load("force", 2, left, 100, (0, 0, -1))
    assert project.undo() == "add Load-2"
    assert project.undo() == "add Split-1"
    assert len(project.entities(2)) == 6 and not project.split_lines
    assert project.loads == [load] and len(project.loads[0].tags) == 1
    assert project.redo() == "add Split-1" and len(project.entities(2)) == 7
    assert project.redo() == "add Load-2"
    ld = project.loads[1]
    centre = next(e for e in project.entities(2) if e.tag == ld.tags[0]).centroid
    assert len(ld.tags) == 1 and centre[0] < 50 and abs(centre[2] - 20) < 1e-6
    project.set_material(get_material("A36"))
    project.generate_mesh()
    r = project.solve()
    assert r.reactions.sum(axis=0)[2] == pytest.approx(100 + 100 * 40, rel=1e-8)


# ---------------------------------------------------------------------------- project files
def test_save_and_open_project(project, tmp_path):
    project.new_shape("box", length=100, width=40, height=20)
    project.set_material(get_material("A36"))
    project.add_fixture(2, faces_at(project, 0, 0.0))
    project.add_fixture(2, faces_at(project, 0, 100.0), components="y")
    top = [e.tag for e in top_faces(project)]
    project.add_split_line("circle", 2, top, (50, 20, 20), radius=8)
    patch = min(project.split_entities(project.split_lines[0]),
                key=lambda t: next(e.measure for e in project.entities(2) if e.tag == t))
    project.add_load("pressure", 2, [patch], 2.0)
    project.add_point_load((100, 20, 10), 50, (0, 1, 0))
    project.add_mesh_control(2, [patch], 1.5)
    project.set_mesh_settings(MeshSettings(size=7.0))
    project.set_gravity(True)
    assert project.is_modified
    path = project.save_project(tmp_path / "box")             # extension added
    assert path.name == "box.feaproj" and not project.is_modified
    project.generate_mesh()
    before = project.solve()

    other = Project()
    try:
        other.open(path)
        assert other.project_path == path and not other.is_modified and not other.can_undo
        assert other.name == project.name and other.material == project.material
        assert other.mesh_settings == project.mesh_settings and other.gravity_on
        assert [s.describe() for s in other.split_lines] == [s.describe() for s in project.split_lines]
        assert [f.describe() for f in other.fixtures] == [f.describe() for f in project.fixtures]
        assert [ld.describe() for ld in other.loads] == [ld.describe() for ld in project.loads]
        assert other.mesh_controls == project.mesh_controls
        other.generate_mesh()
        after = other.solve()
        assert np.allclose(after.reactions.sum(axis=0), before.reactions.sum(axis=0), rtol=1e-9, atol=1e-9)
        assert other.add_fixture(2, faces_at(other, 2, 0.0)).name == "Fixture-3"
        assert other.is_modified
    finally:
        other.close()


def test_save_and_open_stl_and_msh_projects(project, tmp_path):
    import gmsh

    project.new_shape("box", length=50, width=20, height=10)
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    project.generate_mesh(MeshSettings(size=5.0, order=1))
    gmsh.write(str(tmp_path / "box.msh"))
    gmsh.option.setNumber("Mesh.SaveAll", 0)
    project.new_shape("box", length=50, width=20, height=10)
    project.display_data()
    gmsh.write(str(tmp_path / "box.stl"))
    for name in ("box.stl", "box.msh"):
        project.open(tmp_path / name)
        end = [e.tag for e in project.entities(2) if abs(e.centroid[0]) < 1e-6]
        project.add_fixture(2, end)
        path = project.save_project(tmp_path / f"{name}.feaproj")
        other = Project()
        try:
            other.open(path)
            assert other.is_mesh_only == project.is_mesh_only
            assert [f.tags for f in other.fixtures] == [f.tags for f in project.fixtures]
        finally:
            other.close()


def _write_domain_only_mesh(path, dim):
    """A quadratic mesh file holding only the elements of one domain physical group."""
    import gmsh

    current = gmsh.model.getCurrent()
    gmsh.model.add("domain_only")
    try:
        if dim == 3:
            gmsh.model.occ.addBox(0, 0, 0, 50, 20, 10)
        else:
            r = gmsh.model.occ.addRectangle(0, 0, 0, 100, 50)
            h = gmsh.model.occ.addDisk(50, 25, 0, 10, 10)
            gmsh.model.occ.cut([(2, r)], [(2, h)])
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(dim, [t for _, t in gmsh.model.getEntities(dim)], name="solid")
        gmsh.option.setNumber("Mesh.MeshSizeMax", 5 if dim == 3 else 4)
        gmsh.model.mesh.generate(dim)
        gmsh.model.mesh.setOrder(2)
        gmsh.write(str(path))
    finally:
        gmsh.option.setNumber("Mesh.MeshSizeMax", 1e22)
        gmsh.model.remove()
        if current:
            gmsh.model.setCurrent(current)


@pytest.mark.parametrize("dim", [3, 2])
def test_mesh_file_with_only_domain_elements(project, tmp_path, dim):
    path = tmp_path / f"only{dim}.msh"
    _write_domain_only_mesh(path, dim)
    project.open(path)
    assert project.model_dim == dim and project.is_mesh_only
    counts = [len(project.entities(d)) for d in range(dim)]
    assert counts == ([8, 12, 6] if dim == 3 else [5, 5])       # box; plate sides + hole
    sides = project.entities(dim - 1)
    if dim == 3:
        assert sorted(round(e.measure, 6) for e in sides) == [200] * 2 + [500] * 2 + [1000] * 2
    else:
        hole = [e for e in sides if np.allclose(e.centroid[:2], (50, 25), atol=1e-6)]
        assert len(hole) == 1 and hole[0].measure == pytest.approx(2 * np.pi * 10, rel=1e-2)   # chords
    data = project.display_data()
    assert len(data.vertices) == counts[0]
    lo, hi = project.bounding_box()
    left = [e.tag for e in sides if abs(e.centroid[0] - lo[0]) < 1e-6]
    right = [e.tag for e in sides if abs(e.centroid[0] - hi[0]) < 1e-6]
    assert len(left) == len(right) == 1
    project.add_fixture(dim - 1, left)
    project.add_load("force", dim - 1, right, 1000, (1, 0, 0))
    project.set_material(get_material("A36"))
    project.generate_mesh()
    res = project.solve()
    assert res.reactions.sum(axis=0)[0] == pytest.approx(-1000, rel=1e-8)
    # the fixture holds the mid-side nodes too: every node on the left end is fixed
    x = project.mesh.nodes[:, 0]
    assert set(project.mesh.group_nodes("fea_fixture_0")) == set(np.flatnonzero(np.abs(x - lo[0]) < 1e-9))


def test_open_rejects_other_files(project, tmp_path):
    bad = tmp_path / "x.feaproj"
    bad.write_text("not a zip")
    with pytest.raises(ValueError, match="not a readable FEA project"):
        project.open(bad)
    with pytest.raises(ValueError, match="no model"):
        project.save_project(tmp_path / "empty.feaproj")


# ---------------------------------------------------------------------------- units, report
def test_us_units_in_descriptions(project):
    from fea.gui import units

    project.new_shape("box", length=254, width=40, height=20)
    ld = project.add_load("force", 2, faces_at(project, 0, 254.0), 4448.2216152605, (0, 0, -1))
    try:
        units.set_system("US")
        assert ld.describe().startswith("Force 1000 lbf -Z")
        assert units.fmt(6.894757293168, "stress") == "1000 psi"
        assert "in²" in project.entities(2)[0].label
        assert units.from_display(1.0, "length") == pytest.approx(25.4)
        assert units.to_display(1.0, "moment") == pytest.approx(1 / 112.98482933)
    finally:
        units.set_system("SI")
    assert ld.describe().startswith("Force 4448.22 N -Z")
    with pytest.raises(ValueError):
        units.set_system("imperial")


def test_report_html(project):
    from fea.gui.report import build_html

    project.new_shape("box", length=100, width=40, height=20)
    project.set_material(get_material("A36"))
    project.add_fixture(2, faces_at(project, 0, 0.0))
    project.add_load("force", 2, faces_at(project, 0, 100.0), 1000, (0, 0, -1))
    page = build_html(project)
    assert "not solved" in page
    project.generate_mesh(MeshSettings(size=8.0))
    project.solve()
    page = build_html(project, image="view.png", image_caption="von Mises")
    for text in ("Structural Steel ASTM A36", "Fixture-1", "Load-1", "Max von Mises stress", "Fixture-1",
                 "Total reactions", "Equilibrium is satisfied", "<img", "factor of safety"):
        assert text in page
    assert "1000" in page.split("Total reactions")[1].split("</tr>")[0]   # Fz of the reactions


def test_stl_units(project, tmp_path):
    import gmsh
    from fea.gui.project import stl_size

    project.new_shape("box", length=50, width=20, height=10)
    project.display_data()
    for binary in (0, 1):
        gmsh.option.setNumber("Mesh.Binary", binary)
        gmsh.write(str(tmp_path / f"box{binary}.stl"))
        assert np.allclose(stl_size(tmp_path / f"box{binary}.stl"), [50, 20, 10])
    gmsh.option.setNumber("Mesh.Binary", 0)
    with pytest.raises(ValueError, match="unknown STL unit"):
        project.open(tmp_path / "box1.stl", stl_unit="ft")
    project.open(tmp_path / "box1.stl", stl_unit="in")
    assert np.allclose(project.bounding_box()[1] - project.bounding_box()[0], [1270, 508, 254])
    volume, _ = project._stl_measures
    assert volume == pytest.approx(10_000 * 25.4 ** 3)
    project.generate_mesh(MeshSettings(size=100, order=1))      # re-merging the STL keeps the scale
    assert np.allclose(project.mesh.nodes.max(axis=0), [1270, 508, 254])
    path = project.save_project(tmp_path / "inch.feaproj")
    other = Project()
    try:
        other.open(path)
        assert other.stl_unit == "in" and np.allclose(other.bounding_box()[1], [1270, 508, 254])
    finally:
        other.close()


# ---------------------------------------------------------------------------- enforced displacement, thermal
def _box_on_symmetry_rollers(project):
    project.new_shape("box", length=100, width=40, height=20)
    for axis in range(3):
        project.add_fixture(2, faces_at(project, axis, 0.0), kind="roller")
    project.set_material(get_material("A36"))


def test_enforced_displacement_pulls_a_bar(project):
    _box_on_symmetry_rollers(project)
    end = faces_at(project, 0, 100.0)
    f = project.add_fixture(2, end, "x", kind="displacement", values={"x": 0.1})
    assert f.components == "x" and f.values == (0.1,) and f.is_moving
    assert f.describe() == "Displacement X = 0.1 mm on face " + str(end[0])
    assert project.has_loading and not project.loads
    assert not [m for lvl, m in project.issues() if m == "No loads"]
    project.generate_mesh(MeshSettings(size=10, order=1))
    r = project.solve()
    E, A = project.material.E, 40 * 20
    np.testing.assert_allclose(r.mesh.nodes[:, 0] * 0.001, r.displacement[:, 0], atol=1e-12)
    np.testing.assert_allclose(r.field("Stress XX"), E * 0.001, rtol=1e-9)
    pulled = r.reactions[r.mesh.group_nodes("fea_fixture_3")].sum(axis=0)
    assert pulled[0] == pytest.approx(E * 0.001 * A, rel=1e-9)       # force needed to pull it 0.1 mm


def test_enforced_displacement_checks(project):
    project.new_shape("rectangle", width=100, height=20)
    left = edges_at(project, x=0.0)
    with pytest.raises(ValueError, match="at least one direction"):
        project.make_fixture(1, left, "", kind="displacement", values=())
    with pytest.raises(ValueError, match="2D model has no z"):
        project.make_fixture(1, left, "z", kind="displacement", values={"z": 1.0})
    with pytest.raises(ValueError, match="give the displacement"):
        project.make_fixture(1, left, "x", kind="displacement")
    f = project.make_fixture(1, left, "xy", kind="displacement", values=(0.0, -0.5))
    assert f.values == (0.0, -0.5) and f.describe().startswith("Displacement X = 0 mm, Y = -0.5 mm")
    held = project.make_fixture(1, left, "xy", kind="displacement", values=(0.0, 0.0))
    assert not held.is_moving


def test_temperature_change_in_a_constrained_bar(project):
    _box_on_symmetry_rollers(project)
    project.add_fixture(2, faces_at(project, 0, 100.0), kind="roller")    # cannot grow in x
    assert not project.has_loading
    project.generate_mesh(MeshSettings(size=10, order=1))
    with pytest.raises(ValueError, match="add a load"):
        project.solve()
    project.set_temperature_change(50.0)
    assert project.has_loading and project.undo_text() == "temperature change"
    r = project.solve()
    m = project.material
    sigma = -m.E * m.alpha * 50.0                                   # = -117 MPa
    np.testing.assert_allclose(r.field("Stress XX"), sigma, rtol=1e-8)
    np.testing.assert_allclose(r.field("Stress YY"), 0.0, atol=1e-8 * abs(sigma))
    # free to grow sideways: y and z expand by alpha dT
    top = np.abs(r.mesh.nodes[:, 2] - 20) < 1e-9
    np.testing.assert_allclose(r.displacement[top, 2], 20 * (1 + m.nu) * m.alpha * 50.0, rtol=1e-8)
    project.undo()
    assert project.delta_T == 0.0


def test_temperature_change_needs_alpha_and_is_saved(project, tmp_path):
    from fea.materials import Material

    _box_on_symmetry_rollers(project)
    project.set_temperature_change(-20.0)
    project.add_fixture(2, faces_at(project, 0, 100.0), "x", kind="displacement", values=(0.05,))
    path = project.save_project(tmp_path / "thermal.feaproj")
    other = Project()
    try:
        other.open(path)
        assert other.delta_T == -20.0
        assert other.material.alpha == project.material.alpha
        assert other.fixtures[-1] == project.fixtures[-1]
    finally:
        other.close()
    project.set_material(Material("no alpha", E=1e5, nu=0.3, yield_strength=100))
    assert any("no thermal expansion" in m for _, m in project.issues())
    project.generate_mesh(MeshSettings(size=20, order=1))
    with pytest.raises(ValueError, match="no thermal expansion"):
        project.solve()
    with pytest.raises(ValueError, match="2000"):
        project.set_temperature_change(5000)


# ---------------------------------------------------------------------------- bearing load
def test_bearing_load_on_a_hole_2d(project):
    project.new_shape("plate_with_hole")                     # 100 x 50, hole r = 10 at (50, 25)
    hole = edges_at(project, centre=(50.0, 25.0))
    with pytest.raises(ValueError, match="round hole"):
        project.make_load("bearing", 1, edges_at(project, x=100.0), 1000, (1, 0, 0))
    ld = project.add_load("bearing", 1, hole, -2000, (-1, 0, 0))     # = 2000 N along +X
    assert ld.magnitude == 2000 and ld.direction == (1.0, 0.0, 0.0)
    assert ld.describe() == f"Bearing load 2000 N +X on hole edge {hole[0]}"
    project.add_fixture(1, edges_at(project, x=100.0))
    project.set_material(get_material("A36"))
    project.thickness = 5.0
    project.generate_mesh(MeshSettings(size=3))
    lc = project.build_load_case()
    f = lc.nodal_forces()
    np.testing.assert_allclose(f.sum(axis=0), [2000.0, 0.0], atol=1e-8)
    x = lc.mesh.nodes
    loaded = np.abs(f).sum(axis=1) > 1e-9
    assert np.all(x[loaded, 0] >= 50 - 3.0)                  # only the half facing +X (and elements reaching past 90°)
    assert np.all(f[loaded, 0] >= -1e-3 * 2000)              # (quadratic consistent loads: tiny negatives)
    # cos distribution: the largest nodal force is next to the hole's +X point
    peak = np.argmax(np.linalg.norm(f, axis=1))
    assert np.linalg.norm(x[peak, :2] - [60.0, 25.0]) < 3.0     # (within one element)
    r = project.solve()
    np.testing.assert_allclose(r.reactions.sum(axis=0), [-2000.0, 0.0], atol=1e-6)


def test_bearing_load_3d_direction_across_the_axis(project, tmp_path):
    import gmsh

    project.new_shape("box", length=60, width=40, height=10)
    gmsh.model.occ.cut([(3, 1)], [(3, gmsh.model.occ.addCylinder(30, 20, -1, 0, 0, 12, 6))])
    gmsh.model.occ.synchronize()
    path = tmp_path / "plate_hole.brep"
    gmsh.write(str(path))
    project.open(path)
    hole = [e.tag for e in project.entities(2)
            if np.allclose(e.centroid[:2], (30, 20), atol=1e-3) and abs(e.measure - 2 * np.pi * 6 * 10) < 1]
    assert hole
    with pytest.raises(ValueError, match="not be along"):
        project.make_load("bearing", 2, hole, 500, (0, 0, 1))
    ld = project.add_load("bearing", 2, hole, 500, (0, 1, 1))          # the axial part is dropped
    np.testing.assert_allclose(ld.direction, (0, 1, 0), atol=1e-6)
    project.add_fixture(2, faces_at(project, 1, 40.0))
    project.set_material(get_material("6061"))
    project.generate_mesh(MeshSettings(size=4))
    f = project.build_load_case().nodal_forces()
    np.testing.assert_allclose(f.sum(axis=0)[1], 500.0, rtol=1e-12)
    np.testing.assert_allclose(f.sum(axis=0), [0.0, 500.0, 0.0], atol=1e-4 * 500)   # mesh asymmetry


# ---------------------------------------------------------------------------- mesh and results in projects
def test_save_mesh_and_results_in_project(project, tmp_path):
    import zipfile

    project.new_shape("plate_with_hole")
    top = edges_at(project, y=50.0)
    project.add_split_line("plane", 1, top, (30, 0, 0), (1, 0, 0))     # renumbers the corner points
    project.add_fixture(1, edges_at(project, x=0.0))
    project.add_load("force", 1, edges_at(project, x=100.0), 100, (1, 0, 0))
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=2.5))
    r1 = project.solve()
    plain = project.save_project(tmp_path / "plain.feaproj")
    full = project.save_project(tmp_path / "full.feaproj", include_results=True)
    assert "mesh.npz" not in zipfile.ZipFile(plain).namelist()
    assert "mesh.npz" in zipfile.ZipFile(full).namelist()
    other = Project()
    try:
        other.open(plain)
        assert other.mesh is None and not other.result_is_current
        other.open(full)
        assert other.geometry_note == "" and other.mesh_is_current and other.result_is_current
        assert not other.is_modified and not other.can_undo
        np.testing.assert_array_equal(other.mesh.nodes, r1.mesh.nodes)
        np.testing.assert_allclose(other.result.displacement, r1.displacement, atol=1e-14)
        # every edge got its own nodes back: the fixture holds the same nodes
        assert set(other.mesh.group_nodes("fea_fixture_0")) == set(r1.mesh.group_nodes("fea_fixture_0"))
        assert [len(other._gmsh.model.getEntities(d)) for d in range(3)] == [6, 6, 1]
    finally:
        other.close()


def test_save_mesh_of_a_3d_part_and_a_mesh_file(project, tmp_path):
    import gmsh

    project.new_shape("box", length=60, width=20, height=10)
    project.add_fixture(2, faces_at(project, 0, 0.0))
    project.add_load("force", 2, faces_at(project, 0, 60.0), 500, (0, 0, -1))
    project.set_material(get_material("6061"))
    project.add_mesh_control(2, faces_at(project, 0, 0.0), 1.5)
    project.generate_mesh(MeshSettings(size=5))
    r1 = project.solve()
    path = project.save_project(tmp_path / "box.feaproj", include_results=True)
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    gmsh.write(str(tmp_path / "box.msh"))
    gmsh.option.setNumber("Mesh.SaveAll", 0)
    other = Project()
    try:
        other.open(path)
        assert other.result_is_current and other.mesh.n_nodes == r1.mesh.n_nodes
        np.testing.assert_allclose(other.result.displacement, r1.displacement, atol=1e-13)
        other.open(tmp_path / "box.msh")                          # a mesh-file model: meshed again
        other.add_fixture(2, faces_at(other, 0, 0.0))
        other.add_load("force", 2, faces_at(other, 0, 60.0), 500, (0, 0, -1))
        other.set_material(get_material("6061"))
        other.generate_mesh()
        other.solve()
        p2 = other.save_project(tmp_path / "msh.feaproj", include_results=True)
        other.open(p2)
        assert other.result_is_current
        np.testing.assert_allclose(other.result.displacement, r1.displacement, atol=1e-13)
    finally:
        other.close()


def test_saved_mesh_that_does_not_fit_is_dropped(project, tmp_path):
    import io
    import zipfile

    project.new_shape("rectangle", width=100, height=20)
    project.add_fixture(1, edges_at(project, x=0.0))
    project.add_load("force", 1, edges_at(project, x=100.0), 100, (1, 0, 0))
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=5))
    project.solve()
    path = project.save_project(tmp_path / "a.feaproj", include_results=True)
    with zipfile.ZipFile(path) as z:
        members = {n: z.read(n) for n in z.namelist()}
    with np.load(io.BytesIO(members["mesh.npz"])) as a:
        arrays = {k: a[k] for k in a.files}
    for k in arrays:
        if k.startswith("x"):
            arrays[k] = arrays[k] + 500.0                    # nodes nowhere near the part
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    members["mesh.npz"] = buf.getvalue()
    bad = tmp_path / "bad.feaproj"
    with zipfile.ZipFile(bad, "w") as z:
        for n, data in members.items():
            z.writestr(n, data)
    other = Project()
    try:
        other.open(bad)
        assert "did not fit" in other.geometry_note
        assert other.mesh is None and len(other.fixtures) == 1
        assert len(other.display_data().faces)                    # the preview is back
    finally:
        other.close()


def test_load_units(project, tmp_path):
    """A load can be typed in kN, ksi, N·m, ...: it is stored in N / MPa / N·mm and shown in its unit."""
    from fea.gui import units

    assert units.unit_choices("force")[0] == "N" and "kip" in units.unit_choices("force")
    assert units.from_unit(2, "force", "kN") == 2000
    assert units.from_unit(1, "stress", "ksi") == pytest.approx(6.894757293168)
    assert units.from_unit(1, "moment", "lbf·ft") == pytest.approx(1355.8179483, rel=1e-9)
    assert units.to_unit(1000, "force", None) == 1000            # None: the SI / US unit
    units.set_system("US")
    try:
        assert units.unit_choices("stress")[0] == "psi"
        assert units.to_unit(4.4482216152605, "force", None) == pytest.approx(1.0)
    finally:
        units.set_system("SI")

    project.new_shape("box", length=100, width=40, height=20)
    end = faces_at(project, 0, 100.0)
    ld = project.add_load("force", 2, end, units.from_unit(8, "force", "kN"), (0, 0, -1), display_unit="kN")
    assert ld.magnitude == 8000 and ld.describe().startswith("Force 8 kN -Z")
    p = project.add_load("pressure", 2, faces_at(project, 2, 20.0), units.from_unit(0.5, "stress", "ksi"),
                         display_unit="ksi")
    assert p.magnitude == pytest.approx(3.4473786) and "0.5 ksi" in p.describe()
    units.set_system("US")                     # a chosen unit stays when the system changes
    try:
        assert "8 kN" in ld.describe()
    finally:
        units.set_system("SI")
    with pytest.raises(ValueError, match="not a unit of force"):
        project.make_load("force", 2, end, 1.0, (0, 0, -1), display_unit="ksi")

    path = project.save_project(tmp_path / "units")
    other = Project()
    try:
        other.open(path)
        assert [x.display_unit for x in other.loads] == ["kN", "ksi"]
        assert [x.describe() for x in other.loads] == [x.describe() for x in project.loads]
        assert other.loads[0].magnitude == 8000
    finally:
        other.close()
