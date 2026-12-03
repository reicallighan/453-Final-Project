"""load_mesh / mesh_geometry: .geo, STEP, every readable mesh format, error handling."""

from __future__ import annotations

import gmsh
import numpy as np
import pytest

from fea.mesh.gmsh_io import (
    GEOMETRY_FILE_EXTENSIONS,
    MESH_FILE_EXTENSIONS,
    load_mesh,
    mesh_geometry,
)
from fea.mesh.mesh import Mesh
from fea.mesh.session import GmshError, gmsh_session

MESH2_REFINE = "Mesh 2;\nRefineMesh;\n"


def _raw_domain_count(path, dim=2):
    """Number of dim-D elements Gmsh itself produces when merging `path` (no generate)."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.merge(str(path))
        return sum(len(t) for t in gmsh.model.mesh.getElements(dim)[1])
    finally:
        gmsh.finalize()


def test_extension_constants():
    assert MESH_FILE_EXTENSIONS == (".msh", ".unv", ".bdf", ".nas", ".vtk", ".mesh", ".med", ".stl")
    assert GEOMETRY_FILE_EXTENSIONS == (".geo", ".step", ".stp", ".iges", ".igs", ".brep", ".xao")


# ------------------------------------------------------------------ .geo
def test_geo_without_mesh_command_is_meshed(square_geo, geom):
    p = square_geo(lc=0.2)
    m = load_mesh(p)
    assert isinstance(m, Mesh)
    assert m.dim == 2 and m.n_elements > 10
    assert "tri3" in m.element_types and "line2" in m.element_types
    assert geom.domain_measure(m) == pytest.approx(1.0, rel=1e-12)
    assert m.group_names() == ["bottom", "right", "top", "left", "domain"]
    left = m.group_nodes("left")
    np.testing.assert_allclose(m.nodes[left, 0], 0.0, atol=1e-12)
    np.testing.assert_array_equal(left, np.flatnonzero(np.abs(m.nodes[:, 0]) < 1e-12))
    assert m.source == str(p.resolve())
    assert m.check().ok
    assert not gmsh.isInitialized()


def test_geo_with_mesh_command_is_not_remeshed(square_geo):
    p = square_geo(lc=0.25, extra=MESH2_REFINE)
    raw = _raw_domain_count(p)
    plain = load_mesh(square_geo(lc=0.25, name="plain.geo")).n_elements
    assert raw == 4 * plain, "sanity: RefineMesh splits each triangle in 4"
    m = load_mesh(p)
    assert m.n_elements == raw


def test_generate_true_remeshes(square_geo):
    p = square_geo(lc=0.25, extra=MESH2_REFINE)
    raw = _raw_domain_count(p)
    m = load_mesh(p, generate=True)
    assert m.n_elements < raw, "generate=True must clear the file's (refined) mesh and re-mesh"
    finer = load_mesh(p, generate=True, mesh_size=0.05)
    assert finer.n_elements > 4 * m.n_elements


def test_mesh_geometry_forces_generation(square_geo):
    p = square_geo(lc=0.25, extra=MESH2_REFINE)
    assert mesh_geometry(p).n_elements < _raw_domain_count(p)


def test_mesh_size_controls_density(square_geo):
    p = square_geo(lc=0.5)
    coarse = load_mesh(p)
    fine = load_mesh(p, mesh_size=0.05)
    assert fine.n_elements > 10 * coarse.n_elements
    h = fine.nodes[fine.block("line2").connectivity]
    edge = np.linalg.norm(h[:, 1] - h[:, 0], axis=1)
    assert edge.max() <= 0.05 * 1.2


def test_mesh_size_ignored_warning_when_file_has_mesh(square_geo):
    p = square_geo(lc=0.25, extra="Mesh 2;\n")
    with pytest.warns(Warning):
        load_mesh(p, mesh_size=0.1)


def test_generate_false_without_mesh_raises(square_geo):
    with pytest.raises(ValueError):
        load_mesh(square_geo(), generate=False)


def test_empty_geo_raises_valueerror(write_geo):
    with pytest.raises(ValueError):
        load_mesh(write_geo("// nothing here\n", name="empty.geo"))
    assert not gmsh.isInitialized()


@pytest.mark.parametrize("dim,expected_dim,types", [(1, 1, {"line2"}), (2, 2, {"tri3"})])
def test_dim_argument(square_geo, dim, expected_dim, types):
    m = load_mesh(square_geo(lc=0.3), dim=dim)
    assert m.dim == expected_dim
    assert {b.name for b in m.domain_blocks()} == types


@pytest.mark.parametrize("order,domain,boundary", [(2, "tri6", "line3"), (3, "tri10", "line4")])
def test_order(square_geo, geom, order, domain, boundary):
    m = load_mesh(square_geo(lc=0.3), order=order)
    assert [b.name for b in m.domain_blocks()] == [domain]
    assert boundary in m.element_types
    assert m.block(domain).order == order
    assert geom.domain_measure(m) == pytest.approx(1.0, rel=1e-12)
    if domain == "tri6":
        x = m.nodes[m.block("tri6").connectivity]
        for k in range(3):
            np.testing.assert_allclose(x[:, 3 + k], 0.5 * (x[:, k] + x[:, (k + 1) % 3]), atol=1e-12)
    assert m.check().ok


def test_order_same_as_current_is_noop(square_geo):
    m = load_mesh(square_geo(lc=0.3), order=1)
    assert {"line2", "tri3"} <= set(m.element_types)
    assert "tri6" not in m.element_types and "line3" not in m.element_types


def test_options_passthrough(square_geo, geom):
    m = load_mesh(square_geo(lc=0.2), options={"Mesh.RecombineAll": 1, "Mesh.Algorithm": 8})
    assert [b.name for b in m.domain_blocks()] == ["quad4"]
    assert geom.domain_measure(m) == pytest.approx(1.0, rel=1e-12)


def test_options_combined_with_order(square_geo):
    m = load_mesh(square_geo(lc=0.3), order=2, options={"Mesh.RecombineAll": 1, "Mesh.SecondOrderIncomplete": 1})
    assert [b.name for b in m.domain_blocks()] == ["quad8"]


def test_unknown_option_raises_gmsh_error_then_recovers(square_geo):
    p = square_geo()
    with pytest.raises(GmshError) as exc:
        load_mesh(p, options={"Mesh.NotARealOption": 3})
    assert "Mesh.NotARealOption" in str(exc.value)
    assert not gmsh.isInitialized()
    assert load_mesh(p).n_elements > 0


# ------------------------------------------------------------------ STEP / CAD
def test_step_box_meshed_with_size(write_cad, geom, cfg):
    p = write_cad("box.step", kind="box")
    coarse = load_mesh(p, mesh_size=0.5)
    fine = load_mesh(p, mesh_size=0.2)
    assert coarse.dim == 3 and fine.dim == 3
    assert fine.n_elements > coarse.n_elements
    for m in (coarse, fine):
        assert geom.domain_measure(m) == pytest.approx(np.prod(cfg.BOX_DIMS), rel=1e-9)
        assert np.all(m.signed_measures("tet4") > 0)
        lo, hi = m.bounding_box
        np.testing.assert_allclose(lo, [0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(hi, cfg.BOX_DIMS, atol=1e-6)


def test_step_rectangle_is_2d(write_cad, geom, cfg):
    m = load_mesh(write_cad("rect.step", kind="rectangle"), mesh_size=0.25)
    assert m.dim == 2 and m.is_planar
    assert geom.domain_measure(m) == pytest.approx(cfg.RECT_L * cfg.RECT_H, rel=1e-9)
    assert any("no physical groups" in w for w in m.check().warnings)


def test_step_string_option_target_unit(write_cad, cfg):
    p = write_cad("box_mm.step", kind="box")
    # no mesh_size: Gmsh's default sizing is relative to the model, so this cannot explode into a
    # huge mesh (and hang) if the unit option were applied incorrectly
    m = load_mesh(p, options={"Geometry.OCCTargetUnit": "M"})
    lo, hi = m.bounding_box
    np.testing.assert_allclose(hi - lo, np.array(cfg.BOX_DIMS) * 1e-3, rtol=1e-4)


def test_step_target_unit_does_not_leak(write_cad, cfg):
    """OpenCASCADE keeps the STEP unit in process-global state that survives gmsh.finalize();
    a load with 'M' must not turn later default (mm) imports or raw-Gmsh STEP exports into metres."""
    p = write_cad("box_leak.step", kind="box")
    load_mesh(p, options={"Geometry.OCCTargetUnit": "M"})
    lo, hi = load_mesh(p).bounding_box
    np.testing.assert_allclose(hi - lo, cfg.BOX_DIMS, rtol=1e-4)
    p2 = write_cad("box_after.step", kind="box")  # raw gmsh export after the 'M' import
    lo, hi = load_mesh(p2).bounding_box
    np.testing.assert_allclose(hi - lo, cfg.BOX_DIMS, rtol=1e-4)


def test_step_surface_mesh_only_is_shell(write_cad):
    m = load_mesh(write_cad("box2.step", kind="box"), mesh_size=0.5, dim=2)
    assert m.dim == 2
    assert not m.is_planar
    assert m.fix_orientation() == 0
    assert any("not in an x-y plane" in w for w in m.check().warnings)
    with pytest.raises(ValueError):
        m.signed_measures("tri3")
    assert m.coordinates().shape[1] == 3


# ------------------------------------------------------------------ save_msh
def test_save_msh_round_trip(square_geo, tmp_path, geom):
    out = tmp_path / "saved" / "square.msh"
    out.parent.mkdir()
    m = load_mesh(square_geo(lc=0.2), save_msh=out)
    assert out.is_file()
    assert out.read_text().splitlines()[:2] == ["$MeshFormat", "4.1 0 8"]
    r = load_mesh(out)
    np.testing.assert_array_equal(geom.sorted_rows(r.nodes), geom.sorted_rows(m.nodes))
    assert r.n_elements == m.n_elements
    assert len(r.block("line2")) == len(m.block("line2"))  # every boundary curve is in a group
    assert r.group_names() == m.group_names()
    for name in m.group_names():
        np.testing.assert_array_equal(geom.sorted_rows(r.nodes[r.group_nodes(name)]),
                                      geom.sorted_rows(m.nodes[m.group_nodes(name)]))
    np.testing.assert_array_equal(r.node_tags, m.node_tags)


def test_save_msh_with_order(square_geo, tmp_path):
    out = tmp_path / "o2.msh"
    load_mesh(square_geo(lc=0.3), order=2, save_msh=str(out))
    assert "tri6" in load_mesh(out).element_types


# ------------------------------------------------------------------ formats
FORMATS = [
    ("m22.msh", 2.2, False),
    ("m41.msh", 4.1, False),
    ("b22.msh", 2.2, True),
    ("b41.msh", 4.1, True),
    ("mesh.vtk", 4.1, False),
    ("mesh.unv", 4.1, False),
    ("mesh.bdf", 4.1, False),
    ("mesh.med", 4.1, False),
    ("mesh.mesh", 4.1, False),
]


@pytest.mark.parametrize("name,version,binary", FORMATS, ids=[f[0] for f in FORMATS])
def test_formats_same_nodes_and_elements(name, version, binary, write_model, geom):
    p, snap = write_model(name, msh_version=version, binary=binary, groups=False, size=0.3)
    m = load_mesh(p)
    assert m.dim == 2
    assert m.n_elements == len(snap.elements[2][0])
    assert [b.name for b in m.domain_blocks()] == ["tri3"]
    used = np.unique(m.block("tri3").connectivity)
    # Nastran small-field cards carry only ~6-8 significant digits
    atol = 5e-6 if name.endswith(".bdf") else 1e-9
    geom.assert_same_points(m.nodes[used], snap.coords, atol)
    assert m.n_nodes == len(snap.node_tags)
    assert np.all(m.signed_measures("tri3") > 0)


@pytest.mark.parametrize("name,version,binary", FORMATS[:4], ids=[f[0] for f in FORMATS[:4]])
def test_msh_formats_preserve_physical_groups(name, version, binary, write_model):
    p, snap = write_model(name, msh_version=version, binary=binary, groups=True, size=0.3)
    m = load_mesh(p)
    want = sorted((d, t, g.name, len(g.nodes)) for (d, t), g in snap.groups.items())
    got = [(g.dim, g.tag, g.name, len(g.node_indices)) for g in m.physical_groups]
    assert got == want
    assert m.group_names() == ["left", "right", "bottom", "top", "domain"]
    np.testing.assert_allclose(m.nodes[m.group_nodes("right"), 0], 2.0, atol=1e-12)
    r = m.check()
    assert r.ok
    assert not any("no elements of dimension 1" in w for w in r.warnings)


@pytest.mark.parametrize("ext", [".msh", ".vtk"])
def test_3d_mesh_file(ext, write_model, geom, cfg):
    p, snap = write_model("box" + ext, kind="box", groups=False, size=0.3)
    m = load_mesh(p)
    assert m.dim == 3
    assert m.n_elements == len(snap.elements[4][0])
    assert geom.domain_measure(m) == pytest.approx(np.prod(cfg.BOX_DIMS), rel=1e-9)


def test_save_all_zero_file_without_boundary_elements_warns(tmp_path, gmsh_raw, models):
    models.rectangle(size=0.3, groups=False)
    gmsh.model.addPhysicalGroup(2, [1], name="plate")
    p = tmp_path / "only_surface.msh"
    gmsh.write(str(p))  # Mesh.SaveAll=0: only elements of physical groups are saved
    gmsh.finalize()
    m = load_mesh(p)
    assert m.element_types == ["tri3"]
    warnings = m.check().warnings
    assert any("no elements of dimension 1" in w for w in warnings)
    assert m.group_names() == ["plate"]


# ------------------------------------------------------------------ errors / robustness
def test_missing_file_raises_before_touching_gmsh(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mesh(tmp_path / "nope.msh")
    assert not gmsh.isInitialized()


@pytest.mark.parametrize("outer_session", [False, True], ids=["fresh", "outer-session"])
def test_missing_file_then_good_load_works(outer_session, tmp_path, square_geo, cfg):
    """Busy-lock regression: after a failed load the next load must still read the file."""
    good = square_geo(lc=0.3)
    mesh_file = cfg.DATA_DIR / "mixed_2d_v22.msh"

    def run():
        with pytest.raises(FileNotFoundError):
            load_mesh(tmp_path / "missing.geo")
        a = load_mesh(good)
        b = load_mesh(mesh_file)
        return a, b

    if outer_session:
        with gmsh_session():
            a, b = run()
            assert gmsh.isInitialized()
    else:
        a, b = run()
    assert a.n_elements > 0
    assert b.node_tags.tolist() == [3, 8, 17, 42, 55, 100]


@pytest.mark.parametrize("outer_session", [False, True], ids=["fresh", "outer-session"])
def test_syntax_error_geo_raises_gmsh_error_then_good_load_works(outer_session, write_geo, square_geo, cfg):
    bad = write_geo(cfg.BAD_GEO_TEXT, name="broken model.geo")
    good = square_geo(lc=0.3)

    def run():
        with pytest.raises(GmshError) as exc:
            load_mesh(bad)
        assert "broken model.geo" in str(exc.value)
        assert isinstance(exc.value, RuntimeError)
        m1 = load_mesh(good)
        m2 = load_mesh(cfg.DATA_DIR / "mixed_2d_v41.msh")
        return m1, m2

    if outer_session:
        with gmsh_session():
            m1, m2 = run()
    else:
        m1, m2 = run()
    assert m1.n_elements > 0
    assert m2.n_elements == 3
    assert not gmsh.isInitialized()


def test_corrupt_msh_raises_gmsh_error_then_recovers(write_geo, cfg):
    bad = write_geo("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$Nodes\n1 2 3\nnot numbers\n", name="bad.msh")
    with pytest.raises((GmshError, ValueError)):
        load_mesh(bad)
    assert load_mesh(cfg.DATA_DIR / "mixed_2d_v22.msh").n_elements == 3


def test_path_with_spaces(square_geo, write_model, geom):
    p = square_geo(lc=0.3, name="my square model.geo", subdir="folder with spaces/another dir")
    m = load_mesh(p)
    assert m.n_elements > 0
    assert "folder with spaces" in m.source
    q, _ = write_model("mesh file.msh", subdir="out dir with spaces", size=0.4)
    assert load_mesh(q).n_elements > 0
    assert load_mesh(str(q)).n_elements > 0


def test_accepts_str_and_pathlike(square_geo):
    p = square_geo(lc=0.4)
    assert load_mesh(str(p)).n_elements == load_mesh(p).n_elements


@pytest.mark.parametrize("ext", [".inp", ".key", ".su2"])
def test_unsupported_formats_raise_valueerror(ext, write_geo):
    p = write_geo("*NODE\n1, 0.0, 0.0, 0.0\n", name="model" + ext)
    with pytest.raises(ValueError):
        load_mesh(p)
    assert not gmsh.isInitialized()


def test_inp_error_message_explains(write_geo):
    p = write_geo("*NODE\n1, 0.0, 0.0, 0.0\n", name="abaqus.inp")
    with pytest.raises(ValueError) as exc:
        load_mesh(p)
    assert "inp" in str(exc.value).lower()


def test_missing_unsupported_file_is_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mesh(tmp_path / "missing.inp")


def test_quiet_by_default(square_geo, capfd):
    load_mesh(square_geo(lc=0.3))
    out, err = capfd.readouterr()
    assert "Info    :" not in out + err


def test_inside_outer_session_keeps_it_open(square_geo):
    with gmsh_session():
        m = load_mesh(square_geo(lc=0.3))
        assert gmsh.isInitialized()
    assert m.n_elements > 0
    assert not gmsh.isInitialized()


def test_default_fix_and_prune_flags(square_geo, cfg):
    p = square_geo(lc=0.3, cw=True)
    assert np.all(load_mesh(p).signed_measures("tri3") > 0)
    assert np.all(load_mesh(p, fix_orientation=False).signed_measures("tri3") < 0)
