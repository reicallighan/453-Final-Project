"""from_gmsh_model / write_msh on meshes generated in-memory with the raw Gmsh API."""

from __future__ import annotations

import gmsh
import numpy as np
import pytest

from fea.mesh.gmsh_io import from_gmsh_model, load_mesh, write_msh
from fea.mesh.mesh import Mesh


def _compare_with_snapshot(mesh, snap):
    """Counts, tags and connectivity of `mesh` must match the raw Gmsh snapshot exactly."""
    assert mesh.n_nodes == len(snap.node_tags)
    np.testing.assert_array_equal(mesh.node_tags, np.sort(snap.node_tags))
    order = np.argsort(snap.node_tags)
    np.testing.assert_array_equal(mesh.nodes, snap.coords[order])
    assert sorted(b.etype.gmsh_id for b in mesh.blocks) == sorted(snap.elements)
    for gid, (etags, ntags) in snap.elements.items():
        b = mesh.block(gid)
        assert len(b) == len(etags)
        assert sorted(b.element_tags.tolist()) == sorted(etags.tolist())
        got = dict(zip(b.element_tags.tolist(), map(tuple, mesh.node_tags[b.connectivity].tolist())))
        want = dict(zip(etags.tolist(), map(tuple, ntags.tolist())))
        assert got == want


def test_requires_initialized_gmsh():
    assert not gmsh.isInitialized()
    with pytest.raises(RuntimeError) as exc:
        from_gmsh_model()
    assert "gmsh_session" in str(exc.value)


def test_rectangle_matches_raw_gmsh(gmsh_raw, models, snapshot, geom, cfg):
    models.rectangle(size=0.2)
    snap = snapshot()
    m = from_gmsh_model(fix_orientation=False, prune_unused_nodes=False, source="api")
    assert isinstance(m, Mesh)
    assert m.source == "api"
    _compare_with_snapshot(m, snap)
    assert m.dim == 2
    assert m.element_types == ["point1", "line2", "tri3"]
    assert m.n_elements == len(snap.elements[2][0])
    assert geom.domain_measure(m) == pytest.approx(cfg.RECT_L * cfg.RECT_H, rel=1e-12)
    # default arguments give the same result (OCC rectangles are counter-clockwise, all nodes used)
    m2 = from_gmsh_model()
    _compare_with_snapshot(m2, snap)
    assert m2.source is None
    assert gmsh.isInitialized()


def test_does_not_modify_gmsh_model(gmsh_raw, write_geo, cfg, snapshot):
    gmsh.merge(str(write_geo(cfg.square_geo_text(cw=True, lc=0.3))))
    gmsh.model.mesh.generate(2)
    before = snapshot()
    m = from_gmsh_model()  # flips every triangle in its own arrays
    assert np.all(m.signed_measures("tri3") > 0)
    after = snapshot()
    np.testing.assert_array_equal(before.node_tags, after.node_tags)
    for gid in before.elements:
        np.testing.assert_array_equal(before.elements[gid][1], after.elements[gid][1])


def test_physical_groups_geometric(gmsh_raw, models, snapshot, cfg):
    models.rectangle(size=0.15)
    snap = snapshot()
    m = from_gmsh_model()
    assert m.group_names() == ["left", "right", "bottom", "top", "domain"]
    tol = 1e-9
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    for name, on_side in [("left", np.abs(x) < tol), ("right", np.abs(x - cfg.RECT_L) < tol),
                          ("bottom", np.abs(y) < tol), ("top", np.abs(y - cfg.RECT_H) < tol)]:
        idx = m.group_nodes(name)
        assert len(idx) > 2
        assert np.all(on_side[idx]), f"{name}: node off the side"
        np.testing.assert_array_equal(idx, np.flatnonzero(on_side), err_msg=f"{name}: missing side nodes")
        g = m.group(name)
        want = snap.groups[(g.dim, g.tag)]
        assert g.name == want.name
        assert sorted(g.entity_tags.tolist()) == want.entities
        np.testing.assert_array_equal(m.node_tags[g.node_indices], want.nodes)
        # its elements lie on the side too
        for b in m.group_elements(name):
            assert np.all(on_side[b.connectivity])
    np.testing.assert_array_equal(m.group_nodes("domain"), np.arange(m.n_nodes))


def test_unnamed_group_label(gmsh_raw, models):
    models.rectangle(size=0.5, groups=False)
    gmsh.model.addPhysicalGroup(1, models.in_box(0, 0, 0, 0, 1, 0, 1), tag=5)
    m = from_gmsh_model()
    g = m.group(5)
    assert g.name == "" and g.label == "1D:5"
    assert m.group_names() == ["1D:5"]


def test_group_without_mesh_has_empty_nodes(gmsh_raw, models):
    models.rectangle(mesh=False)
    gmsh.model.mesh.generate(1)  # curves only: the 2D 'domain' group has no elements/nodes of its own
    m = from_gmsh_model()
    assert m.dim == 1
    assert len(m.group_nodes("left")) >= 2
    assert m.group_elements("domain") == []


@pytest.mark.parametrize("kw,domain,boundary", [
    (dict(order=1), "tri3", "line2"),
    (dict(order=2), "tri6", "line3"),
    (dict(order=3), "tri10", "line4"),
    (dict(order=1, recombine=True), "quad4", "line2"),
    (dict(order=2, recombine=True, incomplete=True), "quad8", "line3"),
    (dict(order=2, recombine=True), "quad9", "line3"),
])
def test_2d_element_kinds(kw, domain, boundary, gmsh_raw, models, snapshot, geom, cfg):
    models.rectangle(size=0.3, **kw)
    snap = snapshot()
    m = from_gmsh_model(fix_orientation=False, prune_unused_nodes=False)
    _compare_with_snapshot(m, snap)
    assert [b.name for b in m.domain_blocks()] == [domain]
    assert boundary in m.element_types
    assert geom.domain_measure(m) == pytest.approx(cfg.RECT_L * cfg.RECT_H, rel=1e-12)
    assert np.all(m.signed_measures(domain) > 0)
    b = m.block(domain)
    assert b.order == kw["order"]
    if domain in ("tri6", "quad8", "quad9"):
        x = m.nodes[b.connectivity]
        nc = b.etype.num_corner_nodes
        for k in range(nc):  # straight edges: mid-side node k+nc between corners k and k+1
            np.testing.assert_allclose(x[:, nc + k], 0.5 * (x[:, k] + x[:, (k + 1) % nc]), atol=1e-12)


@pytest.mark.parametrize("kw,domain", [
    (dict(order=1), "tet4"),
    (dict(order=2), "tet10"),
    (dict(order=1, hexa=True), "hex8"),
    (dict(order=2, hexa=True, incomplete=True), "hex20"),
    (dict(order=2, hexa=True), "hex27"),
])
def test_3d_element_kinds(kw, domain, gmsh_raw, models, snapshot, geom, cfg):
    models.box(size=0.25, **kw)
    snap = snapshot()
    m = from_gmsh_model(fix_orientation=False, prune_unused_nodes=False)
    _compare_with_snapshot(m, snap)
    assert m.dim == 3
    assert [b.name for b in m.domain_blocks()] == [domain]
    assert m.n_elements == len(m.block(domain))
    vol = geom.solid_volume(m, m.block(domain))
    assert np.all(vol > 0), "Gmsh 3D elements come out positively oriented"
    assert np.all(m.signed_measures(domain) > 0)
    assert float(vol.sum()) == pytest.approx(np.prod(cfg.BOX_DIMS), rel=1e-12)
    if domain == "tet4":
        assert float(m.signed_measures("tet4").sum()) == pytest.approx(np.prod(cfg.BOX_DIMS), rel=1e-12)
    assert m.fix_orientation() == 0
    assert not m.is_planar
    assert m.coordinates().shape == (m.n_nodes, 3)
    a = cfg.BOX_DIMS[0]
    for name, xval in (("fixed", 0.0), ("load", a)):
        idx = m.group_nodes(name)
        on = np.abs(m.nodes[:, 0] - xval) < 1e-9
        np.testing.assert_array_equal(idx, np.flatnonzero(on))


def test_prune_unused_nodes_in_memory(gmsh_raw, models):
    models.rectangle(size=0.5)
    n_raw = len(gmsh.model.mesh.getNodes()[0])
    ent = gmsh.model.addDiscreteEntity(0)
    gmsh.model.mesh.addNodes(0, ent, [int(gmsh.model.mesh.getMaxNodeTag()) + 10], [9.0, 9.0, 0.0])
    kept = from_gmsh_model(prune_unused_nodes=False)
    assert kept.n_nodes == n_raw + 1
    assert kept.check().unused_nodes == 1
    pruned = from_gmsh_model()
    assert pruned.n_nodes == n_raw
    assert pruned.check().unused_nodes == 0


def test_works_inside_fea_session(models, snapshot):
    from fea.mesh.session import gmsh_session

    with gmsh_session():
        models.rectangle(size=0.4)
        snap = snapshot()
        m = from_gmsh_model()
    _compare_with_snapshot(m, snap)
    assert not gmsh.isInitialized()


# ------------------------------------------------------------------ write_msh
def _header(path):
    with open(path, "rb") as fh:
        lines = fh.read(64).split(b"\n")
    assert lines[0].strip() == b"$MeshFormat"
    return lines[1].decode("ascii").split()


@pytest.mark.parametrize("version,binary,header", [
    (4.1, False, ["4.1", "0", "8"]),
    (4.1, True, ["4.1", "1", "8"]),
    (2.2, False, ["2.2", "0", "8"]),
    (2.2, True, ["2.2", "1", "8"]),
])
def test_write_msh_versions_and_restore_options(version, binary, header, gmsh_raw, models, tmp_path, geom):
    models.rectangle(size=0.3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)
    gmsh.option.setNumber("Mesh.SaveAll", 0)
    ref = from_gmsh_model()
    out = write_msh(tmp_path / "w.msh", version=version, binary=binary)
    assert out == tmp_path / "w.msh"
    assert out.is_file()
    assert _header(out) == header
    assert gmsh.option.getNumber("Mesh.MshFileVersion") == 4.1
    assert gmsh.option.getNumber("Mesh.Binary") == 0
    assert gmsh.option.getNumber("Mesh.SaveAll") == 0
    gmsh.finalize()
    m = load_mesh(out)
    np.testing.assert_array_equal(geom.sorted_rows(m.nodes), geom.sorted_rows(ref.nodes))
    assert m.n_elements == ref.n_elements
    assert m.group_names() == ref.group_names()


def test_write_msh_default_is_41_ascii(gmsh_raw, models, tmp_path):
    models.rectangle(size=0.5)
    out = write_msh(str(tmp_path / "d.msh"))
    assert _header(out) == ["4.1", "0", "8"]


@pytest.mark.parametrize("save_all,expect_lines", [(None, False), (False, False), (True, True)])
def test_write_msh_save_all(save_all, expect_lines, gmsh_raw, models, tmp_path):
    models.rectangle(size=0.5, groups=False)
    gmsh.model.addPhysicalGroup(2, [1], name="domain")  # boundary curves NOT in a group
    out = write_msh(tmp_path / "s.msh", save_all=save_all)
    gmsh.finalize()
    m = load_mesh(out)
    assert ("line2" in m.element_types) is expect_lines
    warned = any("no elements of dimension 1" in w for w in m.check().warnings)
    assert warned is (not expect_lines)
