"""fea.mesh.mesh - ElementBlock / PhysicalGroup / MeshReport / Mesh built directly (no Gmsh files)."""

from __future__ import annotations

import numpy as np
import pytest

from fea.mesh.element_types import element_type_from_name
from fea.mesh.mesh import ElementBlock, Mesh, MeshReport, PhysicalGroup


def blk(name, conn, tags=None, ents=None):
    conn = np.asarray(conn)
    n = len(conn)
    tags = np.arange(1, n + 1) if tags is None else tags
    ents = np.ones(n, dtype=int) if ents is None else ents
    return ElementBlock(etype=element_type_from_name(name), connectivity=conn,
                        element_tags=np.asarray(tags), entity_tags=np.asarray(ents))


def grp(dim, tag, name, ents, nodes):
    return PhysicalGroup(dim=dim, tag=tag, name=name, entity_tags=np.asarray(ents),
                         node_indices=np.asarray(nodes))


@pytest.fixture
def square_mesh():
    """Unit square: 4 corner nodes (tags 10,20,30,40) + centre (tag 50); 4 CCW triangles,
    4 boundary lines (entities 1..4), groups: left (1D), bottom (1D), domain (2D), pin (0D)."""
    nodes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0]], dtype=float)
    tags = np.array([10, 20, 30, 40, 50])
    tri = blk("tri3", [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], tags=[101, 102, 103, 104],
              ents=[7, 7, 7, 7])
    lines = blk("line2", [[0, 1], [1, 2], [2, 3], [3, 0]], tags=[201, 202, 203, 204], ents=[1, 2, 3, 4])
    pt = blk("point1", [[0]], tags=[301], ents=[11])
    groups = [
        grp(0, 9, "pin", [11], [0]),
        grp(1, 1, "bottom", [1], [0, 1]),
        grp(1, 4, "left", [4], [0, 3]),
        grp(2, 5, "domain", [7], [0, 1, 2, 3, 4]),
    ]
    return Mesh(nodes, tags, [pt, lines, tri], groups, source="square.test")


# ------------------------------------------------------------------ ElementBlock
def test_element_block_properties_and_coercion():
    b = blk("tri6", np.array([[0, 1, 2, 3, 4, 5], [2, 1, 6, 4, 7, 8]], dtype=np.int32),
            tags=np.array([5, 9], dtype=np.uint64), ents=np.array([3, 3], dtype=np.int32))
    assert b.connectivity.dtype == np.int64 and b.connectivity.flags.c_contiguous
    assert b.element_tags.dtype == np.int64
    assert b.entity_tags.dtype == np.int64
    assert (b.name, b.dim, b.order, b.num_nodes) == ("tri6", 2, 2, 6)
    assert len(b) == 2
    np.testing.assert_array_equal(b.corner_connectivity, [[0, 1, 2], [2, 1, 6]])


def test_element_block_non_contiguous_input_is_made_contiguous():
    conn = np.arange(24, dtype=np.int64).reshape(4, 6)[:, ::2]  # (4,3) view, not contiguous
    b = blk("tri3", conn)
    assert b.connectivity.flags.c_contiguous
    np.testing.assert_array_equal(b.connectivity, conn)


@pytest.mark.parametrize("conn,tags,ents", [
    (np.zeros((2, 4), dtype=int), [1, 2], [1, 1]),          # wrong nodes per element
    (np.zeros((2, 3), dtype=int), [1, 2, 3], [1, 1]),       # tags length mismatch
    (np.zeros((2, 3), dtype=int), [1, 2], [1]),             # entity length mismatch
    (np.zeros(6, dtype=int), [1, 2], [1, 1]),               # 1-D connectivity
])
def test_element_block_shape_validation(conn, tags, ents):
    with pytest.raises(ValueError):
        ElementBlock(etype=element_type_from_name("tri3"), connectivity=conn,
                     element_tags=np.asarray(tags), entity_tags=np.asarray(ents))


@pytest.mark.parametrize("sel", [np.array([False, True, True]), np.array([1, 2]), [1, 2]])
def test_element_block_subset(sel):
    b = blk("line2", [[0, 1], [1, 2], [2, 3]], tags=[7, 8, 9], ents=[1, 2, 2])
    s = b.subset(sel)
    assert isinstance(s, ElementBlock)
    assert s.etype == b.etype
    np.testing.assert_array_equal(s.connectivity, [[1, 2], [2, 3]])
    np.testing.assert_array_equal(s.element_tags, [8, 9])
    np.testing.assert_array_equal(s.entity_tags, [2, 2])
    s.connectivity[0, 0] = 99
    s.element_tags[0] = 99
    assert b.connectivity[1, 0] == 1 and b.element_tags[1] == 8, "subset must return copies"


# ------------------------------------------------------------------ PhysicalGroup
def test_physical_group_label():
    assert grp(1, 3, "fixed", [1], [0]).label == "fixed"
    assert grp(2, 7, "", [1], [0]).label == "2D:7"
    assert grp(0, 1, "", [1], [0]).label == "0D:1"


# ------------------------------------------------------------------ Mesh construction
def test_mesh_basic_properties(square_mesh):
    m = square_mesh
    assert m.dim == 2
    assert m.n_nodes == 5
    assert m.n_elements == 4
    assert m.element_types == ["point1", "line2", "tri3"]
    lo, hi = m.bounding_box
    np.testing.assert_allclose(lo, [0, 0, 0])
    np.testing.assert_allclose(hi, [1, 1, 0])
    assert m.is_planar
    assert m.source == "square.test"
    assert m.nodes.shape == (5, 3) and m.nodes.dtype == np.float64
    assert m.node_tags.dtype == np.int64


def test_mesh_accepts_2d_nodes_and_pads_z():
    m = Mesh(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([1, 2, 3]), [blk("tri3", [[0, 1, 2]])])
    assert m.nodes.shape == (3, 3)
    np.testing.assert_array_equal(m.nodes[:, 2], 0.0)
    assert m.physical_groups == []
    assert m.source is None


@pytest.mark.parametrize("tags", [[3, 1, 2], [1, 1, 2]])
def test_mesh_requires_strictly_increasing_tags(tags):
    nodes = np.zeros((3, 3))
    with pytest.raises(ValueError):
        Mesh(nodes, np.array(tags), [blk("tri3", [[0, 1, 2]])])


def test_mesh_rejects_mismatched_nodes_and_tags():
    with pytest.raises(ValueError):
        Mesh(np.zeros((3, 3)), np.array([1, 2]), [blk("tri3", [[0, 1, 1]])])


def test_empty_mesh_dim_zero():
    m = Mesh(np.array([[0.0, 0, 0], [1.0, 0, 0]]), np.array([1, 2]), [])
    assert m.dim == 0
    assert m.n_nodes == 2
    assert m.n_elements == 0
    assert m.element_types == []


def test_is_planar_for_offset_plane_and_3d():
    nodes = np.array([[0, 0, 5.0], [1, 0, 5.0], [0, 1, 5.0]])
    assert Mesh(nodes, np.array([1, 2, 3]), [blk("tri3", [[0, 1, 2]])]).is_planar
    nodes = np.array([[0, 0, 0.0], [1, 0, 0.0], [0, 1, 0.3]])
    assert not Mesh(nodes, np.array([1, 2, 3]), [blk("tri3", [[0, 1, 2]])]).is_planar


# ------------------------------------------------------------------ queries
def test_node_indices(square_mesh):
    idx = square_mesh.node_indices([50, 10, 30])
    assert np.asarray(idx).dtype.kind == "i"
    np.testing.assert_array_equal(idx, [4, 0, 2])
    np.testing.assert_array_equal(square_mesh.node_indices(np.array([20, 20], dtype=np.uint64)), [1, 1])


def test_node_indices_missing_lists_tags(square_mesh):
    with pytest.raises(KeyError) as exc:
        square_mesh.node_indices([10, 12345, 60])
    assert "12345" in str(exc.value) and "60" in str(exc.value)


def test_node_indices_missing_lists_at_most_ten(square_mesh):
    missing = list(range(1000, 1050))
    with pytest.raises(KeyError) as exc:
        square_mesh.node_indices(missing)
    msg = str(exc.value)
    assert "1000" in msg
    assert "1049" not in msg


def test_blocks_of_dim_and_domain_blocks(square_mesh):
    assert [b.name for b in square_mesh.blocks_of_dim(1)] == ["line2"]
    assert [b.name for b in square_mesh.blocks_of_dim(3)] == []
    assert [b.name for b in square_mesh.domain_blocks()] == ["tri3"]


def test_block_lookup(square_mesh):
    assert square_mesh.block("tri3").name == "tri3"
    assert square_mesh.block(2).name == "tri3"
    assert square_mesh.block(15).name == "point1"
    with pytest.raises(KeyError) as exc:
        square_mesh.block("quad4")
    assert "tri3" in str(exc.value) and "line2" in str(exc.value)
    with pytest.raises(KeyError):
        square_mesh.block(3)


def test_group_by_name_tag_dim(square_mesh):
    m = square_mesh
    assert m.group("left").tag == 4
    assert m.group("left", dim=1).name == "left"
    assert m.group(5).name == "domain"
    assert m.group(4, dim=1).name == "left"
    assert m.group(9, dim=0).name == "pin"
    assert m.group("LEFT").name == "left"           # case-insensitive fallback
    assert m.group("Domain", dim=2).name == "domain"


def test_group_missing_lists_labels(square_mesh):
    for key, kw in [("nope", {}), ("left", {"dim": 2}), (99, {}), (5, {"dim": 1})]:
        with pytest.raises(KeyError) as exc:
            square_mesh.group(key, **kw)
        msg = str(exc.value)
        assert "left" in msg and "domain" in msg and "bottom" in msg


def _groups_mesh(groups):
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    return Mesh(nodes, np.array([1, 2, 3]),
                [blk("line2", [[0, 1]], ents=[1]), blk("tri3", [[0, 1, 2]], ents=[1])], groups)


def test_group_ambiguous_tag_requires_dim():
    m = _groups_mesh([grp(1, 1, "edge", [1], [0, 1]), grp(2, 1, "face", [1], [0, 1, 2])])
    with pytest.raises(ValueError) as exc:
        m.group(1)
    assert "dim" in str(exc.value)
    assert m.group(1, dim=1).name == "edge"
    assert m.group(1, dim=2).name == "face"


def test_group_ambiguous_name_requires_dim():
    m = _groups_mesh([grp(1, 1, "part", [1], [0, 1]), grp(2, 2, "part", [1], [0, 1, 2])])
    with pytest.raises(ValueError) as exc:
        m.group("part")
    assert "dim" in str(exc.value)
    assert m.group("part", dim=2).tag == 2


def test_group_exact_match_beats_case_insensitive():
    m = _groups_mesh([grp(1, 1, "Load", [1], [0, 1]), grp(1, 2, "load", [1], [0, 1])])
    assert m.group("load").tag == 2
    assert m.group("Load").tag == 1
    with pytest.raises(ValueError):
        m.group("LOAD")  # two case-insensitive candidates


def test_group_names_order_and_labels():
    m = _groups_mesh([grp(1, 3, "", [1], [0, 1]), grp(1, 1, "b", [1], [0, 1]), grp(2, 2, "a", [1], [0, 1, 2])])
    assert m.group_names() == ["b", "1D:3", "a"]
    assert [(g.dim, g.tag) for g in m.physical_groups] == [(1, 1), (1, 3), (2, 2)]
    assert m.group(3).label == "1D:3"


def test_group_nodes_and_elements(square_mesh):
    m = square_mesh
    np.testing.assert_array_equal(m.group_nodes("left"), [0, 3])
    np.testing.assert_array_equal(m.nodes[m.group_nodes("left"), 0], 0.0)
    els = m.group_elements("left")
    assert [b.name for b in els] == ["line2"]
    np.testing.assert_array_equal(els[0].element_tags, [204])
    np.testing.assert_array_equal(els[0].connectivity, [[3, 0]])
    dom = m.group_elements("domain")
    assert [b.name for b in dom] == ["tri3"] and len(dom[0]) == 4
    pin = m.group_elements("pin", dim=0)
    assert [b.name for b in pin] == ["point1"] and len(pin[0]) == 1


def test_group_elements_empty_when_no_matching_entities():
    m = _groups_mesh([grp(1, 1, "ghost", [42], [0])])
    assert m.group_elements("ghost") == []


def test_coordinates(square_mesh):
    assert square_mesh.coordinates().shape == (5, 2)
    assert square_mesh.coordinates(3).shape == (5, 3)
    assert square_mesh.coordinates(1).shape == (5, 1)
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    m3 = Mesh(nodes, np.array([1, 2, 3, 4]), [blk("tet4", [[0, 1, 2, 3]])])
    assert m3.coordinates().shape == (4, 3)
    shell = Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]]), np.array([1, 2, 3]), [blk("tri3", [[0, 1, 2]])])
    assert shell.coordinates().shape == (3, 3)


# ------------------------------------------------------------------ measures / orientation
def test_signed_measures_2d(square_mesh):
    m = square_mesh
    np.testing.assert_allclose(m.signed_measures("tri3"), [0.25] * 4)
    np.testing.assert_allclose(m.signed_measures(2), [0.25] * 4)
    np.testing.assert_allclose(m.signed_measures(m.block("tri3")), [0.25] * 4)
    with pytest.raises(ValueError):
        m.signed_measures("line2")
    with pytest.raises(ValueError):
        m.signed_measures("point1")


def test_signed_measures_quad_uses_corners_0_1_3():
    nodes = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]], dtype=float)
    m = Mesh(nodes, np.array([1, 2, 3, 4]), [blk("quad4", [[0, 1, 2, 3], [0, 3, 2, 1]])])
    s = m.signed_measures("quad4")
    np.testing.assert_allclose(s, [1.0, -1.0])  # 0.5 * cross((2,0),(0,1)) = 1


def test_signed_measures_3d():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    m = Mesh(nodes, np.array([1, 2, 3, 4]), [blk("tet4", [[0, 1, 2, 3], [0, 2, 1, 3]])])
    np.testing.assert_allclose(m.signed_measures("tet4"), [1 / 6, -1 / 6])


def test_signed_measures_non_planar_2d_raises():
    shell = Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]]), np.array([1, 2, 3]), [blk("tri3", [[0, 1, 2]])])
    with pytest.raises(ValueError):
        shell.signed_measures("tri3")


@pytest.mark.parametrize("name,conn,bad_rows", [
    ("tri3", [[0, 1, 2], [0, 2, 1], [1, 2, 0]], [1]),
    ("quad4", [[0, 1, 2, 3], [0, 3, 2, 1], [1, 0, 3, 2]], [1, 2]),
])
def test_fix_orientation_2d(name, conn, bad_rows):
    if name == "tri3":
        nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    else:
        nodes = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    m = Mesh(nodes, np.arange(1, len(nodes) + 1), [blk(name, conn)])
    before = m.block(name).connectivity.copy()
    n = m.fix_orientation()
    assert n == len(bad_rows)
    assert np.all(m.signed_measures(name) > 0)
    perm = element_type_from_name(name).reverse_permutation
    for r in range(len(conn)):
        expected = before[r, perm] if r in bad_rows else before[r]
        np.testing.assert_array_equal(m.block(name).connectivity[r], expected)
    assert m.fix_orientation() == 0


def test_fix_orientation_3d_and_shell_untouched():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    tri = blk("tri3", [[0, 2, 1]])          # clockwise in x-y, but mesh is 3D (not planar)
    tet = blk("tet4", [[0, 2, 1, 3], [0, 1, 2, 3]])
    m = Mesh(nodes, np.array([1, 2, 3, 4]), [tri, tet])
    assert m.fix_orientation() == 1
    np.testing.assert_array_equal(m.block("tri3").connectivity, [[0, 2, 1]])
    assert np.all(m.signed_measures("tet4") > 0)

    shell = Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]]), np.array([1, 2, 3]), [blk("tri3", [[0, 2, 1]])])
    assert shell.fix_orientation() == 0
    np.testing.assert_array_equal(shell.block("tri3").connectivity, [[0, 2, 1]])


# ------------------------------------------------------------------ prune
def test_prune_unused_nodes_remaps_everything():
    # node tags 1..7; indices 1, 4, 6 unused
    nodes = np.array([[0, 0, 0], [9, 9, 0], [1, 0, 0], [1, 1, 0], [8, 8, 0], [0, 1, 0], [7, 7, 0]], dtype=float)
    tags = np.array([1, 2, 3, 4, 5, 6, 7])
    tri = blk("tri3", [[0, 2, 3], [0, 3, 5]], ents=[1, 1])
    line = blk("line2", [[5, 0]], ents=[2])
    groups = [grp(1, 1, "left", [2], [0, 4, 5]), grp(2, 2, "dom", [1], [0, 1, 2, 3, 5, 6])]
    m = Mesh(nodes, tags, [line, tri], groups)
    coords_before = {b.name: m.nodes[b.connectivity].copy() for b in m.blocks}
    removed = m.prune_unused_nodes()
    assert removed == 3
    assert m.n_nodes == 4
    np.testing.assert_array_equal(m.node_tags, [1, 3, 4, 6])
    for b in m.blocks:
        np.testing.assert_array_equal(m.nodes[b.connectivity], coords_before[b.name])
        assert b.connectivity.max() < m.n_nodes
    np.testing.assert_array_equal(m.node_tags[m.group_nodes("left")], [1, 6])
    np.testing.assert_array_equal(m.node_tags[m.group_nodes("dom")], [1, 3, 4, 6])
    assert m.prune_unused_nodes() == 0
    assert m.check().unused_nodes == 0


# ------------------------------------------------------------------ check / report
def test_check_clean_mesh(square_mesh):
    r = square_mesh.check()
    assert isinstance(r, MeshReport)
    assert r.ok
    assert r.n_nodes == 5
    assert r.n_elements == {"point1": 1, "line2": 4, "tri3": 4}
    assert r.inverted.get("tri3") == 0
    assert "line2" not in r.inverted and "point1" not in r.inverted
    assert sum(r.degenerate.values()) == 0
    assert r.unused_nodes == 0 and r.duplicate_nodes == 0
    assert r.warnings == []
    text = str(r)
    assert "\n" in text and "tri3" in text


def test_check_reports_inverted():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    m = Mesh(nodes, np.array([1, 2, 3]), [blk("tri3", [[0, 2, 1]])])
    r = m.check()
    assert r.inverted["tri3"] == 1
    assert not r.ok


@pytest.mark.parametrize("conn", [[[0, 1, 2], [0, 0, 1]], [[0, 1, 2], [0, 1, 3]]])
def test_check_reports_degenerate(conn):
    # second element: repeated node, or collinear nodes (0,0),(1,0),(2,0)
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]], dtype=float)
    m = Mesh(nodes, np.array([1, 2, 3, 4]), [blk("tri3", conn)])
    r = m.check()
    assert r.degenerate["tri3"] == 1
    assert not r.ok


def test_check_reports_unused_and_duplicates():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [5, 5, 0]], dtype=float)
    # node 3 duplicates node 1 (both used); node 4 unused
    m = Mesh(nodes, np.array([1, 2, 3, 4, 5]), [blk("tri3", [[0, 1, 2], [0, 3, 2]])])
    r = m.check()
    assert r.unused_nodes == 1
    assert r.duplicate_nodes == 1
    assert not r.ok


def test_check_warnings_missing_boundary_and_groups():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    m = Mesh(nodes, np.array([1, 2, 3]), [blk("tri3", [[0, 1, 2]])])
    r = m.check()
    joined = "\n".join(r.warnings)
    assert "no elements of dimension 1" in joined
    assert "SaveAll" in joined
    assert "no physical groups defined" in joined
    assert r.ok, "warnings alone must not make the report not-ok"


def test_check_warns_group_without_elements():
    m = _groups_mesh([grp(1, 1, "ghost", [42], [0]), grp(2, 2, "dom", [1], [0, 1, 2])])
    joined = "\n".join(m.check().warnings)
    assert "physical group 'ghost' has no elements" in joined
    assert "'dom'" not in joined


def test_check_warns_non_planar_2d():
    shell = Mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]]), np.array([1, 2, 3]), [blk("tri3", [[0, 1, 2]])])
    joined = "\n".join(shell.check().warnings)
    assert "not in an x-y plane" in joined


# ------------------------------------------------------------------ text
def test_summary_and_repr(square_mesh):
    s = square_mesh.summary()
    assert isinstance(s, str) and s.count("\n") >= 4
    for token in ("square.test", "tri3", "line2", "left", "domain", "bottom", "pin", "5"):
        assert token in s, token
    r = repr(square_mesh)
    assert r.startswith("Mesh(") and "\n" not in r
    assert "dim=2" in r and "nodes=5" in r and "tri3" in r and "left" in r
