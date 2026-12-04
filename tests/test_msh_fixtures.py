"""Import of HAND-WRITTEN mesh files (ground truth independent of Gmsh's writer).

tests/data/mixed_2d_v22.msh and mixed_2d_v41.msh describe the same mesh:

    node tags (non-contiguous, listed shuffled):        D 100 (0,.75) ---- C 42 (1.5,.75) ---- F 55 (3,.75)
        17 A (0,0)    3 B (1.5,0)   42 C (1.5,.75)        |  tri 205 (CW!)  /|                    |
        100 D (0,.75) 8 E (3,0)     55 F (3,.75)          |            /    |     quad 150        |
                                                          |      /  tri 101 |                     |
                                                        A 17 (0,0) ------- B 3 (1.5,0) ------- E 8 (3,0)
    elements (tag type entity): 101 tri3 11 [17 3 42] (CCW); 205 tri3 11 [17 100 42] (CW);
        150 quad4 12 [3 8 55 42]; 7 line2 21 [100 17]; 8 line2 22 [8 55]; 3 point 31 [55]
    physical: 0D 4 "corner" {31}; 1D 1 "fixed" {21}; 1D 2 "load" {22}; 2D 3 "domain" {11, 12}

tests/data/tets_3d_v22.msh: two tets (element 2 written with negative volume) + one tri3 face.
tests/data/unused_node_v41.msh: mixed_2d_v41 plus node 999 (9,9,0) referenced by no element.
"""

from __future__ import annotations

import numpy as np
import pytest

from fea.mesh.gmsh_io import load_mesh

MIXED = ["mixed_2d_v22.msh", "mixed_2d_v41.msh"]

SORTED_TAGS = [3, 8, 17, 42, 55, 100]
COORDS = {3: (1.5, 0, 0), 8: (3, 0, 0), 17: (0, 0, 0), 42: (1.5, 0.75, 0), 55: (3, 0.75, 0), 100: (0, 0.75, 0)}

# element tag -> (block name, entity tag, node tags in file order)
ELEMENTS = {
    101: ("tri3", 11, [17, 3, 42]),
    205: ("tri3", 11, [17, 100, 42]),
    150: ("quad4", 12, [3, 8, 55, 42]),
    7: ("line2", 21, [100, 17]),
    8: ("line2", 22, [8, 55]),
    3: ("point1", 31, [55]),
}
FIXED_205 = [17, 42, 100]  # [17,100,42] reoriented with tri3 reverse permutation [0,2,1]

GROUPS = [  # (dim, tag, name, entity tags, node tags)
    (0, 4, "corner", [31], [55]),
    (1, 1, "fixed", [21], [17, 100]),
    (1, 2, "load", [22], [8, 55]),
    (2, 3, "domain", [11, 12], [3, 8, 17, 42, 55, 100]),
]


@pytest.fixture(params=MIXED)
def mixed_path(request, cfg):
    return cfg.DATA_DIR / request.param


def _element_rows(mesh):
    """element tag -> (block name, entity tag, node tags) as seen by the importer."""
    out = {}
    for b in mesh.blocks:
        for etag, ent, row in zip(b.element_tags.tolist(), b.entity_tags.tolist(), b.connectivity):
            assert etag not in out
            out[etag] = (b.name, ent, mesh.node_tags[row].tolist())
    return out


def test_nodes_sorted_with_exact_coordinates(mixed_path):
    m = load_mesh(mixed_path)
    assert m.node_tags.tolist() == SORTED_TAGS
    expected = np.array([COORDS[t] for t in SORTED_TAGS], dtype=float)
    np.testing.assert_array_equal(m.nodes, expected)
    assert m.n_nodes == 6
    assert m.source == str(mixed_path.resolve())


def test_blocks_order_and_counts(mixed_path):
    m = load_mesh(mixed_path)
    assert m.element_types == ["point1", "line2", "tri3", "quad4"]
    assert [len(b) for b in m.blocks] == [1, 2, 2, 1]
    assert m.dim == 2
    assert m.n_elements == 3
    assert [b.name for b in m.domain_blocks()] == ["tri3", "quad4"]
    assert m.is_planar
    for b in m.blocks:
        assert b.connectivity.dtype == np.int64
        assert b.connectivity.shape == (len(b), b.etype.num_nodes)


def test_connectivity_maps_to_coordinates_and_orientation_fixed(mixed_path):
    m = load_mesh(mixed_path)
    rows = _element_rows(m)
    assert set(rows) == set(ELEMENTS)
    for etag, (name, ent, ntags) in ELEMENTS.items():
        got_name, got_ent, got_tags = rows[etag]
        assert got_name == name and got_ent == ent, etag
        expected = FIXED_205 if etag == 205 else ntags
        assert got_tags == expected, etag
    # connectivity indexes the right coordinates
    tri = m.block("tri3")
    i205 = tri.element_tags.tolist().index(205)
    np.testing.assert_array_equal(m.nodes[tri.connectivity[i205]], [COORDS[t] for t in FIXED_205])
    np.testing.assert_allclose(m.signed_measures("tri3"), [0.5625, 0.5625])
    np.testing.assert_allclose(m.signed_measures("quad4"), [0.5625])


def test_without_orientation_fix_cw_triangle_stays_cw(mixed_path):
    m = load_mesh(mixed_path, fix_orientation=False)
    rows = _element_rows(m)
    for etag, (_, _, ntags) in ELEMENTS.items():
        assert rows[etag][2] == ntags
    tri = m.block("tri3")
    s = dict(zip(tri.element_tags.tolist(), m.signed_measures("tri3").tolist()))
    assert s[101] == pytest.approx(0.5625)
    assert s[205] == pytest.approx(-0.5625)
    r = m.check()
    assert r.inverted["tri3"] == 1
    assert r.inverted["quad4"] == 0
    assert not r.ok
    assert m.fix_orientation() == 1
    assert _element_rows(m)[205][2] == FIXED_205
    assert m.fix_orientation() == 0


def test_entity_tags(mixed_path):
    m = load_mesh(mixed_path)
    assert m.block("tri3").entity_tags.tolist() == [11, 11]
    assert m.block("quad4").entity_tags.tolist() == [12]
    assert m.block("point1").entity_tags.tolist() == [31]
    line = m.block("line2")
    assert dict(zip(line.element_tags.tolist(), line.entity_tags.tolist())) == {7: 21, 8: 22}


def test_physical_groups(mixed_path):
    m = load_mesh(mixed_path)
    assert [(g.dim, g.tag, g.name) for g in m.physical_groups] == [(d, t, n) for d, t, n, _, _ in GROUPS]
    assert m.group_names() == ["corner", "fixed", "load", "domain"]
    for d, t, n, ents, ntags in GROUPS:
        g = m.group(n)
        assert (g.dim, g.tag, g.label) == (d, t, n)
        assert sorted(g.entity_tags.tolist()) == ents
        assert g.node_indices.dtype == np.int64
        assert np.all(np.diff(g.node_indices) > 0), "node_indices must be sorted unique"
        assert m.node_tags[g.node_indices].tolist() == ntags
        np.testing.assert_array_equal(m.group_nodes(n), g.node_indices)
    assert m.group(2).name == "load"
    assert m.group(3, dim=2).name == "domain"
    assert m.group("FIXED").name == "fixed"


def test_group_elements(mixed_path):
    m = load_mesh(mixed_path)
    fixed = m.group_elements("fixed")
    assert [b.name for b in fixed] == ["line2"]
    assert fixed[0].element_tags.tolist() == [7]
    load = m.group_elements("load")
    assert load[0].element_tags.tolist() == [8]
    dom = m.group_elements("domain")
    assert [b.name for b in dom] == ["tri3", "quad4"]
    assert sorted(dom[0].element_tags.tolist()) == [101, 205]
    corner = m.group_elements("corner")
    assert [b.name for b in corner] == ["point1"]


def test_check_report(mixed_path):
    r = load_mesh(mixed_path).check()
    assert r.ok
    assert r.n_nodes == 6
    assert r.n_elements == {"point1": 1, "line2": 2, "tri3": 2, "quad4": 1}
    assert r.inverted == {"tri3": 0, "quad4": 0}
    assert sum(r.degenerate.values()) == 0
    assert r.unused_nodes == 0 and r.duplicate_nodes == 0
    assert not any("no physical groups" in w for w in r.warnings)
    assert not any("no elements of dimension" in w for w in r.warnings)


def test_coordinates_and_bbox(mixed_path):
    m = load_mesh(mixed_path)
    c = m.coordinates()
    assert c.shape == (6, 2)
    np.testing.assert_array_equal(c, m.nodes[:, :2])
    lo, hi = m.bounding_box
    np.testing.assert_array_equal(lo, [0, 0, 0])
    np.testing.assert_array_equal(hi, [3, 0.75, 0])


def test_node_indices_on_fixture(mixed_path):
    m = load_mesh(mixed_path)
    np.testing.assert_array_equal(m.node_indices([100, 3, 42]), [5, 0, 3])
    with pytest.raises(KeyError):
        m.node_indices([4])


def test_summary_and_repr_on_fixture(mixed_path):
    m = load_mesh(mixed_path)
    s = m.summary()
    for token in (mixed_path.name, "tri3", "quad4", "line2", "corner", "fixed", "load", "domain"):
        assert token in s
    r = repr(m)
    assert r.startswith("Mesh(") and "dim=2" in r and "nodes=6" in r


def test_mesh_size_without_generation_warns(mixed_path):
    with pytest.warns(Warning):
        m = load_mesh(mixed_path, mesh_size=0.1)
    assert m.n_nodes == 6


def test_generate_false_on_mesh_file_is_fine(mixed_path):
    m = load_mesh(mixed_path, generate=False)
    assert m.n_elements == 3


def test_msh41_entity_topology_present(cfg):
    m = load_mesh(cfg.DATA_DIR / "mixed_2d_v41.msh")
    assert sorted(m.group("domain").entity_tags.tolist()) == [11, 12]


# ------------------------------------------------------------------ 3D fixture
def test_tets_fixture(cfg):
    m = load_mesh(cfg.DATA_DIR / "tets_3d_v22.msh")
    assert m.node_tags.tolist() == [2, 13, 77, 500, 1000]
    np.testing.assert_array_equal(m.nodes, [[1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0]])
    assert m.dim == 3 and m.n_elements == 2
    assert not m.is_planar
    assert m.element_types == ["tri3", "tet4"]
    assert m.coordinates().shape == (5, 3)
    tet = m.block("tet4")
    vol = dict(zip(tet.element_tags.tolist(), m.signed_measures("tet4").tolist()))
    assert vol[1] == pytest.approx(1 / 6)
    assert vol[2] == pytest.approx(1 / 3)
    rows = dict(zip(tet.element_tags.tolist(), (m.node_tags[r].tolist() for r in tet.connectivity)))
    assert rows[1] == [1000, 2, 77, 13]
    assert rows[2] == [77, 13, 2, 500]  # [77, 2, 13, 500] with tet4 permutation [0, 2, 1, 3]
    # 2D face inside a 3D (non-planar) mesh is never reoriented
    tri = m.block("tri3")
    assert m.node_tags[tri.connectivity[0]].tolist() == [1000, 77, 2]
    assert tri.entity_tags.tolist() == [5]
    assert m.group_names() == ["base", "solid"]
    assert m.node_tags[m.group_nodes("base")].tolist() == [2, 77, 1000]
    assert m.node_tags[m.group_nodes("solid")].tolist() == [2, 13, 77, 500, 1000]
    assert m.check().ok


def test_tets_fixture_without_fix(cfg):
    m = load_mesh(cfg.DATA_DIR / "tets_3d_v22.msh", fix_orientation=False)
    vol = dict(zip(m.block("tet4").element_tags.tolist(), m.signed_measures("tet4").tolist()))
    assert vol[2] == pytest.approx(-1 / 3)
    assert m.check().inverted["tet4"] == 1
    assert m.fix_orientation() == 1
    assert np.all(m.signed_measures("tet4") > 0)


# ------------------------------------------------------------------ unused node fixture
def test_unused_node_pruned_by_default(cfg):
    m = load_mesh(cfg.DATA_DIR / "unused_node_v41.msh")
    assert m.node_tags.tolist() == SORTED_TAGS
    assert m.check().unused_nodes == 0


def test_unused_node_kept_when_not_pruning(cfg):
    m = load_mesh(cfg.DATA_DIR / "unused_node_v41.msh", prune_unused_nodes=False)
    assert m.node_tags.tolist() == SORTED_TAGS + [999]
    np.testing.assert_array_equal(m.nodes[-1], [9, 9, 0])
    r = m.check()
    assert r.unused_nodes == 1
    assert not r.ok
    # groups still reference the right nodes
    assert m.node_tags[m.group_nodes("domain")].tolist() == [3, 8, 17, 42, 55, 100]
    assert m.prune_unused_nodes() == 1
    assert m.node_tags.tolist() == SORTED_TAGS
    assert m.node_tags[m.group_nodes("domain")].tolist() == [3, 8, 17, 42, 55, 100]
    rows = _element_rows(m)
    assert rows[150][2] == [3, 8, 55, 42]
