"""Element orientation: a clockwise .geo surface gives clockwise elements in Gmsh (while Gmsh's own
jacobians stay positive); the importer must detect this from x-y coordinates and reorder nodes."""

from __future__ import annotations

import numpy as np
import pytest

from fea.mesh.gmsh_io import load_mesh

VARIANTS = [
    # (id, load_mesh kwargs, domain block)
    ("tri3", {}, "tri3"),
    ("tri6", {"order": 2}, "tri6"),
    ("tri10", {"order": 3}, "tri10"),
    ("quad4", {"options": {"Mesh.RecombineAll": 1}}, "quad4"),
    ("quad8", {"order": 2, "options": {"Mesh.RecombineAll": 1, "Mesh.SecondOrderIncomplete": 1}}, "quad8"),
    ("quad9", {"order": 2, "options": {"Mesh.RecombineAll": 1}}, "quad9"),
]


def _check_midside(mesh, block):
    """Every mid-edge node of a straight-sided element sits at the midpoint of its two corners."""
    if block.name not in ("tri6", "quad8", "quad9"):
        return
    x = mesh.nodes[block.connectivity]
    nc = block.etype.num_corner_nodes
    for k in range(nc):
        np.testing.assert_allclose(x[:, nc + k], 0.5 * (x[:, k] + x[:, (k + 1) % nc]), atol=1e-12)


@pytest.fixture
def cw_square(square_geo):
    return square_geo(lc=0.25, cw=True, name="cw_square.geo")


@pytest.mark.parametrize("vid,kw,domain", VARIANTS, ids=[v[0] for v in VARIANTS])
def test_clockwise_geo_is_fixed(vid, kw, domain, cw_square, geom):
    m = load_mesh(cw_square, **kw)
    assert [b.name for b in m.domain_blocks()] == [domain]
    b = m.block(domain)
    assert np.all(m.signed_measures(domain) > 0)
    assert np.all(geom.polygon_area(m, b) > 0)
    assert geom.domain_measure(m) == pytest.approx(1.0, rel=1e-12)
    _check_midside(m, b)
    r = m.check()
    assert r.inverted[domain] == 0
    assert r.ok
    assert m.fix_orientation() == 0


@pytest.mark.parametrize("vid,kw,domain", VARIANTS, ids=[v[0] for v in VARIANTS])
def test_clockwise_geo_without_fix_stays_negative(vid, kw, domain, cw_square, geom):
    m = load_mesh(cw_square, fix_orientation=False, **kw)
    b = m.block(domain)
    n = len(b)
    assert np.all(m.signed_measures(domain) < 0)
    assert np.all(geom.polygon_area(m, b) < 0)
    _check_midside(m, b)  # Gmsh's own node order is consistent, just clockwise
    assert m.check().inverted[domain] == n
    assert not m.check().ok
    before = b.connectivity.copy()
    flipped = m.fix_orientation()
    assert flipped == n
    after = m.block(domain).connectivity
    np.testing.assert_array_equal(after, before[:, b.etype.reverse_permutation])
    assert np.all(m.signed_measures(domain) > 0)
    _check_midside(m, m.block(domain))  # mid-side nodes still at edge midpoints after reversal


@pytest.mark.parametrize("vid,kw,domain", VARIANTS[:4], ids=[v[0] for v in VARIANTS[:4]])
def test_counter_clockwise_geo_untouched(vid, kw, domain, square_geo):
    p = square_geo(lc=0.25, cw=False)
    a = load_mesh(p, fix_orientation=False, **kw)
    b = load_mesh(p, **kw)
    np.testing.assert_array_equal(a.block(domain).connectivity, b.block(domain).connectivity)
    assert np.all(b.signed_measures(domain) > 0)
    assert a.fix_orientation() == 0


def test_boundary_lines_not_reordered(cw_square):
    a = load_mesh(cw_square, fix_orientation=False)
    b = load_mesh(cw_square)
    np.testing.assert_array_equal(a.block("line2").connectivity, b.block("line2").connectivity)


def test_3d_mesh_untouched(write_cad):
    m = load_mesh(write_cad("box.step", kind="box"), mesh_size=0.3, fix_orientation=False)
    assert m.dim == 3
    before = {blk.name: blk.connectivity.copy() for blk in m.blocks}
    assert m.fix_orientation() == 0
    for blk in m.blocks:
        np.testing.assert_array_equal(blk.connectivity, before[blk.name])
    assert m.check().inverted["tet4"] == 0


def test_mixed_orientation_only_bad_elements_flipped(write_geo, geom):
    """Two surfaces, one CCW and one CW curve loop: only the CW surface's elements are flipped."""
    text = "\n".join([
        "lc = 0.3;",
        "Point(1) = {0, 0, 0, lc};", "Point(2) = {1, 0, 0, lc};", "Point(3) = {1, 1, 0, lc};",
        "Point(4) = {0, 1, 0, lc};", "Point(5) = {2, 0, 0, lc};", "Point(6) = {2, 1, 0, lc};",
        "Line(1) = {1, 2};", "Line(2) = {2, 3};", "Line(3) = {3, 4};", "Line(4) = {4, 1};",
        "Line(5) = {2, 5};", "Line(6) = {5, 6};", "Line(7) = {6, 3};",
        "Curve Loop(1) = {1, 2, 3, 4};", "Plane Surface(1) = {1};",
        "Curve Loop(2) = {-7, -6, -5, 2};", "Plane Surface(2) = {2};",
        'Physical Surface("ccw") = {1};', 'Physical Surface("cw") = {2};',
        'Physical Curve("left") = {4};', 'Physical Curve("right") = {6};',
    ]) + "\n"
    p = write_geo(text, name="two.geo")
    raw = load_mesh(p, fix_orientation=False)
    s = raw.signed_measures("tri3")
    ents = raw.block("tri3").entity_tags
    assert np.all(s[ents == 1] > 0) and np.all(s[ents == 2] < 0)
    n_cw = int(np.sum(ents == 2))
    assert raw.fix_orientation() == n_cw
    fixed = load_mesh(p)
    assert np.all(fixed.signed_measures("tri3") > 0)
    assert geom.domain_measure(fixed) == pytest.approx(2.0, rel=1e-12)
    assert [len(b) for b in fixed.group_elements("cw")] == [n_cw]
