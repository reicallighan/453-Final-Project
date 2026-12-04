"""The example geometries in examples/geometry (units: mm) load and are physically sensible."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from fea.mesh.gmsh_io import load_mesh

EXPECTED_GROUPS = {
    "plate_with_hole.geo": {"plate", "left", "right", "hole"},
    "cantilever_quad.geo": {"beam", "fixed", "tip", "tip_top"},
    "block_3d.geo": {"solid", "fixed", "load"},
}
EXPECTED_DIM = {"plate_with_hole.geo": 2, "cantilever_quad.geo": 2, "block_3d.geo": 3}


@pytest.fixture(scope="module")
def loaded():
    """Each example loaded once (module scope - loading the 3D block takes a moment)."""
    cache = {}

    def get(name, cfg):
        if name not in cache:
            cache[name] = load_mesh(cfg.EXAMPLES_DIR / "geometry" / name)
        return cache[name]

    return get


def _on(values, target, tol=1e-6):
    return np.abs(values - target) < tol


def test_example_files_exist(cfg):
    names = {p.name for p in (cfg.EXAMPLES_DIR / "geometry").glob("*.geo")}
    assert set(EXPECTED_GROUPS) <= names
    assert (cfg.EXAMPLES_DIR / "import_mesh_demo.py").is_file()
    assert (cfg.EXAMPLES_DIR / "build_geometry_with_api.py").is_file()


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n == "block_3d.geo" else n
                                  for n in sorted(EXPECTED_GROUPS)])
def test_example_loads_with_groups_and_ok(name, loaded, cfg):
    m = loaded(name, cfg)
    assert m.dim == EXPECTED_DIM[name]
    assert set(m.group_names()) == EXPECTED_GROUPS[name]
    r = m.check()
    assert r.ok, str(r)
    for g in m.group_names():
        assert len(m.group_nodes(g)) > 0, g
        assert m.group_elements(g), g


def test_example_geo_has_no_mesh_command(cfg):
    text = (cfg.EXAMPLES_DIR / "geometry" / "plate_with_hole.geo").read_text()
    lines = [ln.split("//")[0].strip() for ln in text.splitlines()]
    assert not any(ln.startswith("Mesh ") for ln in lines)


def test_plate_with_hole(loaded, cfg, geom):
    m = loaded("plate_with_hole.geo", cfg)
    L, W, R = 100.0, 50.0, 10.0
    assert m.is_planar
    exact = L * W - math.pi * R**2
    assert geom.domain_measure(m) == pytest.approx(exact, rel=0.01)
    assert np.all(m.signed_measures(m.domain_blocks()[0]) > 0)
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    lo, hi = m.bounding_box
    np.testing.assert_allclose(lo[:2], [0, 0], atol=1e-6)
    np.testing.assert_allclose(hi[:2], [L, W], atol=1e-6)
    left, right, hole = m.group_nodes("left"), m.group_nodes("right"), m.group_nodes("hole")
    np.testing.assert_array_equal(left, np.flatnonzero(_on(x, 0.0)))
    np.testing.assert_array_equal(right, np.flatnonzero(_on(x, L)))
    r = np.hypot(x - L / 2, y - W / 2)
    np.testing.assert_allclose(r[hole], R, rtol=1e-6)
    np.testing.assert_array_equal(hole, np.flatnonzero(_on(r, R, 1e-6 * R)))
    # refined near the hole: boundary edges on the hole are shorter than on the outer edges
    lines = [b for b in m.group_elements("hole")]
    xe = m.nodes[lines[0].corner_connectivity]
    hole_h = np.linalg.norm(xe[:, 1] - xe[:, 0], axis=1).mean()
    lines = m.group_elements("left")
    xe = m.nodes[lines[0].corner_connectivity]
    left_h = np.linalg.norm(xe[:, 1] - xe[:, 0], axis=1).mean()
    assert hole_h < left_h


def test_cantilever_quad(loaded, cfg, geom):
    m = loaded("cantilever_quad.geo", cfg)
    L, H = 200.0, 20.0
    assert [b.name for b in m.domain_blocks()] == ["quad4"]
    assert geom.domain_measure(m) == pytest.approx(L * H, rel=1e-12)
    assert np.all(m.signed_measures("quad4") > 0)
    x, y = m.nodes[:, 0], m.nodes[:, 1]
    np.testing.assert_array_equal(m.group_nodes("fixed"), np.flatnonzero(_on(x, 0.0)))
    np.testing.assert_array_equal(m.group_nodes("tip"), np.flatnonzero(_on(x, L)))
    tip_top = m.group_nodes("tip_top")
    assert len(tip_top) == 1
    np.testing.assert_allclose(m.nodes[tip_top[0]], [L, H, 0], atol=1e-9)
    assert m.group("tip_top").dim == 0
    # structured: every element is the same rectangle
    a = geom.polygon_area(m, m.block("quad4"))
    np.testing.assert_allclose(a, a[0], rtol=1e-9)
    n_along = len(m.group_nodes("tip"))
    assert n_along >= 2


@pytest.mark.slow
def test_block_3d(loaded, cfg, geom):
    m = loaded("block_3d.geo", cfg)
    exact = 100 * 40 * 20 - math.pi * 6**2 * 20
    assert geom.domain_measure(m) == pytest.approx(exact, rel=0.02)
    for b in m.domain_blocks():
        assert np.all(m.signed_measures(b) > 0)
    x = m.nodes[:, 0]
    np.testing.assert_array_equal(m.group_nodes("fixed"), np.flatnonzero(_on(x, 0.0)))
    np.testing.assert_array_equal(m.group_nodes("load"), np.flatnonzero(_on(x, 100.0)))
    lo, hi = m.bounding_box
    np.testing.assert_allclose(hi - lo, [100, 40, 20], atol=1e-5)
    # cylindrical hole through z at (50, 20): no node strictly inside radius 6
    r = np.hypot(m.nodes[:, 0] - 50, m.nodes[:, 1] - 20)
    assert r.min() >= 6 * (1 - 1e-6)


@pytest.mark.slow
def test_import_mesh_demo_runs(cfg):
    res = subprocess.run([sys.executable, str(cfg.EXAMPLES_DIR / "import_mesh_demo.py")],
                         cwd=str(cfg.ROOT), capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    assert res.stdout.strip()
