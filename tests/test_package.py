"""Package layout, public API re-exports, repo hygiene and vectorization/performance."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

import fea
import fea.mesh


def test_version():
    """The package version matches pyproject.toml."""
    import re
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE).group(1)
    assert fea.__version__ == version


MESH_API = ["gmsh_session", "GmshError", "gmsh_version", "ElementType", "get_element_type",
            "element_type_from_name", "ElementBlock", "PhysicalGroup", "MeshReport", "Mesh",
            "load_mesh", "mesh_geometry", "from_gmsh_model", "write_msh", "open_gui"]


@pytest.mark.parametrize("name", MESH_API)
def test_mesh_subpackage_reexports(name):
    assert hasattr(fea.mesh, name), name


@pytest.mark.parametrize("name", ["load_mesh", "mesh_geometry", "from_gmsh_model", "write_msh", "Mesh",
                                  "gmsh_session", "GmshError", "open_gui"])
def test_top_level_reexports(name):
    assert getattr(fea, name) is getattr(fea.mesh, name)


def test_reexports_are_the_same_objects():
    from fea.mesh.gmsh_io import load_mesh
    from fea.mesh.mesh import Mesh
    from fea.mesh.session import GmshError

    assert fea.mesh.load_mesh is load_mesh
    assert fea.mesh.Mesh is Mesh
    assert fea.mesh.GmshError is GmshError


def test_importing_fea_does_not_import_matplotlib_or_init_gmsh(cfg):
    code = ("import sys, fea, fea.mesh, gmsh; "
            "assert 'matplotlib' not in sys.modules, 'matplotlib imported eagerly'; "
            "assert not gmsh.isInitialized()")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         cwd=str(cfg.ROOT))
    assert res.returncode == 0, res.stderr


def test_readme_title_kept(cfg):
    first = (cfg.ROOT / "README.md").read_text(encoding="utf-8").splitlines()[0]
    assert first.strip() == "# 453-Final-Project"


def test_fixture_meshes_not_gitignored(cfg):
    git = shutil.which("git")
    if git is None or not (cfg.ROOT / ".git").exists():
        pytest.skip("git not available")
    for f in sorted(cfg.DATA_DIR.glob("*.msh")):
        res = subprocess.run([git, "check-ignore", "-q", str(f.relative_to(cfg.ROOT))], cwd=str(cfg.ROOT))
        assert res.returncode == 1, f"{f.name} is ignored by .gitignore - test data must be tracked"


@pytest.mark.slow
def test_million_elements_is_fast():
    """Vectorization check: construction, orientation fix, check() and queries on 1e6 triangles."""
    from fea.mesh.element_types import element_type_from_name
    from fea.mesh.mesh import ElementBlock, Mesh, PhysicalGroup

    nx, ny = 1000, 500  # 1e6 triangles, ~5e5 nodes
    xs, ys = np.meshgrid(np.linspace(0, 2, nx + 1), np.linspace(0, 1, ny + 1))
    nodes = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)])
    tags = np.arange(1, len(nodes) + 1, dtype=np.int64) * 3  # non-contiguous
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    n0 = (j * (nx + 1) + i).ravel()
    n1, n2, n3 = n0 + 1, n0 + nx + 2, n0 + nx + 1
    t1 = np.column_stack([n0, n1, n2])
    t2 = np.column_stack([n0, n3, n2])  # clockwise on purpose
    conn = np.vstack([t1, t2])
    ne = len(conn)
    tri = ElementBlock(etype=element_type_from_name("tri3"), connectivity=conn,
                       element_tags=np.arange(1, ne + 1), entity_tags=np.ones(ne, dtype=np.int64))
    left = np.flatnonzero(nodes[:, 0] == 0)
    bnd = np.column_stack([left[:-1], left[1:]])
    line = ElementBlock(etype=element_type_from_name("line2"), connectivity=bnd,
                        element_tags=np.arange(ne + 1, ne + 1 + len(bnd)), entity_tags=np.full(len(bnd), 2))
    groups = [PhysicalGroup(dim=1, tag=1, name="left", entity_tags=np.array([2]), node_indices=left),
              PhysicalGroup(dim=2, tag=2, name="domain", entity_tags=np.array([1]),
                            node_indices=np.arange(len(nodes)))]
    t0 = time.perf_counter()
    m = Mesh(nodes, tags, [line, tri], groups)
    assert m.fix_orientation() == len(t2)
    assert np.all(m.signed_measures("tri3") > 0)
    r = m.check()
    assert r.ok and r.n_elements["tri3"] == ne
    idx = m.node_indices(tags[::7])
    np.testing.assert_array_equal(idx, np.arange(len(nodes))[::7])
    els = m.group_elements("domain")
    assert len(els[0]) == ne
    assert m.prune_unused_nodes() == 0
    m.summary()
    elapsed = time.perf_counter() - t0
    assert elapsed < 30.0, f"1e6-element pipeline took {elapsed:.1f} s - Python loops over elements?"
