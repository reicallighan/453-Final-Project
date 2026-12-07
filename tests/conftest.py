"""Shared pytest configuration and fixtures for the MEGN453 FEA solver test suite.

The tests are written black-box against SPEC.md (the public API of ``fea``). Ground truth comes
either from hand-written mesh files in ``tests/data`` or from the raw ``gmsh`` API, never from the
code under test.

* The project root is put on ``sys.path`` so ``import fea`` works without ``pip install -e .``.
* matplotlib is forced onto the non-interactive Agg backend.
* An autouse guard finalizes Gmsh if a test leaked an initialized session and fails that test.
* Factory fixtures build small models with the raw Gmsh API in ``tmp_path``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ["MPLBACKEND"] = "Agg"
# the GUI keeps recent files / units in this file instead of the user's registry settings
import tempfile  # noqa: E402

os.environ["FEA_APP_SETTINGS"] = os.path.join(tempfile.mkdtemp(prefix="fea-tests-"), "settings.ini")
# the material library does not read the SolidWorks libraries of this PC (tests that need one
# point this at tests/data)
os.environ["FEA_SOLIDWORKS_MATERIALS"] = ""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gmsh  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
EXAMPLES_DIR = ROOT / "examples"

# Rectangle used by the raw-gmsh model factories.
RECT_L = 2.0
RECT_H = 1.0
# Box used by the raw-gmsh model factories.
BOX_DIMS = (2.0, 1.0, 0.5)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: test takes more than ~2 s (deselect with -m 'not slow')")


# --------------------------------------------------------------------------------------------
# Gmsh session hygiene
# --------------------------------------------------------------------------------------------
def _finalize_if_needed() -> bool:
    if gmsh.isInitialized():
        gmsh.finalize()
        return True
    return False


@pytest.fixture(autouse=True)
def _gmsh_leak_guard(request):
    """Fail any test that leaves the Gmsh API initialized (and clean up so others are unaffected)."""
    if _finalize_if_needed():  # pragma: no cover - only after a crash in a previous test
        pass
    yield
    if _finalize_if_needed():
        pytest.fail(
            f"{request.node.nodeid} leaked an initialized Gmsh session "
            "(gmsh.isInitialized() was true after the test); it has been finalized.",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")


def _raw_init() -> None:
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)


@pytest.fixture
def gmsh_raw():
    """A raw Gmsh API session (initialized directly, not through fea) - finalized afterwards."""
    _raw_init()
    try:
        yield gmsh
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


# --------------------------------------------------------------------------------------------
# Raw-gmsh model builders (operate on the CURRENT, already initialized session)
# --------------------------------------------------------------------------------------------
def _entities_in_box(xmin, ymin, zmin, xmax, ymax, zmax, dim, eps=1e-6):
    return [t for _, t in gmsh.model.getEntitiesInBoundingBox(
        xmin - eps, ymin - eps, zmin - eps, xmax + eps, ymax + eps, zmax + eps, dim)]


def build_rectangle(*, size: float = 0.25, order: int = 1, recombine: bool = False,
                    incomplete: bool = False, groups: bool = True, mesh: bool = True,
                    lx: float = RECT_L, ly: float = RECT_H) -> None:
    """OCC rectangle [0,lx]x[0,ly] in the current session; physical groups domain/left/right/bottom/top."""
    gmsh.model.add("rect")
    s = gmsh.model.occ.addRectangle(0, 0, 0, lx, ly)
    gmsh.model.occ.synchronize()
    if groups:
        gmsh.model.addPhysicalGroup(2, [s], name="domain")
        gmsh.model.addPhysicalGroup(1, _entities_in_box(0, 0, 0, 0, ly, 0, 1), name="left")
        gmsh.model.addPhysicalGroup(1, _entities_in_box(lx, 0, 0, lx, ly, 0, 1), name="right")
        gmsh.model.addPhysicalGroup(1, _entities_in_box(0, 0, 0, lx, 0, 0, 1), name="bottom")
        gmsh.model.addPhysicalGroup(1, _entities_in_box(0, ly, 0, lx, ly, 0, 1), name="top")
    if not mesh:
        return
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.RecombineAll", 1 if recombine else 0)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1 if incomplete else 0)
    gmsh.model.mesh.generate(2)
    if order > 1:
        gmsh.model.mesh.setOrder(order)


def build_box(*, size: float = 0.25, order: int = 1, hexa: bool = False, incomplete: bool = False,
              groups: bool = True, mesh: bool = True, dims=BOX_DIMS) -> None:
    """OCC box [0,a]x[0,b]x[0,c] in the current session; groups solid/fixed(x=0)/load(x=a)."""
    a, b, c = dims
    gmsh.model.add("box")
    v = gmsh.model.occ.addBox(0, 0, 0, a, b, c)
    gmsh.model.occ.synchronize()
    if groups:
        gmsh.model.addPhysicalGroup(3, [v], name="solid")
        gmsh.model.addPhysicalGroup(2, _entities_in_box(0, 0, 0, 0, b, c, 2), name="fixed")
        gmsh.model.addPhysicalGroup(2, _entities_in_box(a, 0, 0, a, b, c, 2), name="load")
    if not mesh:
        return
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1 if incomplete else 0)
    if hexa:
        gmsh.model.mesh.setTransfiniteAutomatic()
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.model.mesh.generate(3)
    if order > 1:
        gmsh.model.mesh.setOrder(order)


@pytest.fixture
def models():
    """Namespace of raw-gmsh builders: models.rectangle(**kw), models.box(**kw), models.in_box(...)."""
    return SimpleNamespace(rectangle=build_rectangle, box=build_box, in_box=_entities_in_box)


def raw_snapshot() -> SimpleNamespace:
    """Independent snapshot of the current Gmsh model mesh using only the raw API."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    elements = {}
    for t in gmsh.model.mesh.getElementTypes():
        etags, ntags = gmsh.model.mesh.getElementsByType(int(t))
        nn = gmsh.model.mesh.getElementProperties(int(t))[3]
        elements[int(t)] = (np.asarray(etags, dtype=np.int64),
                            np.asarray(ntags, dtype=np.int64).reshape(len(etags), nn))
    groups = {}
    for d, p in gmsh.model.getPhysicalGroups():
        groups[(d, p)] = SimpleNamespace(
            name=gmsh.model.getPhysicalName(d, p),
            entities=sorted(int(e) for e in gmsh.model.getEntitiesForPhysicalGroup(d, p)),
            nodes=np.unique(np.asarray(gmsh.model.mesh.getNodesForPhysicalGroup(d, p)[0], dtype=np.int64)),
        )
    return SimpleNamespace(node_tags=tags, coords=coords, elements=elements, groups=groups)


@pytest.fixture
def snapshot():
    return raw_snapshot


@pytest.fixture
def write_model(tmp_path):
    """Factory: build a model in a fresh raw session, write it, finalize. Returns (path, snapshot).

    ``write_model("a.msh", kind="rectangle", msh_version=2.2, binary=False, save_all=None, **build_kw)``
    """

    def _write(name: str, *, kind: str = "rectangle", msh_version: float = 4.1, binary: bool = False,
               save_all: bool | None = None, subdir: str | None = None, **build_kw):
        folder = tmp_path if subdir is None else tmp_path / subdir
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        _raw_init()
        try:
            {"rectangle": build_rectangle, "box": build_box}[kind](**build_kw)
            snap = raw_snapshot()
            gmsh.option.setNumber("Mesh.MshFileVersion", msh_version)
            gmsh.option.setNumber("Mesh.Binary", 1 if binary else 0)
            if save_all is not None:
                gmsh.option.setNumber("Mesh.SaveAll", 1 if save_all else 0)
            gmsh.write(str(path))
        finally:
            gmsh.finalize()
        return path, snap

    return _write


@pytest.fixture
def write_cad(tmp_path):
    """Factory: write a CAD file (e.g. STEP) of an OCC rectangle or box (no mesh) via raw gmsh."""

    def _write(name: str = "part.step", *, kind: str = "box"):
        path = tmp_path / name
        _raw_init()
        try:
            {"rectangle": build_rectangle, "box": build_box}[kind](groups=False, mesh=False)
            gmsh.write(str(path))
        finally:
            gmsh.finalize()
        return path

    return _write


# --------------------------------------------------------------------------------------------
# .geo text factories
# --------------------------------------------------------------------------------------------
def square_geo_text(*, lc: float = 0.25, cw: bool = False, side: float = 1.0, groups: bool = True,
                    extra: str = "") -> str:
    """Built-in-kernel unit square. ``cw=True`` uses a clockwise curve loop (clockwise elements).

    Every statement is on its own line (Gmsh 4.15 silently skips 'Mesh 2;' after ';' on one line).
    """
    loop = "-4, -3, -2, -1" if cw else "1, 2, 3, 4"
    lines = [
        f"lc = {lc};",
        "Point(1) = {0, 0, 0, lc};",
        f"Point(2) = {{{side}, 0, 0, lc}};",
        f"Point(3) = {{{side}, {side}, 0, lc}};",
        f"Point(4) = {{0, {side}, 0, lc}};",
        "Line(1) = {1, 2};",
        "Line(2) = {2, 3};",
        "Line(3) = {3, 4};",
        "Line(4) = {4, 1};",
        f"Curve Loop(1) = {{{loop}}};",
        "Plane Surface(1) = {1};",
    ]
    if groups:
        lines += [
            'Physical Surface("domain") = {1};',
            'Physical Curve("bottom") = {1};',
            'Physical Curve("right") = {2};',
            'Physical Curve("top") = {3};',
            'Physical Curve("left") = {4};',
        ]
    if extra:
        lines += [extra]
    return "\n".join(lines) + "\n"


@pytest.fixture
def write_geo(tmp_path):
    """Factory: write .geo text to tmp_path (or a sub folder) and return the Path."""

    def _write(text: str, name: str = "model.geo", subdir: str | None = None) -> Path:
        folder = tmp_path if subdir is None else tmp_path / subdir
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_text(text, encoding="utf-8")
        return path

    return _write


@pytest.fixture
def square_geo(write_geo):
    """Factory: ``square_geo(lc=..., cw=..., extra=..., name=...)`` -> Path of a unit-square .geo."""

    def _make(name: str = "square.geo", subdir: str | None = None, **kw) -> Path:
        return write_geo(square_geo_text(**kw), name=name, subdir=subdir)

    return _make


# A syntax error that does NOT poison Gmsh's .geo parser for the rest of the process.
# (An unclosed '{' does: every later .geo parse in the same process fails with
#  "line 0: syntax error" even after finalize/initialize - so never use that in tests.)
BAD_GEO_TEXT = "Point(1) = {0, 0, 0};\nFoo bar baz;\n"


# --------------------------------------------------------------------------------------------
# Independent geometry helpers (used to check areas / volumes from connectivity)
# --------------------------------------------------------------------------------------------
def polygon_area(mesh, block) -> np.ndarray:
    """Signed shoelace area of each tri/quad element from its corner nodes (x-y plane)."""
    x = mesh.nodes[block.corner_connectivity]  # (n, k, 3)
    xs, ys = x[..., 0], x[..., 1]
    return 0.5 * np.sum(xs * np.roll(ys, -1, axis=1) - np.roll(xs, -1, axis=1) * ys, axis=1)


def _tet_vol(a, b, c, d):
    u, v, w = b - a, c - a, d - a
    return np.einsum("ij,ij->i", u, np.cross(v, w)) / 6.0


_HEX_TETS = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def solid_volume(mesh, block) -> np.ndarray:
    """Signed volume of each tet / hex element from its corner nodes (straight-sided)."""
    x = mesh.nodes[block.corner_connectivity]
    fam = block.etype.family
    if fam == "tetrahedron":
        return _tet_vol(x[:, 0], x[:, 1], x[:, 2], x[:, 3])
    if fam == "hexahedron":
        return sum(_tet_vol(x[:, i], x[:, j], x[:, k], x[:, m]) for i, j, k, m in _HEX_TETS)
    raise NotImplementedError(fam)


def domain_measure(mesh) -> float:
    """Total area (2D) or volume (3D) of the mesh's domain blocks."""
    total = 0.0
    for blk in mesh.domain_blocks():
        if blk.dim == 2:
            total += float(np.sum(polygon_area(mesh, blk)))
        elif blk.dim == 3:
            total += float(np.sum(solid_volume(mesh, blk)))
        else:
            raise NotImplementedError(blk.dim)
    return total


def sorted_rows(x, decimals: int = 9) -> np.ndarray:
    """Rows of a coordinate array sorted lexicographically (after rounding) - order independent compare."""
    x = np.round(np.asarray(x, dtype=float), decimals) + 0.0  # +0.0 turns -0.0 into 0.0
    return x[np.lexsort(x.T[::-1])]


def assert_same_points(a, b, atol: float) -> None:
    """Assert two point clouds are the same set (bijective nearest-neighbour match within atol)."""
    from scipy.spatial import cKDTree

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    dist, idx = cKDTree(b).query(a)
    assert float(dist.max(initial=0.0)) <= atol, f"max point mismatch {dist.max():.3g} > {atol}"
    assert len(np.unique(idx)) == len(a), "point match is not one-to-one"


@pytest.fixture
def geom():
    """Namespace with independent geometry helpers."""
    return SimpleNamespace(polygon_area=polygon_area, solid_volume=solid_volume,
                           domain_measure=domain_measure, sorted_rows=sorted_rows,
                           assert_same_points=assert_same_points)


@pytest.fixture
def cfg():
    """Constants shared by the tests (avoid importing conftest directly)."""
    return SimpleNamespace(
        ROOT=ROOT, DATA_DIR=DATA_DIR, EXAMPLES_DIR=EXAMPLES_DIR, RECT_L=RECT_L, RECT_H=RECT_H,
        BOX_DIMS=BOX_DIMS, BAD_GEO_TEXT=BAD_GEO_TEXT, square_geo_text=square_geo_text,
    )
