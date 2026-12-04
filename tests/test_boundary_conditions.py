"""Tests for supports and loads (fea.boundary_conditions)."""

import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea import from_gmsh_model, get_element_type, gmsh_session, load_mesh
from fea.boundary_conditions import LoadCase, _quadrature, facet_shape_functions

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "examples" / "geometry"


# --------------------------------------------------------------------------- helpers
def rectangle_mesh(L=10.0, H=2.0, size=0.5, order=1, quads=False):
    """Rectangle [0,L]x[0,H] with physical groups left/right/top/bottom/plate/corner."""
    with gmsh_session() as gmsh:
        gmsh.model.add("rect")
        gmsh.model.occ.addRectangle(0, 0, 0, L, H)
        gmsh.model.occ.synchronize()
        eps = 1e-6

        def curves(x0, y0, x1, y1):
            return [t for _, t in gmsh.model.getEntitiesInBoundingBox(x0 - eps, y0 - eps, -eps,
                                                                       x1 + eps, y1 + eps, eps, 1)]

        gmsh.model.addPhysicalGroup(2, [1], name="plate")
        gmsh.model.addPhysicalGroup(1, curves(0, 0, 0, H), name="left")
        gmsh.model.addPhysicalGroup(1, curves(L, 0, L, H), name="right")
        gmsh.model.addPhysicalGroup(1, curves(0, H, L, H), name="top")
        gmsh.model.addPhysicalGroup(1, curves(0, 0, L, 0), name="bottom")
        corner = [t for _, t in gmsh.model.getEntitiesInBoundingBox(-eps, -eps, -eps, eps, eps, eps, 0)]
        gmsh.model.addPhysicalGroup(0, corner, name="corner")
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        if quads:
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.model.mesh.generate(2)
        if order > 1:
            gmsh.model.mesh.setOrder(order)
        return from_gmsh_model()


def cst_stiffness(mesh, E, nu, t):
    """Plane-stress stiffness of a tri3 mesh (test helper, not part of the package)."""
    conn = mesh.block("tri3").connectivity
    xy = mesh.nodes[conn][:, :, :2]
    x, y = xy[..., 0], xy[..., 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
    A = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    assert np.all(A > 0)
    B = np.zeros((len(conn), 3, 6))
    B[:, 0, 0::2] = b
    B[:, 1, 1::2] = c
    B[:, 2, 0::2] = c
    B[:, 2, 1::2] = b
    B /= (2 * A)[:, None, None]
    D = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    ke = t * A[:, None, None] * np.einsum("eki,kl,elj->eij", B, D, B)
    dofs = np.stack([2 * conn, 2 * conn + 1], axis=2).reshape(len(conn), 6)
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    n = 2 * mesh.n_nodes
    return sp.coo_matrix((ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()


@pytest.fixture(scope="module")
def beam():
    return load_mesh(GEOMETRY / "cantilever_quad.geo")


@pytest.fixture(scope="module")
def plate2():
    return load_mesh(GEOMETRY / "plate_with_hole.geo", order=2)


@pytest.fixture(scope="module")
def block2():
    return load_mesh(GEOMETRY / "block_3d.geo", order=2)


# --------------------------------------------------------------------------- shape functions
FACET_TYPES = ["line2", "line3", "line4", "tri3", "tri6", "tri10", "quad4", "quad8", "quad9", "quad16"]


@pytest.mark.parametrize("name", FACET_TYPES)
def test_shape_functions_interpolate_and_sum_to_one(name):
    et = get_element_type({"line2": 1, "line3": 8, "line4": 26, "tri3": 2, "tri6": 9, "tri10": 21,
                           "quad4": 3, "quad8": 16, "quad9": 10, "quad16": 36}[name])
    d = 1 if et.family == "line" else 2
    local = np.asarray(et.local_coords)[:, :d]
    N, dN = facet_shape_functions(et, local)
    np.testing.assert_allclose(N, np.eye(et.num_nodes), atol=1e-12)
    pts, w = _quadrature(et, 4)
    N, dN = facet_shape_functions(et, pts)
    np.testing.assert_allclose(N.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(dN.sum(axis=1), 0.0, atol=1e-11)
    # derivatives reproduce the reference coordinates: sum_a dN_a/dxi_k * xi_a,j = delta_kj
    np.testing.assert_allclose(np.einsum("qak,aj->qkj", dN, local), np.broadcast_to(np.eye(d), (len(pts), d, d)),
                               atol=1e-11)


@pytest.mark.parametrize("family, measure", [("line", 2.0), ("triangle", 0.5), ("quadrilateral", 4.0)])
def test_quadrature_measures_reference_element(family, measure):
    et = get_element_type({"line": 1, "triangle": 2, "quadrilateral": 3}[family])
    for n in (1, 2, 5):
        _, w = _quadrature(et, n)
        assert w.sum() == pytest.approx(measure)


def test_triangle_quadrature_exact_for_polynomials():
    et = get_element_type(2)
    pts, w = _quadrature(et, 3)
    # integral of xi^2 * eta over the unit triangle = 2! 1! / 5! = 1/60
    assert np.sum(w * pts[:, 0] ** 2 * pts[:, 1]) == pytest.approx(1 / 60)


# --------------------------------------------------------------------------- consistent nodal loads
@pytest.mark.parametrize("order, expected", [(1, [0.5, 0.5]), (2, [1 / 6, 1 / 6, 2 / 3])])
def test_uniform_line_load_consistent_values(order, expected):
    mesh = rectangle_mesh(L=10, H=2, size=10.0, order=order)
    lc = LoadCase(mesh, thickness=1.0)
    load = lc.distributed_load("right", traction=(6.0, 0.0))
    np.testing.assert_allclose(load.resultant, [12.0, 0.0])
    block = mesh.group_elements("right")[0]
    for e in range(len(block)):                       # each edge element: q * length * pattern
        one = block.subset([e])
        length = lc._integrate(one, kind="area")
        _, f = lc._integrate(one, kind="traction", value=np.array([6.0, 0.0]))
        np.testing.assert_allclose(f[:, 0], 6.0 * length * np.asarray(expected), rtol=1e-12)
        np.testing.assert_allclose(f[:, 1], 0.0)


def test_tri6_and_quad8_uniform_face_loads():
    # textbook consistent loads: tri6 corners 0, midsides 1/3; quad8 corners -1/12, midsides 1/3
    for order, opts, corner, mid in [(2, {}, 0.0, 1 / 3), (2, {"Mesh.SecondOrderIncomplete": 1}, -1 / 12, 1 / 3)]:
        with gmsh_session() as gmsh:
            for k, v in opts.items():
                gmsh.option.setNumber(k, v)
            gmsh.model.add("box")
            gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
            gmsh.model.occ.synchronize()
            face = [t for _, t in gmsh.model.getEntitiesInBoundingBox(1 - 1e-6, -1e-6, -1e-6, 1 + 1e-6, 1 + 1e-6,
                                                                       1 + 1e-6, 2)]
            gmsh.model.addPhysicalGroup(3, [1], name="solid")
            gmsh.model.addPhysicalGroup(2, face, name="face")
            if opts:  # structured hexes -> quad faces
                for _, t in gmsh.model.getEntities(1):
                    gmsh.model.mesh.setTransfiniteCurve(t, 2)
                for _, t in gmsh.model.getEntities(2):
                    gmsh.model.mesh.setTransfiniteSurface(t)
                    gmsh.model.mesh.setRecombine(2, t)
                gmsh.model.mesh.setTransfiniteVolume(1)
            else:
                gmsh.option.setNumber("Mesh.MeshSizeMax", 2.0)
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(order)
            mesh = from_gmsh_model()
        lc = LoadCase(mesh)
        load = lc.distributed_load("face", traction=(0, 0, 1.0))
        np.testing.assert_allclose(load.resultant, [0, 0, 1.0], atol=1e-12)
        for block in mesh.group_elements("face"):
            nc = block.etype.num_corner_nodes
            area = lc._integrate(block.subset([0]), kind="area")
            nodes, f = lc._integrate(block.subset([0]), kind="traction", value=np.array([0, 0, 1.0]))
            f = f[:, 2] / area
            np.testing.assert_allclose(f[:nc], corner, atol=1e-12)
            np.testing.assert_allclose(f[nc:], mid, atol=1e-12)


# --------------------------------------------------------------------------- 2D loads on the examples
def test_cantilever_traction_and_point_load(beam):
    lc = LoadCase(beam, thickness=2.0)
    lc.point_load((0, -500), group="tip_top")
    load = lc.distributed_load("tip", traction=(0, -1.0))
    assert load.area == pytest.approx(20 * 2.0)
    np.testing.assert_allclose(load.resultant, [0, -40.0])
    f = lc.nodal_forces()
    tip = beam.group_nodes("tip")
    fy = f[tip[np.argsort(beam.nodes[tip, 1])], 1]
    np.testing.assert_allclose(fy, [-5, -10, -10, -10, -5 - 500])
    np.testing.assert_allclose(f.sum(axis=0), [0, -540])
    F = lc.load_vector()
    assert F.shape == (beam.n_nodes * 2,)
    np.testing.assert_allclose(F[1::2].sum(), -540)


def test_pressure_on_straight_edge_points_into_body(plate2):
    lc = LoadCase(plate2, thickness=3.0)
    load = lc.distributed_load("right", pressure=10.0)
    np.testing.assert_allclose(load.resultant, [-10.0 * 50 * 3.0, 0], atol=1e-9)
    left = LoadCase(plate2).distributed_load("left", pressure=10.0)
    np.testing.assert_allclose(left.resultant, [10.0 * 50, 0], atol=1e-9)


def test_pressure_in_hole_pushes_outward(plate2):
    lc = LoadCase(plate2)
    load = lc.distributed_load("hole", pressure=5.0)
    np.testing.assert_allclose(load.resultant, [0, 0], atol=1e-9)
    radial = plate2.nodes[load.nodes, :2] - [50.0, 25.0]
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    fr = np.einsum("ij,ij->i", load.forces, radial)
    assert np.all(fr > 0)
    assert fr.sum() == pytest.approx(5.0 * 2 * np.pi * 10.0, rel=1e-4)   # p * circumference


def test_negative_pressure_is_suction(plate2):
    lc = LoadCase(plate2)
    np.testing.assert_allclose(lc.distributed_load("right", pressure=-2.0).resultant, [100.0, 0], atol=1e-9)


def test_callable_traction_and_pressure(plate2):
    lc = LoadCase(plate2)
    lin = lc.distributed_load("right", traction=lambda x: np.column_stack([x[:, 1], np.zeros(len(x))]))
    np.testing.assert_allclose(lin.resultant, [50.0**2 / 2, 0], rtol=1e-12, atol=1e-9)  # int_0^50 y dy
    hydro = lc.distributed_load("right", pressure=lambda x: 50.0 - x[:, 1])
    np.testing.assert_allclose(hydro.resultant, [-(50.0**2) / 2, 0], rtol=1e-12, atol=1e-9)


def test_total_force_is_exact(plate2):
    lc = LoadCase(plate2, thickness=4.0)
    load = lc.distributed_load("hole", total_force=(123.0, -7.0))
    np.testing.assert_allclose(load.resultant, [123.0, -7.0], rtol=1e-12)
    assert load.area == pytest.approx(2 * np.pi * 10 * 4.0, rel=1e-4)


# --------------------------------------------------------------------------- 3D
def test_3d_face_loads(block2):
    lc = LoadCase(block2)
    p = lc.distributed_load("load", pressure=5.0)
    assert p.area == pytest.approx(40 * 20)
    np.testing.assert_allclose(p.resultant, [-5.0 * 800, 0, 0], atol=1e-8)
    t = lc.distributed_load("load", traction=(0, 0, -2.0))
    np.testing.assert_allclose(t.resultant, [0, 0, -1600.0], atol=1e-8)
    f = lc.distributed_load("fixed", pressure=1.0)
    np.testing.assert_allclose(f.resultant, [800.0, 0, 0], atol=1e-8)        # pushes +x into x=0 face
    assert lc.thickness == 1.0 and lc.ndim == 3


def test_3d_point_load_by_coordinates(block2):
    lc = LoadCase(block2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load = lc.point_load((0, 0, -100), at=(100, 40, 20))
    np.testing.assert_allclose(block2.nodes[load.node], [100, 40, 20])
    with pytest.warns(UserWarning, match="nearest node"):
        lc.point_load((0, 0, -1), at=(100, 20, 30))
    np.testing.assert_allclose(lc.nodal_forces().sum(axis=0), [0, 0, -101])


# --------------------------------------------------------------------------- supports
def test_fix_all_and_components(beam):
    lc = LoadCase(beam)
    s = lc.fix("fixed")
    assert s.nodes.size == 5 and s.components == (0, 1)
    dofs, vals = lc.constrained_dofs()
    assert dofs.size == 10 and np.all(vals == 0)
    np.testing.assert_array_equal(np.sort(np.concatenate([2 * s.nodes, 2 * s.nodes + 1])), dofs)
    lc2 = LoadCase(beam)
    lc2.fix("fixed", "x")
    lc2.fix("tip_top", ["y"])
    dofs, _ = lc2.constrained_dofs()
    assert dofs.size == 6
    assert lc2.free_dofs().size == lc2.n_dofs - 6
    assert int(lc2.dof(beam.group_nodes("tip_top")[0], "y")) in dofs


def test_fix_node_indices_and_dof_numbering(block2):
    lc = LoadCase(block2)
    lc.fix([0, 3, 3], components="z")
    dofs, _ = lc.constrained_dofs()
    np.testing.assert_array_equal(dofs, [2, 11])
    assert lc.dof(4, "y") == 13 and lc.dof(4, 2) == 14


def test_prescribed_displacement_and_conflicts(beam):
    lc = LoadCase(beam)
    lc.fix("fixed")
    lc.displacement("tip", uy=-0.5)
    dofs, vals = lc.constrained_dofs()
    assert np.sum(vals == -0.5) == 5
    lc.fix("fixed", "y")                                 # same value again: fine
    with pytest.raises(ValueError, match="already constrained"):
        lc.displacement("tip_top", uy=0.0)               # tip_top is on the tip edge
    with pytest.raises(ValueError):
        lc.displacement("tip")


def test_invalid_inputs(beam, block2):
    lc = LoadCase(beam)
    with pytest.raises(ValueError, match="2D model"):
        lc.fix("fixed", "z")
    with pytest.raises(ValueError, match="unknown component"):
        lc.fix("fixed", "q")
    with pytest.raises(KeyError):
        lc.fix("nonexistent")
    with pytest.raises(ValueError, match="exactly one"):
        lc.point_load((0, 1))
    with pytest.raises(ValueError, match="has 5 nodes; a point load needs exactly one"):
        lc.point_load((0, 1), group="tip")
    with pytest.raises(ValueError, match="no z component"):
        lc.point_load((0, 1, 5), node=0)
    lc.point_load((0, 1, 0), node=0)                     # explicit zero z is accepted in 2D
    with pytest.raises(ValueError, match="exactly one"):
        lc.distributed_load("tip", traction=(0, 1), pressure=2.0)
    with pytest.raises(ValueError, match="point_load"):
        lc.distributed_load("tip_top", pressure=1.0)
    with pytest.raises(ValueError, match="dimension"):
        lc.distributed_load("beam", pressure=1.0)
    with pytest.raises(ValueError, match="shape"):
        lc.distributed_load("tip", traction=lambda x: np.zeros(len(x)))
    with pytest.raises(ValueError, match="thickness"):
        LoadCase(beam, thickness=0)
    with pytest.raises(ValueError, match="3 components"):
        LoadCase(block2).point_load((1, 2), node=0)


def test_group_without_boundary_elements(tmp_path):
    # Physical Surface only + SaveAll=0 -> the saved file has no boundary edges
    with gmsh_session() as gmsh:
        gmsh.model.add("r")
        gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [1], name="plate")
        gmsh.model.mesh.generate(2)
        gmsh.write(str(tmp_path / "r.msh"))
    mesh = load_mesh(tmp_path / "r.msh")
    lc = LoadCase(mesh)
    with pytest.raises(ValueError, match="dimension"):
        lc.distributed_load("plate", pressure=1.0)


def test_rejects_non_planar_and_1d_meshes():
    with gmsh_session() as gmsh:
        gmsh.model.add("s")
        gmsh.model.occ.addSphere(0, 0, 0, 1)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
        gmsh.model.mesh.generate(2)
        shell = from_gmsh_model()
    with pytest.raises(ValueError, match="x-y plane"):
        LoadCase(shell)


# --------------------------------------------------------------------------- end-to-end with a real stiffness
def test_patch_test_uniform_tension():
    E, nu, t, L, H, sigma = 200e3, 0.3, 2.0, 10.0, 2.0, 100.0
    mesh = rectangle_mesh(L, H, size=0.7)
    K = cst_stiffness(mesh, E, nu, t)
    lc = LoadCase(mesh, thickness=t)
    lc.fix("left", "x")                                   # roller
    lc.fix("corner", "y")                                 # stop rigid motion in y
    lc.distributed_load("right", total_force=(sigma * H * t, 0.0))
    K_ff, F_f = lc.reduce(K)
    u = lc.expand(spla.spsolve(K_ff.tocsc(), F_f)).reshape(-1, 2)
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    np.testing.assert_allclose(u[:, 0], sigma * x / E, atol=1e-10)
    np.testing.assert_allclose(u[:, 1], -nu * sigma * y / E, atol=1e-10)
    R = lc.reactions(K, u.ravel())
    np.testing.assert_allclose(R.sum(axis=0) + lc.nodal_forces().sum(axis=0), 0, atol=1e-8)
    np.testing.assert_allclose(R[:, 0].sum(), -sigma * H * t, rtol=1e-10)


def test_prescribed_displacement_end_to_end():
    E, nu, L, H = 70e3, 0.33, 10.0, 2.0
    mesh = rectangle_mesh(L, H, size=0.7)
    K = cst_stiffness(mesh, E, nu, 1.0)
    lc = LoadCase(mesh)
    lc.fix("left", "x")
    lc.fix("corner", "y")
    lc.displacement("right", ux=0.01)                     # strain 1e-3
    K_ff, F_f = lc.reduce(K)
    u = lc.expand(spla.spsolve(K_ff.tocsc(), F_f)).reshape(-1, 2)
    np.testing.assert_allclose(u[:, 0], 1e-3 * mesh.nodes[:, 0], atol=1e-12)
    R = lc.reactions(K, u.ravel())
    right = mesh.group_nodes("right")
    assert R[right, 0].sum() == pytest.approx(E * 1e-3 * H, rel=1e-9)   # force = sigma * area


def test_reduce_dense_and_errors(beam):
    lc = LoadCase(beam)
    n = lc.n_dofs
    with pytest.raises(ValueError, match="no supports"):
        lc.reduce(np.eye(n))
    lc.fix("fixed")
    lc.point_load((0, -1), group="tip_top")
    K_ff, F_f = lc.reduce(np.eye(n))
    assert K_ff.shape == (n - 10, n - 10) and F_f.shape == (n - 10,)
    assert F_f.sum() == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="free-dof"):
        lc.expand(np.zeros(3))
    with pytest.raises(ValueError):
        lc.reduce(np.eye(n - 1))


def test_summary_and_repr(beam):
    lc = LoadCase(beam, thickness=5, name="tip load")
    assert "none" in lc.summary()
    lc.fix("fixed")
    lc.point_load((0, -100), group="tip_top")
    lc.distributed_load("tip", traction=(0, -1))
    s = lc.summary()
    for text in ("tip load", "fixed", "ux=0, uy=0", "tip_top", "(0, -100) N", "resultant (0, -100) N",
                 "total applied force (0, -200) N"):
        assert text in s, text
    assert "np.float64" not in s
    assert "LoadCase('tip load'" in repr(lc)
