"""Tests for the static solver against exact solutions, plus its equilibrium/compatibility checks."""

import numpy as np
import pytest

import fea.solver as solver_mod
from fea import from_gmsh_model, gmsh_session
from fea.boundary_conditions import LoadCase
from fea.elements import shape_functions
from fea.materials import Material
from fea.solver import FIELDS, SolverError, solve_static

STEEL = Material("steel", E=200e3, nu=0.3, yield_strength=250, density=7850)
EPS = 1e-6


def _box_in(g, dim, x0, y0, z0, x1, y1, z1):
    return [t for _, t in g.model.getEntitiesInBoundingBox(x0 - EPS, y0 - EPS, z0 - EPS,
                                                           x1 + EPS, y1 + EPS, z1 + EPS, dim)]


def rectangle(L=10.0, H=2.0, size=0.7, order=1, quads=False, incomplete=False):
    with gmsh_session() as g:
        g.model.add("r")
        g.model.occ.addRectangle(0, 0, 0, L, H)
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(2, [1], name="plate")
        g.model.addPhysicalGroup(1, _box_in(g, 1, 0, 0, 0, 0, H, 0), name="left")
        g.model.addPhysicalGroup(1, _box_in(g, 1, L, 0, 0, L, H, 0), name="right")
        g.model.addPhysicalGroup(0, _box_in(g, 0, 0, 0, 0, 0, 0, 0), name="corner")
        g.option.setNumber("Mesh.MeshSizeMax", size)
        if quads:
            g.option.setNumber("Mesh.RecombineAll", 1)
            g.option.setNumber("Mesh.Algorithm", 8)
        if incomplete:
            g.option.setNumber("Mesh.SecondOrderIncomplete", 1)
        g.model.mesh.generate(2)
        if order > 1:
            g.model.mesh.setOrder(order)
        return from_gmsh_model()


def block(L=10.0, W=2.0, H=3.0, kind="tet", order=1, n=(5, 2, 2)):
    with gmsh_session() as g:
        g.model.add("b")
        if kind == "wedge":
            g.model.occ.addRectangle(0, 0, 0, L, W)
            g.model.occ.extrude([(2, 1)], 0, 0, H, numElements=[n[2]], recombine=True)
            g.model.occ.synchronize()
        else:
            g.model.occ.addBox(0, 0, 0, L, W, H)
            g.model.occ.synchronize()
        g.model.addPhysicalGroup(3, [1], name="solid")
        g.model.addPhysicalGroup(2, _box_in(g, 2, 0, 0, 0, 0, W, H), name="left")
        g.model.addPhysicalGroup(2, _box_in(g, 2, L, 0, 0, L, W, H), name="right")
        if kind == "hex":
            for _, t in g.model.getEntities(1):
                b = g.model.getBoundingBox(1, t)
                ext = np.array(b[3:]) - np.array(b[:3])
                g.model.mesh.setTransfiniteCurve(t, n[int(np.argmax(ext))] + 1)
            for _, t in g.model.getEntities(2):
                g.model.mesh.setTransfiniteSurface(t)
                g.model.mesh.setRecombine(2, t)
            g.model.mesh.setTransfiniteVolume(1)
        else:
            g.option.setNumber("Mesh.MeshSizeMax", 1.2)
        g.model.mesh.generate(3)
        if order > 1:
            g.model.mesh.setOrder(order)
        return from_gmsh_model()


def nearest(mesh, xyz):
    return int(np.argmin(np.linalg.norm(mesh.nodes - np.asarray(xyz, float), axis=1)))


# --------------------------------------------------------------------------- patch tests (exact)
@pytest.mark.parametrize("order, quads, incomplete", [(1, False, False), (2, False, False), (3, False, False),
                                                      (1, True, False), (2, True, False), (2, True, True)])
@pytest.mark.parametrize("plane", ["stress", "strain"])
def test_2d_patch_uniform_tension(order, quads, incomplete, plane):
    mesh = rectangle(order=order, quads=quads, incomplete=incomplete)
    sigma, t = 100.0, 2.0
    lc = LoadCase(mesh, thickness=t)
    lc.fix("left", "x")
    lc.fix("corner", "y")
    lc.distributed_load("right", traction=(sigma, 0))
    r = solve_static(lc, STEEL, plane=plane)
    E, nu = STEEL.E, STEEL.nu
    ex, ey = ((sigma / E, -nu * sigma / E) if plane == "stress"
              else ((1 - nu ** 2) * sigma / E, -nu * (1 + nu) * sigma / E))
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    np.testing.assert_allclose(r.displacement[:, 0], ex * x, atol=1e-11)
    np.testing.assert_allclose(r.displacement[:, 1], ey * y, atol=1e-11)
    np.testing.assert_allclose(r.nodal_stress[:, 0], sigma, rtol=1e-9)
    np.testing.assert_allclose(r.nodal_stress[:, [1, 3, 4, 5]], 0, atol=1e-8)
    np.testing.assert_allclose(r.nodal_stress[:, 2], 0 if plane == "stress" else nu * sigma, atol=1e-8)
    for er in r.elements:
        np.testing.assert_allclose(er.stress[..., 0], sigma, rtol=1e-9)
    assert r.checks["global"] < 1e-12 and r.checks["nodal"] < 1e-10
    assert r.checks["element_force"] < 1e-12 and r.checks["element_moment"] < 1e-12
    assert r.compatibility()["max_residual"] < 1e-5


@pytest.mark.parametrize("kind, order", [("tet", 1), ("tet", 2), ("hex", 1), ("hex", 2), ("wedge", 1)])
def test_3d_patch_uniform_tension(kind, order):
    mesh = block(kind=kind, order=order)
    sigma = 50.0
    lc = LoadCase(mesh)
    lc.fix("left", "x")
    lc.fix([nearest(mesh, (0, 0, 0))], "yz")
    lc.fix([nearest(mesh, (0, 2, 0))], "z")
    lc.distributed_load("right", traction=(sigma, 0, 0))
    r = solve_static(lc, STEEL)
    E, nu = STEEL.E, STEEL.nu
    x, y, z = mesh.nodes.T
    np.testing.assert_allclose(r.displacement, np.column_stack([sigma / E * x, -nu * sigma / E * y,
                                                                 -nu * sigma / E * z]), atol=1e-11)
    np.testing.assert_allclose(r.von_mises, sigma, rtol=1e-8)
    np.testing.assert_allclose(r.factor_of_safety, 250 / sigma, rtol=1e-8)
    assert r.checks["global"] < 1e-12
    assert r.compatibility()["equations"] == 6 and r.compatibility()["max_residual"] < 1e-5


# --------------------------------------------------------------------------- benchmark solutions
@pytest.mark.parametrize("quads", [False, True])
def test_cantilever_matches_timoshenko(quads):
    L, H, P = 100.0, 10.0, 100.0
    mesh = rectangle(L, H, size=1.25, order=2, quads=quads)
    lc = LoadCase(mesh, thickness=1.0)
    lc.fix("left")
    lc.distributed_load("right", total_force=(0, -P))
    r = solve_static(lc, STEEL)
    E, nu = STEEL.E, STEEL.nu
    I, A, G = H ** 3 / 12, H, E / (2 * (1 + nu))
    exact = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * G * A)
    tip = -r.displacement[mesh.group_nodes("right"), 1].mean()
    assert tip == pytest.approx(exact, rel=0.01)
    R = r.reactions.sum(axis=0)
    np.testing.assert_allclose(R, [0, P], atol=1e-8)


@pytest.mark.parametrize("kind, order", [("tet", 2), ("hex", 2)])
def test_3d_cantilever(kind, order):
    L, W, H, P = 10.0, 1.0, 1.0, 1.0
    with gmsh_session() as g:
        g.model.add("c")
        g.model.occ.addBox(0, 0, 0, L, W, H)
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(3, [1], name="beam")
        g.model.addPhysicalGroup(2, _box_in(g, 2, 0, 0, 0, 0, W, H), name="fixed")
        g.model.addPhysicalGroup(2, _box_in(g, 2, L, 0, 0, L, W, H), name="tip")
        if kind == "hex":
            for _, t in g.model.getEntities(1):
                b = g.model.getBoundingBox(1, t)
                g.model.mesh.setTransfiniteCurve(t, 21 if b[3] - b[0] > 5 else 3)
            for _, t in g.model.getEntities(2):
                g.model.mesh.setTransfiniteSurface(t)
                g.model.mesh.setRecombine(2, t)
            g.model.mesh.setTransfiniteVolume(1)
        else:
            g.option.setNumber("Mesh.MeshSizeMax", 0.35)
        g.model.mesh.generate(3)
        g.model.mesh.setOrder(order)
        mesh = from_gmsh_model()
    lc = LoadCase(mesh)
    lc.fix("fixed")
    lc.distributed_load("tip", total_force=(0, 0, -P))
    r = solve_static(lc, STEEL)
    E, nu = STEEL.E, STEEL.nu
    I = W * H ** 3 / 12
    exact = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * E / (2 * (1 + nu)) * W * H)
    tip = -r.displacement[mesh.group_nodes("tip"), 2].mean()
    assert tip == pytest.approx(exact, rel=0.03)


def test_gravity_hanging_bar_exact():
    L, rho_g = 1000.0, 7850 * 9.80665e-9
    with gmsh_session() as g:
        g.model.add("bar")
        g.model.occ.addBox(0, 0, 0, 10, 10, L)
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(3, [1], name="bar")
        g.model.addPhysicalGroup(2, _box_in(g, 2, 0, 0, L, 10, 10, L), name="top")
        g.option.setNumber("Mesh.MeshSizeMax", 60)
        g.model.mesh.generate(3)
        g.model.mesh.setOrder(2)
        mesh = from_gmsh_model()
    lc = LoadCase(mesh)
    lc.fix("top", "z")
    lc.fix([nearest(mesh, (0, 0, L))], "xy")
    lc.fix([nearest(mesh, (10, 0, L))], "y")
    r = solve_static(lc, STEEL, gravity=(0, 0, -9.80665))
    bottom = np.flatnonzero(np.abs(mesh.nodes[:, 2]) < 1e-9)
    assert -r.displacement[bottom, 2].mean() == pytest.approx(rho_g * L ** 2 / (2 * STEEL.E), rel=1e-4)
    assert r.reactions.sum(axis=0)[2] == pytest.approx(rho_g * 10 * 10 * L, rel=1e-10)   # = weight
    mid = np.abs(mesh.nodes[:, 2] - L / 2) < 1e-9
    np.testing.assert_allclose(r.nodal_stress[mid, 2], rho_g * L / 2, rtol=1e-3)
    assert r.checks["global"] < 1e-10 and r.checks["element_force"] < 1e-10


def test_thick_cylinder_lame_plane_strain():
    a, b, p = 10.0, 20.0, 10.0
    with gmsh_session() as g:
        g.model.add("ring")
        outer = g.model.occ.addDisk(0, 0, 0, b, b)
        inner = g.model.occ.addDisk(0, 0, 0, a, a)
        ring, _ = g.model.occ.cut([(2, outer)], [(2, inner)])
        box = g.model.occ.addRectangle(0, 0, 0, b + 1, b + 1)
        q, _ = g.model.occ.intersect(ring, [(2, box)])
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(2, [q[0][1]], name="ring")
        curves = g.model.getEntities(1)
        def pick(test):
            return [t for _, t in curves if test(g.model.getBoundingBox(1, t))]
        g.model.addPhysicalGroup(1, pick(lambda bb: bb[3] < EPS * 10), name="x0")          # on x = 0
        g.model.addPhysicalGroup(1, pick(lambda bb: bb[4] < EPS * 10), name="y0")          # on y = 0
        g.model.addPhysicalGroup(1, pick(lambda bb: bb[3] > 1 and bb[4] > 1 and max(bb[3], bb[4]) < a + 1e-3),
                                 name="inner")
        g.option.setNumber("Mesh.MeshSizeMax", 1.0)
        g.model.mesh.generate(2)
        g.model.mesh.setOrder(2)
        mesh = from_gmsh_model()
    lc = LoadCase(mesh)
    lc.fix("x0", "x")
    lc.fix("y0", "y")
    lc.distributed_load("inner", pressure=p)
    r = solve_static(lc, STEEL, plane="strain")
    E, nu = STEEL.E, STEEL.nu
    rr = np.linalg.norm(mesh.nodes[:, :2], axis=1)
    ur = np.einsum("ij,ij->i", r.displacement, mesh.nodes[:, :2]) / rr
    exact = (1 + nu) * p * a ** 2 / (E * (b ** 2 - a ** 2)) * ((1 - 2 * nu) * rr + b ** 2 / rr)
    np.testing.assert_allclose(ur, exact, rtol=2e-3)
    inner = mesh.group_nodes("inner")
    hoop = p * (b ** 2 + a ** 2) / (b ** 2 - a ** 2)
    # at (a, 0) hoop stress is sigma_yy
    k = inner[np.argmin(np.abs(mesh.nodes[inner, 1]))]
    assert r.nodal_stress[k, 1] == pytest.approx(hoop, rel=0.03)


# --------------------------------------------------------------------------- result API, errors
def test_fields_summary_and_peaks():
    mesh = rectangle()
    lc = LoadCase(mesh)
    lc.fix("left")
    lc.distributed_load("right", traction=(0, -1.0))
    r = solve_static(lc, STEEL)
    for name in r.available_fields():
        assert r.field(name).shape == (mesh.n_nodes,)
    assert "Displacement Z" not in r.available_fields() and "Stress ZZ" not in r.available_fields()
    assert set(r.available_fields()) <= set(FIELDS)
    with pytest.raises(KeyError):
        r.field("temperature")
    text = r.summary()
    for s in ("max displacement", "von Mises", "factor of safety", "equilibrium", "compatibility",
              "Form A vs Form B"):
        assert s in text
    v, i = r.peak("Factor of safety")
    assert v == r.factor_of_safety.min()


def test_errors():
    mesh = rectangle()
    lc = LoadCase(mesh)
    lc.fix("corner")                                   # a single pinned point: free to rotate
    lc.distributed_load("right", traction=(0, 1.0))
    with pytest.raises(SolverError, match="not held"):
        solve_static(lc, STEEL)
    lc2 = LoadCase(mesh)
    lc2.fix("left")
    with pytest.raises(ValueError, match="plane"):
        solve_static(lc2, STEEL, plane="shell")
    with pytest.raises(ValueError, match="density"):
        solve_static(lc2, Material("x", E=1e5, nu=0.3, yield_strength=100), gravity=(0, -9.81))
    with pytest.raises(ValueError, match="z component"):
        solve_static(lc2, STEEL, gravity=(0, 0, -9.81))


def test_thermal_term_restrained_bar():
    mesh = rectangle()
    lc = LoadCase(mesh)
    lc.fix("left", "x")
    lc.fix("right", "x")
    lc.fix("corner", "y")
    alpha, dT = 12e-6, 40.0
    r = solve_static(lc, STEEL, plane="stress", alpha=alpha, delta_T=dT)
    np.testing.assert_allclose(r.nodal_stress[:, 0], -STEEL.E * alpha * dT, rtol=1e-8)   # sigma = -E alpha dT
    np.testing.assert_allclose(r.nodal_stress[:, 1], 0, atol=1e-8)


# --------------------------------------------------------------------------- the compatibility checker itself
def _analytic(monkeypatch, strain_fn):
    """Make the checker see an analytic strain field eps(x, y) instead of the FE one."""
    def fake(res, er, xi, what):
        X = res.mesh.nodes[er.block.connectivity]
        N, _ = shape_functions(er.block.etype, xi[None, :])
        x = np.einsum("a,ead->ed", N[0], X)
        return strain_fn(x[:, 0], x[:, 1])
    monkeypatch.setattr(solver_mod, "_field_at", fake)


def test_compatibility_check_detects_incompatible_strain(monkeypatch):
    mesh = rectangle(order=2)         # curved/quadratic geometry exercises the full chain rule
    lc = LoadCase(mesh)
    lc.fix("left")
    lc.distributed_load("right", traction=(0, -1.0))
    r = solve_static(lc, STEEL)

    s = max(float(np.abs(er.strain).max()) for er in r.elements) / 100   # realistic strain size

    def compatible(x, y):            # eps_xx = y^2, eps_yy = x^2, gamma_xy = 4xy  -> 2 + 2 - 4 = 0
        z = np.zeros_like(x)
        return s * np.column_stack([y ** 2, x ** 2, z, z, z, 4 * x * y])

    def incompatible(x, y):          # eps_xx = y^2 only -> d2(eps_xx)/dy2 = 2 != 0
        z = np.zeros_like(x)
        return s * np.column_stack([y ** 2, z, z, z, z, z])

    _analytic(monkeypatch, compatible)
    assert r.compatibility()["max_residual"] < 1e-6
    _analytic(monkeypatch, incompatible)
    assert r.compatibility()["max_residual"] > 1e-3


# --------------------------------------------------------------------------- rollers, hinges and moments
def rotated_block(angle_deg=30.0, L=10.0, W=2.0, H=3.0):
    """Block rotated about z, with groups on its local x'=0, y'=0, z'=0 and x'=L faces."""
    with gmsh_session() as g:
        g.model.add("rb")
        g.model.occ.addBox(0, 0, 0, L, W, H)
        g.model.occ.synchronize()
        boxes = {"left": (0, 0, 0, 0, W, H), "bottom": (0, 0, 0, L, 0, H),
                 "back": (0, 0, 0, L, W, 0), "right": (L, 0, 0, L, W, H)}
        tags = {name: _box_in(g, 2, *b) for name, b in boxes.items()}
        g.model.occ.rotate([(3, 1)], 0, 0, 0, 0, 0, 1, np.radians(angle_deg))
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(3, [1], name="solid")
        for name, t in tags.items():
            g.model.addPhysicalGroup(2, t, name=name)
        g.option.setNumber("Mesh.MeshSizeMax", 1.5)
        g.model.mesh.generate(3)
        return from_gmsh_model()


def test_rollers_on_tilted_faces_give_exact_uniaxial_tension():
    """Rollers on three faces that are not aligned with x / y / z: exact uniaxial stress."""
    a, sigma = np.radians(30.0), 50.0
    mesh = rotated_block(30.0)
    lc = LoadCase(mesh)
    for name in ("left", "bottom", "back"):
        assert lc.roller(name).kind == "roller"
    ex = np.array([np.cos(a), np.sin(a), 0.0])
    lc.distributed_load("right", traction=sigma * ex)
    r = solve_static(lc, STEEL)
    R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    xl = mesh.nodes @ R                                   # local coordinates (rows: R^T x)
    E, nu = STEEL.E, STEEL.nu
    u_local = np.column_stack([sigma / E * xl[:, 0], -nu * sigma / E * xl[:, 1], -nu * sigma / E * xl[:, 2]])
    np.testing.assert_allclose(r.displacement, u_local @ R.T, atol=1e-12)
    np.testing.assert_allclose(r.reactions.sum(axis=0), -r.applied.sum(axis=0), atol=1e-8)
    # roller reactions push only along the face normals
    left = mesh.group_nodes("left")
    Rl = r.reactions[left]
    np.testing.assert_allclose(Rl - np.outer(Rl @ ex, ex), 0, atol=1e-8)


def link_with_hole(size=2.5):
    """Bar 100 x 20 x 10 with a pin hole (r = 4) at x = 10; groups hole / end / solid."""
    with gmsh_session() as g:
        g.model.add("link")
        bar = g.model.occ.addBox(0, 0, 0, 100, 20, 10)
        hole = g.model.occ.addCylinder(10, 10, -1, 0, 0, 12, 4)
        g.model.occ.cut([(3, bar)], [(3, hole)])
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(3, [t for _, t in g.model.getEntities(3)], name="solid")
        g.model.addPhysicalGroup(2, _box_in(g, 2, 6, 6, 0, 14, 14, 10), name="hole")
        g.model.addPhysicalGroup(2, _box_in(g, 2, 100, 0, 0, 100, 20, 10), name="end")
        g.option.setNumber("Mesh.MeshSizeMax", size)
        g.model.mesh.generate(3)
        g.model.mesh.setOrder(2)
        return from_gmsh_model()


@pytest.mark.filterwarnings("ignore:point load")
def test_hinge_rotates_about_hole_axis():
    mesh = link_with_hole()
    lc = LoadCase(mesh)
    hinge = lc.hinge("hole")
    assert hinge.kind == "hinge" and "axis" in hinge.description
    lc.roller("end")
    lc.point_load((0.0, -500.0, 0.0), at=(70.0, 20.0, 5.0))
    r = solve_static(lc, STEEL)
    assert r.checks["global"] < 1e-9
    hole = mesh.group_nodes("hole")
    rel = mesh.nodes[hole] - (10.0, 10.0, 0.0)
    radial = rel[:, :2] / np.linalg.norm(rel[:, :2], axis=1, keepdims=True)
    u = r.displacement[hole]
    scale = np.abs(r.displacement).max()
    assert np.abs((u[:, :2] * radial).sum(axis=1)).max() < 1e-9 * scale    # no radial motion
    assert np.abs(u[:, 2]).max() < 1e-9 * scale                            # no axial slide
    # pin reactions are radial (+ axial): no moment about the pin axis
    Rh = r.reactions[hole]
    mz = (rel[:, 0] * Rh[:, 1] - rel[:, 1] * Rh[:, 0]).sum()
    assert abs(mz) < 1e-6 * 500 * 60
    # so the roller at the far end takes the whole moment of the load about the pin
    end = mesh.group_nodes("end")
    rel_end = mesh.nodes[end] - (10.0, 10.0, 0.0)
    Re = r.reactions[end]
    mz_end = (rel_end[:, 0] * Re[:, 1] - rel_end[:, 1] * Re[:, 0]).sum()
    rel_all = mesh.nodes - (10.0, 10.0, 0.0)
    mz_load = (rel_all[:, 0] * r.applied[:, 1] - rel_all[:, 1] * r.applied[:, 0]).sum()
    assert mz_load == pytest.approx(-500 * 60, rel=0.02)          # load sits at the nearest node
    assert mz_end == pytest.approx(-mz_load, rel=1e-6)


@pytest.mark.filterwarnings("ignore:point load")
def test_hinge_alone_cannot_hold_the_part():
    mesh = link_with_hole(size=4.0)
    lc = LoadCase(mesh)
    lc.hinge("hole")
    lc.point_load((0.0, -500.0, 0.0), at=(70.0, 20.0, 5.0))
    with pytest.raises(SolverError):
        solve_static(lc, STEEL)


def test_hinge_needs_a_round_hole():
    mesh = link_with_hole(size=4.0)
    with pytest.raises(ValueError, match="round hole"):
        LoadCase(mesh).hinge("end")


def test_moment_gives_pure_bending():
    L, W, H, M = 10.0, 2.0, 3.0, 2000.0
    mesh = block(L, W, H, order=2)
    lc = LoadCase(mesh)
    lc.fix("left")
    load = lc.moment("right", (0.0, 0.0, M))
    np.testing.assert_allclose(load.forces.sum(axis=0), 0, atol=1e-9)        # a pure couple
    np.testing.assert_allclose(lc.moment_of(load), (0, 0, M), rtol=1e-12, atol=1e-9 * M)
    r = solve_static(lc, STEEL)
    I = H * W**3 / 12
    mid_top = (np.abs(mesh.nodes[:, 0] - L / 2) < 0.75) & (np.abs(mesh.nodes[:, 1] - W) < 1e-9)
    assert mid_top.any()
    np.testing.assert_allclose(r.nodal_stress[mid_top, 0], -M * (W / 2) / I, rtol=0.02)


def test_moment_needs_two_points():
    lc = LoadCase(rectangle())
    with pytest.raises(ValueError, match="two separate points"):
        lc.moment("corner", 5.0)
