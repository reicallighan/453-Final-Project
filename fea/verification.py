"""Verification: benchmark problems with known answers, solved the way the app solves them.

Each case builds a model with :class:`fea.gui.project.Project` (the model layer of the app:
geometry, fixtures, loads, Gmsh mesh, solve) and compares a result with a hand calculation:

====================================  ===================================================
Axial bar                             delta = F L / (E A), sigma = F / A
Cantilever with an end load           delta = P L^3 / (3 E I) + P L / (k G A), sigma = M c / I
Plate with a hole in tension          sigma_max = Kt F / ((W - d) t), Kt = 2 + (1 - d/W)^3
Thick cylinder, inside pressure       Lame: sigma_theta(a), u_r(a) (plane strain)
Restrained bar heated by dT           sigma = -E alpha dT
Enforced displacement                 F = E A delta / L
Self-weight                           sum of reactions = rho g V
Bearing load on a hole                sum of reactions = F
Two materials in series               delta = F L1 / (E1 A) + F L2 / (E2 A)
====================================  ===================================================

Run ``python -m fea verify`` (or Help > Verification in the app). Exact cases (constant stress
states, resultants) must match to round-off; the others to a few percent, the difference
between the 3D / 2D elasticity solution and beam / Heywood theory plus discretisation error.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

__all__ = ["Check", "run_all", "format_table", "markdown_table", "CASES"]


@dataclass
class Check:
    """One compared quantity."""

    case: str
    quantity: str
    unit: str
    expected: float
    computed: float
    tolerance: float           # percent
    reference: str

    @property
    def error_percent(self) -> float:
        if self.expected == 0:
            return 0.0 if self.computed == 0 else math.inf
        return 100.0 * abs(self.computed - self.expected) / abs(self.expected)

    @property
    def passed(self) -> bool:
        return self.error_percent <= self.tolerance

    def as_dict(self) -> dict:
        d = asdict(self)
        d.update(error_percent=self.error_percent, passed=self.passed)
        return d


# --------------------------------------------------------------------------- helpers
def _at(p, axis: int, value: float, dim: int | None = None) -> list[int]:
    dim = p.model_dim - 1 if dim is None else dim
    return [e.tag for e in p.entities(dim) if abs(e.centroid[axis] - value) < 1e-6 * max(p.size, 1.0)]


def _nearest(result, point) -> int:
    x = result.mesh.nodes[:, : len(point)]
    return int(np.argmin(np.linalg.norm(x - np.asarray(point, dtype=float), axis=1)))


def _material(name: str = "A36"):
    from .materials import get_material

    return get_material(name)


def _settings(size: float, order: int = 2):
    from .gui.project import MeshSettings

    return MeshSettings(size=size, order=order)


# --------------------------------------------------------------------------- cases
def axial_bar(p) -> list[Check]:
    L, b, h, F = 100.0, 20.0, 10.0, 10_000.0
    p.new_shape("box", length=L, width=b, height=h)
    for axis in range(3):
        p.add_fixture(2, _at(p, axis, 0.0), kind="roller")
    p.add_load("force", 2, _at(p, 0, L), F, (1, 0, 0))
    p.set_material(_material())
    p.generate_mesh(_settings(5.0, 1))
    r = p.solve()
    E, A = p.material.E, b * h
    end = r.mesh.nodes[:, 0] > L - 1e-9
    ref = "δ = FL/(EA), σ = F/A"
    return [Check("Axial bar", "end displacement", "mm", F * L / (E * A), float(r.displacement[end, 0].mean()),
                  1e-6, ref),
            Check("Axial bar", "axial stress σx", "MPa", F / A, float(r.field("Stress XX").mean()), 1e-6, ref)]


def cantilever(p) -> list[Check]:
    L, b, h, P = 200.0, 20.0, 10.0, 100.0
    p.new_shape("box", length=L, width=b, height=h)
    p.add_fixture(2, _at(p, 0, 0.0))
    p.add_load("force", 2, _at(p, 0, L), P, (0, 0, -1))
    p.set_material(_material())
    p.generate_mesh(_settings(4.0))
    r = p.solve()
    m = p.material
    I, A = b * h ** 3 / 12, b * h
    tip = r.mesh.nodes[:, 0] > L - 1e-9
    delta = P * L ** 3 / (3 * m.E * I) + P * L / (5 / 6 * m.G * A)
    top = _nearest(r, (L / 2, b / 2, h))
    sigma = P * (L / 2) * (h / 2) / I
    return [Check("Cantilever, end load", "tip deflection", "mm", delta, float(-r.displacement[tip, 2].mean()),
                  2.0, "δ = PL³/(3EI) + PL/(κGA), κ = 5/6"),
            Check("Cantilever, end load", "bending stress σx at mid-span (top)", "MPa", sigma,
                  float(r.field("Stress XX")[top]), 2.0, "σ = Mc/I, M = P L/2")]


def plate_with_hole(p) -> list[Check]:
    length, W, radius, F, t = 400.0, 50.0, 10.0, 1000.0, 1.0
    p.new_shape("plate_with_hole", width=length, height=W, radius=radius)
    p.thickness = t
    p.add_fixture(1, _at(p, 0, 0.0), "x")
    corner = [e.tag for e in p.entities(0) if np.allclose(e.centroid[:2], (0.0, 0.0), atol=1e-6)]
    p.add_fixture(0, corner, "y")
    p.add_load("force", 1, _at(p, 0, length), F, (1, 0, 0))
    hole = [e.tag for e in p.entities(1) if np.allclose(e.centroid[:2], (length / 2, W / 2), atol=1e-6)]
    p.add_mesh_control(1, hole, 0.4)
    p.set_material(_material())
    p.generate_mesh(_settings(3.0))
    r = p.solve()
    d = 2 * radius
    kt = 2 + (1 - d / W) ** 3
    expected = kt * F / ((W - d) * t)
    computed = float(r.field("Stress XX")[_nearest(r, (length / 2, W / 2 + radius))])
    return [Check("Plate with a hole, tension (2D)", "peak σx at the hole", "MPa", expected, computed, 3.0,
                  "Heywood: Kt = 2 + (1 − d/W)³ on the net section")]


def thick_cylinder(p) -> list[Check]:
    import gmsh

    a, b, pressure = 10.0, 20.0, 10.0
    with tempfile.TemporaryDirectory(prefix="fea-verify-") as tmp:
        path = Path(tmp) / "quarter_ring.brep"
        gmsh.model.add("quarter_ring")                     # a scratch model, written as BREP
        try:
            outer = gmsh.model.occ.addDisk(0, 0, 0, b, b)
            inner = gmsh.model.occ.addDisk(0, 0, 0, a, a)
            ring, _ = gmsh.model.occ.cut([(2, outer)], [(2, inner)])
            box = gmsh.model.occ.addRectangle(0, 0, 0, 2 * b, 2 * b)
            gmsh.model.occ.intersect(ring, [(2, box)])
            gmsh.model.occ.synchronize()
            gmsh.write(str(path))
        finally:
            gmsh.model.remove()
        p.open(path)
    p.plane = "strain"
    p.add_fixture(1, _at(p, 0, 0.0), kind="roller")
    p.add_fixture(1, _at(p, 1, 0.0), kind="roller")
    arc = [e.tag for e in p.entities(1) if e.measure is not None and abs(e.measure - math.pi * a / 2) < 1e-3]
    p.add_load("pressure", 1, arc, pressure)
    p.set_material(_material())
    p.generate_mesh(_settings(1.0))
    r = p.solve()
    nu, E = p.material.nu, p.material.E
    node = _nearest(r, (a / math.sqrt(2), a / math.sqrt(2)))
    hoop = pressure * (b ** 2 + a ** 2) / (b ** 2 - a ** 2)
    ur = (1 + nu) * pressure * a ** 2 / (E * (b ** 2 - a ** 2)) * ((1 - 2 * nu) * a + b ** 2 / a)
    radial = r.mesh.nodes[node, :2] / np.linalg.norm(r.mesh.nodes[node, :2])
    ref = "Lamé, plane strain"
    return [Check("Thick cylinder, inside pressure (2D)", "hoop stress σθ at the bore", "MPa", hoop,
                  float(r.field("Max principal stress (σ1)")[node]), 1.0, ref),
            Check("Thick cylinder, inside pressure (2D)", "radial displacement at the bore", "mm", ur,
                  float(r.displacement[node] @ radial), 1.0, ref)]


def _rollered_box(p):
    p.new_shape("box", length=100.0, width=40.0, height=20.0)
    for axis in range(3):
        p.add_fixture(2, _at(p, axis, 0.0), kind="roller")
    p.set_material(_material())


def thermal_bar(p) -> list[Check]:
    _rollered_box(p)
    p.add_fixture(2, _at(p, 0, 100.0), kind="roller")
    p.set_temperature_change(50.0)
    p.generate_mesh(_settings(10.0, 1))
    r = p.solve()
    m = p.material
    return [Check("Restrained bar heated by ΔT = 50 K", "axial stress σx", "MPa", -m.E * m.alpha * 50.0,
                  float(r.field("Stress XX").mean()), 1e-6, "σ = −EαΔT")]


def enforced_displacement(p) -> list[Check]:
    _rollered_box(p)
    p.add_fixture(2, _at(p, 0, 100.0), "x", kind="displacement", values={"x": 0.1})
    p.generate_mesh(_settings(10.0, 1))
    r = p.solve()
    force = float(r.reactions[r.mesh.group_nodes(f"fea_fixture_{len(p.fixtures) - 1}")].sum(axis=0)[0])
    return [Check("Enforced displacement 0.1 mm", "force to pull the bar", "N", p.material.E * 40 * 20 * 0.1 / 100,
                  force, 1e-6, "F = EAδ/L")]


def self_weight(p) -> list[Check]:
    p.new_shape("box", length=100.0, width=40.0, height=20.0)
    p.add_fixture(2, _at(p, 2, 0.0))
    p.set_material(_material())
    p.set_gravity(True, (0, 0, -1), 9.80665)
    p.generate_mesh(_settings(10.0))
    r = p.solve()
    weight = p.material.density * 100 * 40 * 20 * 1e-9 * 9.80665
    return [Check("Self-weight", "total vertical reaction", "N", weight, float(r.reactions.sum(axis=0)[2]),
                  1e-6, "R = ρgV")]


def bearing(p) -> list[Check]:
    F = 2000.0
    p.new_shape("plate_with_hole")
    hole = [e.tag for e in p.entities(1) if np.allclose(e.centroid[:2], (50.0, 25.0), atol=1e-6)]
    p.add_load("bearing", 1, hole, F, (1, 0, 0))
    p.add_fixture(1, _at(p, 0, 100.0))
    p.set_material(_material())
    p.generate_mesh(_settings(3.0))
    r = p.solve()
    return [Check("Bearing load on a hole (2D)", "total reaction in x", "N", -F, float(r.reactions.sum(axis=0)[0]),
                  1e-6, "ΣR = −F")]


def two_materials(p) -> list[Check]:
    """Two bonded blocks of different stiffness pulled end to end (springs in series). With
    nu = 0 neither piece contracts sideways, so the bond adds no stress and the 1D answer is exact."""
    from .materials import Material

    L1, L2, b, h, F = 50.0, 50.0, 40.0, 20.0, 8000.0
    soft = Material("E = 70 GPa, nu = 0", E=70e3, nu=0.0, yield_strength=100)
    stiff = Material("E = 200 GPa, nu = 0", E=200e3, nu=0.0, yield_strength=250)
    p.new_shape("bonded_blocks", length1=L1, length2=L2, width=b, height=h)
    for axis in range(3):
        p.add_fixture(2, _at(p, axis, 0.0), kind="roller")
    p.add_load("force", 2, _at(p, 0, L1 + L2), F, (1, 0, 0))
    p.set_material(soft)
    p.assign_material([max(p.bodies(), key=lambda e: e.centroid[0]).tag], stiff)
    p.generate_mesh(_settings(10.0, 1))
    r = p.solve()
    A, x = b * h, r.mesh.nodes[:, 0]
    d1 = F * L1 / (soft.E * A)
    ref = "δ = FL₁/(E₁A) + FL₂/(E₂A)"
    return [Check("Two materials in series", "displacement at the bond", "mm", d1,
                  float(r.displacement[np.abs(x - L1) < 1e-9, 0].mean()), 1e-6, ref),
            Check("Two materials in series", "end displacement", "mm", d1 + F * L2 / (stiff.E * A),
                  float(r.displacement[np.abs(x - L1 - L2) < 1e-9, 0].mean()), 1e-6, ref)]


CASES = [axial_bar, cantilever, plate_with_hole, thick_cylinder, thermal_bar, enforced_displacement,
         self_weight, bearing, two_materials]


def run_all(progress=None) -> list[Check]:
    """Solve every benchmark; ``progress(i, n, name)`` is called before each case."""
    from .gui.project import Project

    checks: list[Check] = []
    p = Project()
    try:
        for i, case in enumerate(CASES):
            if progress is not None:
                progress(i, len(CASES), case.__name__)
            checks.extend(case(p))
    finally:
        p.close()
    return checks


# --------------------------------------------------------------------------- output
def _g(v: float) -> str:
    return f"{v:.6g}"


def format_table(checks: list[Check]) -> str:
    """Plain-text table of the checks."""
    head = ("Case", "Quantity", "Expected", "FEA", "Unit", "Error %", "Limit %", "")
    rows = [(c.case, c.quantity, _g(c.expected), _g(c.computed), c.unit, f"{c.error_percent:.3g}",
             f"{c.tolerance:g}", "ok" if c.passed else "FAIL") for c in checks]
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    line = lambda r: "  ".join(x.ljust(w) for x, w in zip(r, widths)).rstrip()  # noqa: E731
    out = [line(head), "  ".join("-" * w for w in widths), *(line(r) for r in rows)]
    n_fail = sum(not c.passed for c in checks)
    out.append("")
    out.append(f"{len(checks) - n_fail} of {len(checks)} checks passed")
    return "\n".join(out)


def markdown_table(checks: list[Check]) -> str:
    rows = ["| Case | Quantity | Expected | FEA | Unit | Error % | Limit % | Reference |",
            "|---|---|---:|---:|---|---:|---:|---|"]
    for c in checks:
        rows.append(f"| {c.case} | {c.quantity} | {_g(c.expected)} | {_g(c.computed)} | {c.unit} | "
                    f"{c.error_percent:.3g} | {c.tolerance:g} | {c.reference} |")
    return "\n".join(rows)
