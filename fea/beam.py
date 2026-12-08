"""Beam results of a solid model: shear force, bending moment and the beam stresses and strains.

The model is a solid, so it has no beam elements to read these from. They are found the way a
hand calculation finds them: cut the part across its long axis and look at one side of the cut.

* **Beam axis**: the longest side of the model's bounding box (as in the graph window).
* **Internal forces**: at every node the solver's internal force ``sum_e integral(B^T sig dV)``
  equals the external force there (loads, body forces and reactions). The force that the near
  side of a cut exerts on the far side therefore balances all the nodal forces beyond the cut:
  ``F(s) = -sum f_n`` over nodes with ``x_axis > s``, and the moment about the centroid ``c`` of
  the cross-section is ``M(s) = -sum (x_n - c) x f_n``. Equilibrium makes this exact for the
  nodal forces; loads spread over a face are split between the two sides at the node nearest
  the cut, as in any FE model.
* **Shear force** V: the part of ``F`` across the axis (its size). **Bending moment** M: the
  part of ``M`` about axes across the beam (its size; the twist about the axis is torsion).
  In 2D the moment is the one about z.
* **Bending stress**: the normal stress along the axis (sigma_xx for an X beam), largest size.
  It includes any axial (N/A) part. **Transverse shear stress**: the shear stress on the
  cross-section, sqrt(tau_xy^2 + tau_xz^2) for an X beam. **Axial strain**: eps_xx for an X beam.
  **Shear strain**: the largest engineering shear strain at a point, gamma_max = eps1 - eps3.

Nodal (averaged) stresses and strains are used, as in the colour plots; where materials meet,
each material's own value counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constitutive as cl

__all__ = ["BeamSummary", "beam_summary", "internal_forces", "section_resultants"]

AXES = "XYZ"
#: Voigt index of the shear stresses on a cross-section normal to x, y and z
_SHEAR = {0: (5, 4), 1: (5, 3), 2: (4, 3)}


@dataclass(frozen=True)
class BeamSummary:
    """Section resultants along the beam axis and the beam stress/strain maxima (mm, N, MPa)."""

    axis: int                    # 0, 1, 2 = X, Y, Z
    stations: np.ndarray         # cut positions along the axis (mm)
    shear: np.ndarray            # shear force at each cut (N)
    moment: np.ndarray           # bending moment at each cut (N mm)
    axial: np.ndarray            # axial force at each cut (N, + = tension)
    bending_stress: float        # signed: the largest-size normal stress along the axis (MPa)
    bending_stress_node: int
    shear_stress: float          # largest transverse shear stress (MPa, >= 0)
    shear_stress_node: int
    axial_strain: float          # signed
    axial_strain_node: int
    shear_strain: float          # largest gamma_max = eps1 - eps3 (>= 0)
    shear_strain_node: int

    @property
    def axis_name(self) -> str:
        return AXES[self.axis]

    def _peak(self, values: np.ndarray) -> tuple[float, float]:
        if not len(values):
            return 0.0, float("nan")
        k = int(np.argmax(values))
        return float(values[k]), float(self.stations[k])

    @property
    def max_shear(self) -> tuple[float, float]:
        """(largest shear force N, where along the axis mm)."""
        return self._peak(self.shear)

    @property
    def max_moment(self) -> tuple[float, float]:
        """(largest bending moment N mm, where along the axis mm)."""
        return self._peak(self.moment)

    @property
    def bending_stress_field(self) -> str:
        """The result field that shows the bending stress, e.g. "Stress XX"."""
        return "Stress " + 2 * self.axis_name

    @property
    def axial_strain_field(self) -> str:
        return "Strain " + 2 * self.axis_name


def beam_axis(result) -> int:
    """The longest side of the model's bounding box."""
    x = result.mesh.nodes[:, : result.ndim]
    return int(np.argmax(np.ptp(x, axis=0)))


def internal_forces(result) -> np.ndarray:
    """Internal nodal forces ``sum_e integral(B^T sig dV)``, (n_nodes, ndim)."""
    if getattr(result, "internal_forces", None) is not None:
        return result.internal_forces
    from .solver import _B, _jacobian, _rule

    mesh, ndim = result.mesh, result.ndim
    f = np.zeros((mesh.n_nodes, ndim))
    for er in result.elements:
        et, conn = er.block.etype, er.block.connectivity
        pts, _ = _rule(et)
        _, dNdx, _ = _jacobian(et, mesh.nodes[conn][:, :, :ndim], pts)
        sig = er.stress if ndim == 3 else er.stress[..., [0, 1, 5]]
        fe = np.einsum("eqvi,eqv,eq->ei", _B(dNdx, ndim), sig, er.dV).reshape(len(conn), -1, ndim)
        np.add.at(f, conn, fe)
    return f


#: corner-node simplices (tets in 3D, triangles in 2D) that fill each element (Gmsh node order)
_SIMPLICES = {
    "triangle": [(0, 1, 2)],
    "quadrilateral": [(0, 1, 2), (0, 2, 3)],
    "tetrahedron": [(0, 1, 2, 3)],
    "hexahedron": [(0, 6, 1, 2), (0, 6, 2, 3), (0, 6, 3, 7), (0, 6, 7, 4), (0, 6, 4, 5), (0, 6, 5, 1)],
    "prism": [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)],
    "pyramid": [(0, 1, 2, 4), (0, 2, 3, 4)],
}
MAX_STATIONS = 2000          # more cuts than this (fine unstructured meshes): an even selection


def _cut(X: np.ndarray, a: np.ndarray, s: np.ndarray, axis: int):
    """Exact cut of straight simplices by the planes ``x_axis = s``: (size, centroid) of each cut,
    size = area (3D, a triangle or quadrilateral) or length (2D, a segment). ``X`` (k, nv, ndim)
    has its vertices sorted along the axis, ``a`` (k, nv) their axis coordinates."""
    def P(i, j):
        t = np.clip((s - a[:, i]) / np.where(a[:, j] > a[:, i], a[:, j] - a[:, i], 1.0), 0.0, 1.0)
        return X[:, i] + t[:, None] * (X[:, j] - X[:, i])

    across = [d for d in range(X.shape[2]) if d != axis]
    if X.shape[1] == 3:                                          # triangle: a segment
        first = s <= a[:, 1]
        A, B = P(0, 2), np.where(first[:, None], P(0, 1), P(1, 2))
        return np.abs(B[:, across[0]] - A[:, across[0]]), 0.5 * (A + B)

    def tri(p, q, r):
        u, v = q - p, r - p
        area = 0.5 * np.abs(u[:, across[0]] * v[:, across[1]] - u[:, across[1]] * v[:, across[0]])
        return area, (p + q + r) / 3.0

    p02, p03, p13 = P(0, 2), P(0, 3), P(1, 3)
    low, high = tri(P(0, 1), p02, p03), tri(p03, p13, P(2, 3))   # one vertex / three vertices below
    q1, q2 = tri(p02, p03, p13), tri(p02, p13, P(1, 2))          # two below: a quadrilateral
    mid_area = q1[0] + q2[0]
    mid_c = (q1[0][:, None] * q1[1] + q2[0][:, None] * q2[1]) / np.where(mid_area > 0, mid_area, 1.0)[:, None]
    case = np.where(s <= a[:, 1], 0, np.where(s <= a[:, 2], 1, 2))
    area = np.choose(case, [low[0], mid_area, high[0]])
    c = np.where((case == 0)[:, None], low[1], np.where((case == 1)[:, None], mid_c, high[1]))
    return area, c


def _section_centroids(result, axis: int, stations: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Centroid of the cross-section at each station (relative to ``origin``), from the exact cut
    of every element (split into straight simplices) by the plane there."""
    ndim = result.ndim
    nodes = result.mesh.nodes[:, :ndim] - origin
    size = np.zeros(len(stations))
    moment = np.zeros((len(stations), ndim))
    for er in result.elements:
        corners = er.block.connectivity[:, : er.block.etype.num_corner_nodes]
        for simplex in _SIMPLICES.get(er.block.etype.family, []):
            if len(simplex) != ndim + 1:
                continue
            X = nodes[corners[:, simplex]]                            # (e, ndim+1, ndim)
            order = np.argsort(X[:, :, axis], axis=1, kind="stable")
            X = np.take_along_axis(X, order[:, :, None], axis=1)
            a = X[:, :, axis]
            lo = np.searchsorted(stations - origin[axis], a[:, 0], side="right")
            hi = np.searchsorted(stations - origin[axis], a[:, -1], side="left")
            count = np.maximum(hi - lo, 0)
            for chunk in np.array_split(np.arange(len(X)), max(1, int(count.sum()) // 1_000_000 + 1)):
                n = count[chunk]
                if not n.sum():
                    continue
                which = np.repeat(chunk, n)                           # one row per (simplex, cut)
                k = np.repeat(lo[chunk] - np.cumsum(n) + n, n) + np.arange(n.sum())
                A, c = _cut(X[which], a[which], stations[k] - origin[axis], axis)
                np.add.at(size, k, A)
                np.add.at(moment, k, A[:, None] * c)
    out = moment / np.where(size > 0, size, 1.0)[:, None]
    out[:, axis] = stations - origin[axis]
    return out


def section_resultants(result, axis: int | None = None):
    """Cuts across ``axis`` (default: the beam axis) between every two node positions along it
    (on very fine meshes at most :data:`MAX_STATIONS` of them, evenly chosen, and the ten nearest
    each end).

    Returns ``(stations, F, M)``: the cut positions (mm), and the force (N, (n, ndim)) and moment
    about the section centroid (N mm; (n, 3) in 3D, (n,) about z in 2D) that the material
    before each cut exerts on the material beyond it."""
    axis = beam_axis(result) if axis is None else int(axis)
    ndim = result.ndim
    nodes = result.mesh.nodes[:, :ndim]
    origin = 0.5 * (nodes.min(axis=0) + nodes.max(axis=0))       # small lever arms: less round-off
    X = nodes - origin
    f = internal_forces(result)
    order = np.argsort(X[:, axis], kind="stable")
    xs = X[order, axis]
    span = float(xs[-1] - xs[0]) if len(xs) else 0.0
    gaps = np.flatnonzero(np.diff(xs) > 1e-6 * max(span, 1e-300))  # nodes in one plane: no cut
    if len(gaps) > MAX_STATIONS:                                    # keep both ends and an even spread
        keep = np.r_[np.arange(10), np.linspace(0, len(gaps) - 1, MAX_STATIONS).round(), len(gaps) - 10 + np.arange(10)]
        gaps = gaps[np.unique(keep.astype(np.int64))]
    stations = 0.5 * (xs[gaps] + xs[gaps + 1]) + origin[axis]
    mom = np.cross(X, f) if ndim == 3 else X[:, 0] * f[:, 1] - X[:, 1] * f[:, 0]
    # sums over the nodes beyond each cut (suffix sums of the sorted nodes)
    F_beyond = np.cumsum(f[order][::-1], axis=0)[::-1][gaps + 1]
    M_beyond = np.cumsum(mom[order][::-1], axis=0)[::-1][gaps + 1]
    c = _section_centroids(result, axis, stations, origin)
    if ndim == 3:
        M_beyond = M_beyond - np.cross(c, F_beyond)
    else:
        M_beyond = M_beyond - (c[:, 0] * F_beyond[:, 1] - c[:, 1] * F_beyond[:, 0])
    return stations, -F_beyond, -M_beyond


def _largest(values: np.ndarray, signed: bool) -> tuple[float, int]:
    """(value, node) of the largest size over (n_materials, n_nodes) values."""
    if values.size == 0:
        return 0.0, 0
    k = int(np.argmax(np.abs(values)))
    v = float(values.ravel()[k])
    return (v if signed else abs(v)), k % values.shape[-1]


def beam_summary(result) -> BeamSummary:
    """The beam results of ``result`` (cached on it)."""
    cached = getattr(result, "_beam_summary", None)
    if cached is not None:
        return cached
    axis = beam_axis(result)
    ndim = result.ndim
    stations, F, M = section_resultants(result, axis)
    across = [d for d in range(ndim) if d != axis]
    shear = np.linalg.norm(F[:, across], axis=1)
    if ndim == 3:
        moment = np.linalg.norm(M[:, across], axis=1)                # torsion (about the axis) left out
    else:
        moment = np.abs(M)

    # each material's own nodal values (zero at nodes outside it)
    if result.material_stress is not None:
        stress, strain = result.material_stress, result.material_strain
    else:
        stress, strain = result.nodal_stress[None], result.nodal_strain[None]
    sb, nb = _largest(stress[..., axis], signed=True)
    tau = np.sqrt(sum(stress[..., i] ** 2 for i in _SHEAR[axis]))
    ts, nt = _largest(tau, signed=False)
    ea, na = _largest(strain[..., axis], signed=True)
    tensor = strain.copy()
    tensor[..., 3:] *= 0.5                                           # engineering shear -> tensor
    p = cl.principal_stresses(tensor)                                # eigenvalues: principal strains
    gs, ng = _largest(p[..., 0] - p[..., 2], signed=False)

    # F pulls the far side back toward the cut when the beam is in tension: N = -F_axis
    out = BeamSummary(axis, stations, shear, moment, -F[:, axis], sb, nb, ts, nt, ea, na, gs, ng)
    try:
        result._beam_summary = out
    except AttributeError:                                           # a frozen / slotted result
        pass
    return out
