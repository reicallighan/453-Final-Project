r"""Error estimation and mesh-size targets for automatic mesh convergence.

Zienkiewicz-Zhu (ZZ) error estimator
------------------------------------
The finite-element stress ``sig_h`` jumps between elements; the nodal-averaged
("recovered") stress ``sig*`` is smooth and closer to the exact one. The error in each
element is measured in the energy norm::

    eta_e^2 = integral over element of (sig* - sig_h)^T S (sig* - sig_h) dV

with ``S`` the compliance matrix (Hooke's law Form B). The relative error of the whole
solution is ``eta = sqrt(sum eta_e^2 / (sum eta_e^2 + ||u||_E^2))`` where
``||u||_E^2 = integral sig_h^T S sig_h dV`` (twice the strain energy).

New element sizes
-----------------
To reach a target relative error with the error spread evenly over the N elements, each
element may carry ``eta_allowed = target * sqrt((||u||^2 + sum eta^2) / N)``. Since the error
of an element of order p shrinks like h^p, the new size is
``h_new = h * (eta_allowed / eta_e)^(1/p)``, limited to [0.3, 1] x h (a convergence study only
refines) and to a minimum size (stress singularities at sharp re-entrant corners or point
loads would otherwise refine forever).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import constitutive as cl
from .elements import shape_functions
from .solver import StaticResult, _rule

__all__ = ["ErrorEstimate", "zz_error", "element_sizes", "refined_sizes", "strain_energy",
           "size_field_data", "peak_element_size", "ConvergenceStep", "ConvergenceStudy"]


@dataclass
class ErrorEstimate:
    element_errors: list[np.ndarray]   # eta_e^2 per element, one array per domain block
    energy_norm2: float                # ||u||_E^2 = 2 x strain energy (N mm)
    relative_error: float              # 0..1

    @property
    def total_error2(self) -> float:
        return float(sum(e.sum() for e in self.element_errors))


def strain_energy(result: StaticResult) -> float:
    """Strain energy 1/2 u^T K u (N mm)."""
    u = result.displacement.ravel()
    return float(0.5 * u @ (result.K @ u))


def zz_error(result: StaticResult) -> ErrorEstimate:
    """Zienkiewicz-Zhu error estimate of a static result (see module docs)."""
    S_all = np.array([cl.compliance_3d(m.E, m.nu) for m in result.materials])   # one per material
    errors, norm2 = [], 0.0
    for er in result.elements:
        et = er.block.etype
        pts, _ = _rule(et)
        N, _ = shape_functions(et, pts)
        conn = er.block.connectivity
        if result.material_stress is None:
            nodal = result.nodal_stress[conn]
        else:                             # recover within each element's own material (no smearing at bonds)
            nodal = result.material_stress[er.material_indices()[:, None], conn]
        recovered = np.einsum("qa,eac->eqc", N, nodal)
        diff = recovered - er.stress
        if result.plane == "strain":      # sig_zz is not an independent unknown in plane strain
            diff[..., 2] = 0.0
        S = S_all[er.material_indices()]                  # (e, 6, 6)
        e2 = np.einsum("eqi,eij,eqj,eq->e", diff, S, diff, er.dV)
        norm2 += float(np.einsum("eqi,eij,eqj,eq->", er.stress, S, er.stress, er.dV))
        errors.append(np.maximum(e2, 0.0))
    total = float(sum(e.sum() for e in errors))
    rel = float(np.sqrt(total / (total + norm2))) if total + norm2 > 0 else 0.0
    return ErrorEstimate(errors, norm2, rel)


def element_sizes(result: StaticResult) -> list[np.ndarray]:
    """Current size of every element: mean distance between its corner nodes (mm)."""
    out = []
    for er in result.elements:
        corners = result.mesh.nodes[er.block.corner_connectivity]
        n = corners.shape[1]
        d = [np.linalg.norm(corners[:, i] - corners[:, j], axis=1) for i in range(n) for j in range(i + 1, n)]
        out.append(np.mean(d, axis=0))
    return out


def refined_sizes(result: StaticResult, estimate: ErrorEstimate, target: float, *, h_min: float,
                  h_max: float, max_elements: int, uniform: bool = False,
                  uniform_factor: float = 0.7) -> tuple[list[np.ndarray], int]:
    """New element sizes per domain block, and the predicted number of elements.

    ``uniform=True`` shrinks every element by ``uniform_factor`` instead of using the error.
    """
    dim = result.mesh.dim
    sizes = element_sizes(result)
    n_el = sum(len(s) for s in sizes)
    new = []
    if uniform:
        new = [np.clip(h * uniform_factor, h_min, h_max) for h in sizes]
    else:
        allowed = target * np.sqrt((estimate.energy_norm2 + estimate.total_error2) / max(n_el, 1))
        for h, e2, er in zip(sizes, estimate.element_errors, result.elements):
            p = max(er.block.order, 1)
            eta = np.sqrt(e2)
            with np.errstate(divide="ignore"):
                ratio = np.where(eta > 0, (allowed / np.maximum(eta, 1e-300)) ** (1.0 / p), 2.0)
            new.append(np.clip(h * np.clip(ratio, 0.3, 1.0), h_min, h_max))
    predicted = float(sum(((h / hn) ** dim).sum() for h, hn in zip(sizes, new)))
    if predicted > max_elements:                     # too many elements: scale all sizes up
        scale = (predicted / max_elements) ** (1.0 / dim)
        new = [np.minimum(hn * scale, h_max) for hn in new]
        predicted = float(sum(((h / hn) ** dim).sum() for h, hn in zip(sizes, new)))
    return new, int(round(predicted))


# list-view element codes for Gmsh background size fields (corner nodes only)
LIST_TYPES = {"triangle": ("ST", 3), "quadrilateral": ("SQ", 4), "tetrahedron": ("SS", 4),
              "hexahedron": ("SH", 8), "prism": ("SI", 6)}


def size_field_data(result: StaticResult, sizes: list[np.ndarray]) -> list[tuple[str, int, list[float]]]:
    """Gmsh list-view data (type, count, values) carrying the target sizes on the current mesh.

    Element sizes are averaged to the nodes, so the size field varies smoothly.
    """
    mesh = result.mesh
    nodal = np.zeros(mesh.n_nodes)
    count = np.zeros(mesh.n_nodes)
    for er, h in zip(result.elements, sizes):
        c = er.block.corner_connectivity
        np.add.at(nodal, c.ravel(), np.repeat(h, c.shape[1]))
        np.add.at(count, c.ravel(), 1)
    nodal = nodal / np.maximum(count, 1)
    out = []
    for er in result.elements:
        code, nc = LIST_TYPES[er.block.etype.family]
        c = er.block.corner_connectivity
        xyz = mesh.nodes[c]                                    # (e, nc, 3)
        data = np.concatenate([xyz.transpose(0, 2, 1).reshape(len(c), -1), nodal[c]], axis=1)
        out.append((code, len(c), data.ravel().tolist()))
    return out


@dataclass
class ConvergenceStep:
    iteration: int
    n_nodes: int
    n_elements: int
    dofs: int
    max_displacement: float     # mm
    strain_energy: float        # N mm
    max_von_mises: float        # MPa (nodal; does not converge at stress singularities)
    error_percent: float        # ZZ estimate
    seconds: float
    change_displacement: float | None = None   # relative change vs. previous iteration
    change_energy: float | None = None
    change_von_mises: float | None = None


@dataclass
class ConvergenceStudy:
    steps: list[ConvergenceStep]
    converged: bool
    reason: str
    tolerance: float
    target_error: float
    adaptive: bool

    def table(self) -> str:
        head = (f"{'it':>3} {'elements':>9} {'dofs':>9} {'max |u| mm':>12} {'change':>8} "
                f"{'energy N.mm':>13} {'change':>8} {'max vM MPa':>11} {'change':>8} {'error %':>8} {'s':>6}")
        rows = [head, "-" * len(head)]

        def pct(x):
            return "" if x is None else f"{100 * x:7.2f}%"
        for s in self.steps:
            rows.append(f"{s.iteration:>3} {s.n_elements:>9} {s.dofs:>9} {s.max_displacement:>12.6g} "
                        f"{pct(s.change_displacement):>8} {s.strain_energy:>13.6g} {pct(s.change_energy):>8} "
                        f"{s.max_von_mises:>11.5g} {pct(s.change_von_mises):>8} {s.error_percent:>8.2f} "
                        f"{s.seconds:>6.1f}")
        rows.append("")
        rows.append(("CONVERGED: " if self.converged else "NOT CONVERGED: ") + self.reason)
        return "\n".join(rows)


def peak_element_size(result: StaticResult, node: int, sizes: list[np.ndarray] | None = None) -> float:
    """Smallest size of the elements that touch ``node`` (used to spot stress singularities)."""
    sizes = sizes if sizes is not None else element_sizes(result)
    best = np.inf
    for er, h in zip(result.elements, sizes):
        rows = np.flatnonzero((er.block.connectivity == node).any(axis=1))
        if rows.size:
            best = min(best, float(h[rows].min()))
    return best
