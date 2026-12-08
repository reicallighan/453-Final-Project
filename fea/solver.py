r"""Linear-elastic static solver built on the four governing equations.

How each governing equation is used
-----------------------------------
1. **Equilibrium** ``d(sig_xx)/dx + d(tau_yx)/dy + d(tau_zx)/dz + X = 0`` (and y, z).
   The finite-element method enforces it in its weak (virtual-work) form: multiplying by
   a virtual displacement and integrating over each element gives, element by element,
   ``k_e u_e = f_e`` with ``k_e = integral(B^T D B dV)`` and
   ``f_e = integral(N^T [X, Y, Z] dV) + surface tractions`` (from :mod:`fea.boundary_conditions`).
   Summing the elements gives ``K u = F``. After solving, equilibrium is checked
   (a) at every node (``K u - F = 0`` at free nodes), (b) for every element (its nodal forces
   balance: sum of forces = 0, sum of moments = 0), (c) globally (reactions + loads = 0), and
   (d) point-wise inside every element (the strong form above; not exactly zero in FEM,
   it shrinks as the mesh is refined).
2. **Strain-displacement** ``eps_xx = du_x/dx``, ``eps_xy = (du_y/dx + du_x/dy)/2``, ...
   is the matrix ``B``: ``strain = B u_e`` (engineering shear ``gamma = 2 eps``).
3. **Compatibility** (Saint-Venant, six equations) is satisfied automatically because the
   strains come from one continuous displacement field; :meth:`StaticResult.compatibility`
   evaluates all six numerically at every element centre to show it.
4. **Hooke's law** (Form A with the thermal term) gives ``D`` and the stresses; see
   :mod:`fea.constitutive`. Form B is used to check the recovered stresses.

Units: mm, N, MPa. Density in kg/m^3, gravity in m/s^2 (converted to N/mm^3).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import constitutive as cl
from .boundary_conditions import LoadCase
from .elements import quadrature, reference_centroid, shape_derivatives, shape_functions, supported
from .materials import Material
from .mesh.element_types import ElementType
from .mesh.mesh import ElementBlock

__all__ = ["solve_static", "StaticResult", "ElementResults", "FIELDS", "SolverError", "invalid_elements"]

GRAVITY = 9.80665  # m/s^2

#: Result fields available as nodal values (for plots / the GUI).
FIELDS = [
    "Displacement magnitude", "Displacement X", "Displacement Y", "Displacement Z",
    "von Mises stress", "Factor of safety", "Max principal stress (σ1)", "Min principal stress (σ3)",
    "Tresca stress", "Stress XX", "Stress YY", "Stress ZZ", "Stress YZ", "Stress XZ", "Stress XY",
    "Strain XX", "Strain YY", "Strain ZZ", "Strain YZ (γ)", "Strain XZ (γ)", "Strain XY (γ)",
]
_VOIGT = ["XX", "YY", "ZZ", "YZ", "XZ", "XY"]


class SolverError(RuntimeError):
    """The model cannot be solved (e.g. not enough supports, inverted elements)."""


# ---------------------------------------------------------------------------
# element kinematics (governing equation 2)
# ---------------------------------------------------------------------------


def _rule(etype: ElementType) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature for the stiffness matrix: efficient symmetric rules for simplices."""
    if etype.family == "triangle" and etype.order <= 2:
        if etype.order == 1:
            return np.array([[1 / 3, 1 / 3]]), np.array([0.5])
        a, b = 1 / 6, 2 / 3
        return np.array([[a, a], [b, a], [a, b]]), np.full(3, 1 / 6)
    if etype.family == "tetrahedron" and etype.order <= 2:
        if etype.order == 1:
            return np.array([[0.25, 0.25, 0.25]]), np.array([1 / 6])
        a, b = 0.1381966011250105, 0.5854101966249685
        return np.array([[a, a, a], [b, a, a], [a, b, a], [a, a, b]]), np.full(4, 1 / 24)
    return quadrature(etype)


def _jacobian(etype: ElementType, X: np.ndarray, pts: np.ndarray):
    """Shape functions, physical derivatives dN/dx (e, q, a, d) and det J (e, q)."""
    N, dN = shape_functions(etype, pts)                    # (q, a), (q, a, k)
    J = np.einsum("ead,qak->eqdk", X, dN)                   # J[d, k] = dx_d / dxi_k
    det = np.linalg.det(J)
    invJ = np.linalg.inv(J)                                 # invJ[k, d] = dxi_k / dx_d
    dNdx = np.einsum("qak,eqkd->eqad", dN, invJ)
    return N, dNdx, det


def _B(dNdx: np.ndarray, ndim: int) -> np.ndarray:
    """Strain-displacement matrices (governing equation 2), shape (e, q, nv, a*ndim).

    2D rows: [eps_xx, eps_yy, gamma_xy]; 3D rows: [eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy].
    """
    e, q, a, _ = dNdx.shape
    dx, dy = dNdx[..., 0], dNdx[..., 1]
    if ndim == 2:
        B = np.zeros((e, q, 3, a * 2))
        B[:, :, 0, 0::2] = dx                 # eps_xx = du_x/dx
        B[:, :, 1, 1::2] = dy                 # eps_yy = du_y/dy
        B[:, :, 2, 0::2] = dy                 # gamma_xy = du_x/dy + du_y/dx
        B[:, :, 2, 1::2] = dx
        return B
    dz = dNdx[..., 2]
    B = np.zeros((e, q, 6, a * 3))
    B[:, :, 0, 0::3] = dx                     # eps_xx = du_x/dx
    B[:, :, 1, 1::3] = dy                     # eps_yy = du_y/dy
    B[:, :, 2, 2::3] = dz                     # eps_zz = du_z/dz
    B[:, :, 3, 1::3] = dz                     # gamma_yz = du_y/dz + du_z/dy
    B[:, :, 3, 2::3] = dy
    B[:, :, 4, 0::3] = dz                     # gamma_xz = du_x/dz + du_z/dx
    B[:, :, 4, 2::3] = dx
    B[:, :, 5, 0::3] = dy                     # gamma_xy = du_x/dy + du_y/dx
    B[:, :, 5, 1::3] = dx
    return B


def invalid_elements(mesh) -> dict[str, np.ndarray]:
    """Elements whose Jacobian determinant is <= 0 at a stiffness integration point or a node.

    Returns {block name: element indices}; empty dict if the mesh is valid. Curved
    second-order elements against small or faceted surface features can fold over.
    """
    ndim = mesh.dim if mesh.dim == 3 else 2
    out = {}
    for blk in mesh.domain_blocks():
        if not supported(blk.etype):
            continue
        pts, _ = _rule(blk.etype)
        nodes = np.asarray(blk.etype.local_coords, dtype=float)[:, : blk.etype.dim]
        check = np.vstack([pts, nodes])
        bad = []
        for sl in _chunks(len(blk), len(check) * blk.etype.num_nodes * 9):
            X = mesh.nodes[blk.connectivity[sl]][:, :, :ndim]
            _, dN = shape_functions(blk.etype, check)
            det = np.linalg.det(np.einsum("ead,qak->eqdk", X, dN))
            scale = np.abs(det).max(axis=1, keepdims=True) + 1e-300
            bad.append(np.flatnonzero((det <= 1e-12 * scale).any(axis=1)) + sl.start)
        idx = np.concatenate(bad) if bad else np.zeros(0, dtype=int)
        if idx.size:
            out[blk.name] = idx
    return out


def _chunks(n: int, per_element: int, budget: int = 30_000_000):
    size = max(1, budget // max(per_element, 1))
    for start in range(0, n, size):
        yield slice(start, min(n, start + size))


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------


@dataclass
class ElementResults:
    """Gauss-point results of one element block."""

    block: ElementBlock
    points: np.ndarray        # (e, q, 3) physical Gauss points
    dV: np.ndarray            # (e, q) volume weights (times thickness in 2D)
    strain: np.ndarray        # (e, q, 6) full 3D strain, engineering shear
    stress: np.ndarray        # (e, q, 6) full 3D stress
    material_index: np.ndarray | None = None   # (e,) index into StaticResult.materials (None: all 0)

    def material_indices(self) -> np.ndarray:
        if self.material_index is None:
            return np.zeros(len(self.block), dtype=np.int64)
        return self.material_index

    @property
    def volume(self) -> np.ndarray:
        return self.dV.sum(axis=1)


@dataclass
class StaticResult:
    """Displacements, strains, stresses, reactions and the equilibrium / compatibility checks."""

    load_case: LoadCase
    material: Material
    plane: str | None                    # "stress" / "strain" for 2D, None for 3D
    displacement: np.ndarray             # (n_nodes, ndim)
    reactions: np.ndarray                # (n_nodes, ndim)
    applied: np.ndarray                  # (n_nodes, ndim) all external nodal forces (loads + body + thermal)
    elements: list[ElementResults]
    nodal_strain: np.ndarray             # (n_nodes, 6)
    nodal_stress: np.ndarray             # (n_nodes, 6)
    checks: dict = field(default_factory=dict)
    K: sp.csr_matrix | None = None
    gravity: tuple[float, ...] | None = None
    body_force: np.ndarray | None = None
    alpha: float = 0.0
    delta_T: float = 0.0
    materials: list = field(default_factory=list)   # all materials, [0] = ``material``
    alphas: list = field(default_factory=list)      # thermal expansion used for each of them
    #: several materials: nodal stress / strain averaged over each material's own elements,
    #: (n_materials, n_nodes, 6) (zero at nodes outside it). Where materials meet,
    #: ``nodal_stress`` takes the material with the larger von Mises stress.
    material_stress: np.ndarray | None = None
    material_strain: np.ndarray | None = None
    #: internal nodal forces sum_e integral(B^T sig dV), (n_nodes, ndim): at every node they equal
    #: the loads, body forces and reactions there (no thermal forces). Used for beam resultants.
    internal_forces: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.materials:
            self.materials = [self.material]
        if not self.alphas:
            self.alphas = [self.alpha] * len(self.materials)

    @property
    def mesh(self):
        return self.load_case.mesh

    @property
    def ndim(self) -> int:
        return self.load_case.ndim

    # ------------------------------------------------------------------ derived nodal fields
    @property
    def displacement_magnitude(self) -> np.ndarray:
        return np.linalg.norm(self.displacement, axis=1)

    @property
    def von_mises(self) -> np.ndarray:
        return cl.von_mises(self.nodal_stress)

    @property
    def principal(self) -> np.ndarray:
        return cl.principal_stresses(self.nodal_stress)

    @property
    def tresca(self) -> np.ndarray:
        return cl.tresca(self.nodal_stress)

    @property
    def factor_of_safety(self) -> np.ndarray:
        """Yield strength / von Mises stress. With several materials, each is checked against
        its own stress (averaged over its own elements); where they meet, the lower factor."""
        if self.material_stress is None:
            return cl.factor_of_safety(self.nodal_stress, self.nodal_yield_strength)
        fos = np.full(self.mesh.n_nodes, np.inf)
        for i, (m, nodes) in enumerate(zip(self.materials, self.region_nodes())):
            fos[nodes] = np.minimum(fos[nodes], cl.factor_of_safety(self.material_stress[i, nodes],
                                                                   m.yield_strength))
        return fos

    def material_nodal_stress(self, index: int) -> np.ndarray:
        """(n_nodes, 6) nodal stress of material ``index`` (its own elements only)."""
        return self.nodal_stress if self.material_stress is None else self.material_stress[index]

    def material_field(self, name: str, index: int) -> np.ndarray:
        """A nodal field as seen from material ``index``: at a node where materials meet, the
        value of that material's side (stress jumps there). Same as :meth:`field` for one material."""
        if self.material_stress is None or name.startswith("Displacement"):
            return self.field(name)
        stress, strain = self.material_stress[index], self.material_strain[index]
        if name == "von Mises stress":
            return cl.von_mises(stress)
        if name == "Factor of safety":
            return cl.factor_of_safety(stress, self.materials[index].yield_strength)
        if name.startswith("Max principal"):
            return cl.principal_stresses(stress)[:, 0]
        if name.startswith("Min principal"):
            return cl.principal_stresses(stress)[:, 2]
        if name == "Tresca stress":
            return cl.tresca(stress)
        if name.startswith("Stress "):
            return stress[:, _VOIGT.index(name.split()[1])]
        if name.startswith("Strain "):
            return strain[:, _VOIGT.index(name.split()[1])]
        raise KeyError(f"unknown field {name!r}; choose from {', '.join(FIELDS)}")

    def region_nodes(self) -> list[np.ndarray]:
        """For each material in :attr:`materials`: the nodes of its elements."""
        out = [np.zeros(0, dtype=np.int64) for _ in self.materials]
        for er in self.elements:
            idx = er.material_indices()
            for i in np.unique(idx):
                out[i] = np.union1d(out[i], er.block.connectivity[idx == i].ravel())
        return out

    @property
    def nodal_yield_strength(self) -> np.ndarray:
        """Yield strength at each node (MPa). Where materials meet, the lower one."""
        sy = np.full(self.mesh.n_nodes, np.inf)
        for m, nodes in zip(self.materials, self.region_nodes()):
            sy[nodes] = np.minimum(sy[nodes], m.yield_strength)
        sy[~np.isfinite(sy)] = self.material.yield_strength
        return sy

    def field(self, name: str) -> np.ndarray:
        """Nodal values of a result field (see :data:`FIELDS`)."""
        if name == "Displacement magnitude":
            return self.displacement_magnitude
        if name.startswith("Displacement "):
            i = "XYZ".index(name[-1])
            return self.displacement[:, i] if i < self.ndim else np.zeros(self.mesh.n_nodes)
        if name == "von Mises stress":
            return self.von_mises
        if name == "Factor of safety":
            return self.factor_of_safety
        if name.startswith("Max principal"):
            return self.principal[:, 0]
        if name.startswith("Min principal"):
            return self.principal[:, 2]
        if name == "Tresca stress":
            return self.tresca
        if name.startswith("Stress "):
            return self.nodal_stress[:, _VOIGT.index(name.split()[1])]
        if name.startswith("Strain "):
            return self.nodal_strain[:, _VOIGT.index(name.split()[1])]
        raise KeyError(f"unknown field {name!r}; choose from {', '.join(FIELDS)}")

    def available_fields(self) -> list[str]:
        if self.ndim == 3:
            return list(FIELDS)
        drop = {"Displacement Z", "Stress YZ", "Stress XZ", "Strain YZ (γ)", "Strain XZ (γ)"}
        if self.plane == "stress":
            drop.add("Stress ZZ")
        else:
            drop.add("Strain ZZ")
        return [f for f in FIELDS if f not in drop]

    @staticmethod
    def field_unit(name: str) -> str:
        if name.startswith("Displacement"):
            return "mm"
        if name == "Factor of safety" or name.startswith("Strain"):
            return ""
        return "MPa"

    # ------------------------------------------------------------------ peaks
    def peak(self, name: str) -> tuple[float, int]:
        """(value, node index) of the maximum of a field (minimum for factor of safety)."""
        v = self.field(name)
        i = int(np.argmin(v) if name == "Factor of safety" else np.argmax(np.abs(v)))
        return float(v[i]), i

    @property
    def max_von_mises_gauss(self) -> float:
        return float(max(cl.von_mises(er.stress).max() for er in self.elements))

    # ------------------------------------------------------------------ checks (equations 1 and 3)
    def compatibility(self, h: float = 1e-3) -> dict:
        """Evaluate the Saint-Venant compatibility equations at each element centre.

        Returns ``{"max_residual": r, "per_equation": [...], "equations": n}`` with residuals
        made dimensionless by ``max|strain| / element_size^2``. 2D models check the in-plane
        equation (3) only (plane stress satisfies the out-of-plane ones only approximately).
        """
        return _compatibility_check(self, h)

    def summary(self) -> str:
        m = self.material
        names = ", ".join(x.name for x in self.materials)
        lines = [f"Static solution: {self.mesh.n_nodes} nodes, {self.mesh.n_elements} elements, "
                 f"{self.load_case.n_dofs} dofs ({self.ndim}D"
                 + (f", plane {self.plane}, thickness {self.load_case.thickness:g} mm" if self.ndim == 2 else "")
                 + (f"), material {m.name}" if len(self.materials) == 1 else f"), materials {names}")]
        if self.gravity is not None:
            dens = ", ".join(f"{x.density:g}" for x in self.materials)
            lines.append(f"  gravity {tuple(self.gravity)} m/s^2 (density {dens} kg/m^3)")
        dmax, dn = self.peak("Displacement magnitude")
        vmax, vn = self.peak("von Mises stress")
        fos, fn = self.peak("Factor of safety")
        at = ", ".join(f"{x:.4g}" for x in self.mesh.nodes[dn, : self.ndim])
        lines.append(f"  max displacement   {dmax:.6g} mm at node {dn} ({at})")
        lines.append(f"  max von Mises      {vmax:.6g} MPa (nodal), {self.max_von_mises_gauss:.6g} MPa (Gauss points)")
        p = self.principal
        lines.append(f"  principal stress   sig1 max {p[:, 0].max():.6g} MPa, sig3 min {p[:, 2].min():.6g} MPa; "
                     f"Tresca max {self.tresca.max():.6g} MPa")
        sy = ", ".join(f"{x.yield_strength:g}" for x in self.materials)
        lines.append(f"  factor of safety   {fos:.4g} (yield {sy} MPa, von Mises)"
                     + ("  <-- YIELDS" if fos < 1 else ""))
        R = self.reactions.sum(axis=0)
        F = self.applied.sum(axis=0)
        lines.append("  reactions sum      (" + ", ".join(f"{x:.6g}" for x in R) + ") N; applied ("
                     + ", ".join(f"{x:.6g}" for x in F) + ") N")
        c = self.checks
        lines.append("  equilibrium checks (governing equation 1):")
        lines.append(f"    global  |sum R + sum F| / |F|          = {c['global']:.2e}")
        lines.append(f"    nodes   max |K u - F| at free nodes / |F| = {c['nodal']:.2e}")
        lines.append(f"    elements max |sum f_e| / |f_e|          = {c['element_force']:.2e}, "
                     f"moments {c['element_moment']:.2e}")
        lines.append(f"    interior (strong form, -> 0 with refinement) = {c['interior']:.2e}")
        lines.append(f"  Hooke's law Form A vs Form B round trip     = {c['hooke']:.2e}")
        comp = self.compatibility()
        lines.append(f"  compatibility (governing equation 3, {comp['equations']} eq.) max residual = "
                     f"{comp['max_residual']:.2e}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------


def solve_static(load_case: LoadCase, material: Material, *, plane: str = "stress",
                 gravity: tuple[float, ...] | None = None, body_force=None,
                 alpha: float = 0.0, delta_T: float = 0.0,
                 materials: dict[int, Material] | None = None) -> StaticResult:
    """Solve the linear-elastic static problem.

    Parameters
    ----------
    load_case : supports and loads on a mesh (:class:`~fea.boundary_conditions.LoadCase`).
    material : isotropic linear-elastic material (E, nu, yield strength; density for gravity).
    plane : 2D only, ``"stress"`` (thin plate, sig_zz = 0) or ``"strain"`` (eps_zz = 0).
    gravity : acceleration vector in m/s^2, e.g. ``(0, -9.81)`` or ``(0, 0, -9.81)``; the body
        force ``[X, Y, Z] = rho * g`` of governing equation 1.
    body_force : additional body force ``[X, Y, Z]`` in N/mm^3.
    alpha, delta_T : thermal expansion coefficient (1/K) of ``material`` and uniform temperature
        change (K) for the thermal strain of Hooke's law (default 0: no thermal load).
    materials : optional ``{entity tag: Material}``: the elements of that volume (2D: surface)
        get this material instead of ``material``. With a temperature change each of them uses
        its own thermal expansion ``alpha``. Bodies must share their faces (one mesh) to be
        bonded together.
    """
    lc = load_case
    mesh = lc.mesh
    ndim = lc.ndim
    if ndim == 2:
        if plane not in ("stress", "strain"):
            raise ValueError("plane must be 'stress' or 'strain'")
        thick = lc.thickness
    else:
        plane = None
        thick = 1.0
    # every material of the model ([0] = the main one), then keep only those some element uses
    # (a main material that every body replaces is not part of the model)
    blocks = mesh.domain_blocks()
    mats = [material]
    for m in (materials or {}).values():
        if m not in mats:
            mats.append(m)
    mat_index = []
    for blk in blocks:
        idx = np.zeros(len(blk), dtype=np.int64)
        for tag, m in (materials or {}).items():
            idx[blk.entity_tags == int(tag)] = mats.index(m)
        mat_index.append(idx)
    in_use = sorted(set(np.concatenate(mat_index).tolist())) if mat_index and len(mats) > 1 else [0]
    if in_use != list(range(len(mats))):
        renumber = np.zeros(len(mats), dtype=np.int64)
        renumber[in_use] = np.arange(len(in_use))
        mats = [mats[i] for i in in_use]
        mat_index = [renumber[idx] for idx in mat_index]
    material = mats[0]
    alphas = []
    for i, m in enumerate(mats):
        if i == 0 and in_use[0] == 0:
            alphas.append(float(alpha))                 # the main material: the alpha given
        elif delta_T and m.alpha is None:
            raise ValueError(f"{m.name} has no thermal expansion coefficient, so a temperature "
                             "change cannot be applied")
        else:
            alphas.append(float(m.alpha or 0.0) if delta_T else 0.0)
    b_extra = np.zeros(ndim)
    if body_force is not None:
        b_extra += _vec(body_force, ndim, "body_force")
    g = _vec(gravity, ndim, "gravity") if gravity is not None else None
    Ds, sig0s, bs = [], [], []
    for m, a in zip(mats, alphas):
        if ndim == 2:
            Ds.append(cl.stiffness_plane_stress(m.E, m.nu) if plane == "stress"
                      else cl.stiffness_plane_strain(m.E, m.nu))
            # stress at zero strain (thermal), in-plane components [xx, yy, xy]
            sig0s.append(cl.complete_2d(np.zeros(3), m.E, m.nu, plane, a, delta_T)[1][[0, 1, 5]])
        else:
            Ds.append(cl.stiffness_3d(m.E, m.nu))
            sig0s.append(cl.hooke_stress(np.zeros(6), m.E, m.nu, a, delta_T))
        bm = b_extra.copy()
        if g is not None:
            if m.density is None:
                raise ValueError(f"{m.name} has no density, so gravity cannot be applied")
            bm += g * m.weight_density(1.0)        # rho [kg/m^3] * g [m/s^2] * 1e-9 -> N/mm^3
        bs.append(bm)
    Ds, sig0s, bs = np.array(Ds), np.array(sig0s), np.array(bs)
    b = bs[0]

    for blk in blocks:
        if not supported(blk.etype):
            raise SolverError(f"element type {blk.name} is not supported by the solver "
                              "(use tetrahedra/hexahedra/triangles/quadrilaterals)")
    # ---- step through the elements: stiffness k_e and element load vectors f_e
    n_dofs = lc.n_dofs
    rows, cols, vals = [], [], []
    f_body = np.zeros(n_dofs)
    nv = Ds.shape[1]
    for blk, midx in zip(blocks, mat_index):
        et = blk.etype
        pts, w = _rule(et)
        ndof_e = et.num_nodes * ndim
        dofs_all = (blk.connectivity[:, :, None] * ndim + np.arange(ndim)).reshape(len(blk), ndof_e)
        for sl in _chunks(len(blk), len(w) * (nv + ndof_e) * ndof_e):
            X = mesh.nodes[blk.connectivity[sl]][:, :, :ndim]
            N, dNdx, det = _jacobian(et, X, pts)
            if np.any(det <= 0):
                bad = int(np.flatnonzero((det <= 0).any(axis=1))[0]) + sl.start
                raise SolverError(f"{blk.name} element {int(blk.element_tags[bad])} is inverted or degenerate "
                                  "(det J <= 0). Re-mesh (a slightly different element size usually helps); "
                                  "when importing meshes keep fix_orientation=True")
            B = _B(dNdx, ndim)
            dV = det * w * thick
            mi = midx[sl]
            if len(mats) == 1:
                ke = np.einsum("eqvi,vw,eqwj,eq->eij", B, Ds[0], B, dV, optimize=True)
            else:                                           # each element its own material
                ke = np.einsum("eqvi,evw,eqwj,eq->eij", B, Ds[mi], B, dV, optimize=True)
            dofs = dofs_all[sl]
            rows.append(np.repeat(dofs, ndof_e, axis=1).ravel())
            cols.append(np.tile(dofs, (1, ndof_e)).ravel())
            vals.append(ke.ravel())
            fe = np.zeros((X.shape[0], ndof_e))
            if bs.any():                                    # f_e += integral N^T [X, Y, Z] dV
                fe += np.einsum("qa,eq,ed->ead", N, dV, bs[mi]).reshape(-1, ndof_e)
            if sig0s.any():                                 # thermal: f_e -= integral B^T sig0 dV
                fe -= np.einsum("eqvi,ev,eq->ei", B, sig0s[mi], dV)
            if fe.any():
                np.add.at(f_body, dofs.ravel(), fe.ravel())
    K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_dofs, n_dofs)).tocsr()

    # ---- solve K u = F with the supports
    F = lc.load_vector() + f_body
    K_ff, F_f = lc.reduce(K, F)
    with warnings.catch_warnings():
        warnings.simplefilter("error", spla.MatrixRankWarning)
        try:
            # minimum-degree ordering on A^T + A suits the symmetric stiffness matrix (less fill-in)
            u_f = (spla.spsolve(K_ff.tocsc(), F_f, permc_spec="MMD_AT_PLUS_A")
                   if K_ff.shape[0] else np.zeros(0))
        except (spla.MatrixRankWarning, RuntimeError) as exc:
            raise SolverError("the stiffness matrix is singular: the part is not held well enough "
                              "(add fixtures so it cannot slide or rotate as a rigid body)") from exc
    if not np.all(np.isfinite(u_f)):
        raise SolverError("the solution is not finite: the part is not held well enough (add fixtures)")
    u = lc.expand(u_f)
    if K_ff.shape[0]:
        rel = np.linalg.norm(K_ff @ u_f - F_f) / max(np.linalg.norm(F_f), 1e-300)
        if rel > 1e-6:
            raise SolverError(f"the part is not held well enough: it can still slide or rotate as a rigid "
                              f"body (solve residual {rel:.1e}). Add fixtures.")
    # reactions = K u - F at the supports (F includes body-force/thermal parts there too)
    # (supports may act along any direction, so take whole nodes: at an unconstrained
    # node K u - F is zero anyway)
    reactions = (K @ u - F).reshape(-1, ndim)
    reactions[~lc.constrained_node_mask()] = 0.0
    applied = F.reshape(-1, ndim)

    # ---- recover strains (eq. 2) and stresses (eq. 4, Form A) per element
    U = u.reshape(-1, ndim)
    elements = []
    nm = len(mats)
    # summed per material, so stresses are not averaged across a bond (they jump there)
    m_strain = np.zeros((nm, mesh.n_nodes, 6))
    m_stress = np.zeros((nm, mesh.n_nodes, 6))
    weight = np.zeros((nm, mesh.n_nodes))
    for blk, midx in zip(blocks, mat_index):
        et = blk.etype
        pts, w = _rule(et)
        X3 = mesh.nodes[blk.connectivity]
        Ue = U[blk.connectivity].reshape(len(blk), -1)
        N, dNdx, det = _jacobian(et, X3[:, :, :ndim], pts)
        strain, stress = _strain_stress_by_material(_B(dNdx, ndim), Ue, midx, mats, alphas, plane, delta_T)
        dV = det * w * thick
        elements.append(ElementResults(blk, np.einsum("qa,ead->eqd", N, X3), dV, strain, stress,
                                       midx if len(mats) > 1 else None))
        # nodal values: evaluate at each element's own nodes, average over the elements sharing a node
        nodes_ref = np.asarray(et.local_coords, dtype=float)[:, : et.dim]
        _, dNdx_n, _ = _jacobian(et, X3[:, :, :ndim], nodes_ref)
        s_n, t_n = _strain_stress_by_material(_B(dNdx_n, ndim), Ue, midx, mats, alphas, plane, delta_T)
        vol = dV.sum(axis=1)[:, None] * np.ones((1, et.num_nodes))
        mi = np.repeat(midx, et.num_nodes)
        conn = blk.connectivity.ravel()
        np.add.at(m_strain, (mi, conn), (s_n * vol[..., None]).reshape(-1, 6))
        np.add.at(m_stress, (mi, conn), (t_n * vol[..., None]).reshape(-1, 6))
        np.add.at(weight, (mi, conn), vol.ravel())
    has = weight > 0
    m_strain[has] /= weight[has][:, None]
    m_stress[has] /= weight[has][:, None]
    if nm == 1:
        nodal_strain, nodal_stress = m_strain[0], m_stress[0]
        m_strain = m_stress = None
    else:
        # one value per node: where materials meet, the side with the larger von Mises stress
        vm = np.where(has, cl.von_mises(m_stress.reshape(-1, 6)).reshape(nm, -1), -1.0)
        pick = np.argmax(vm, axis=0)
        nodes = np.arange(mesh.n_nodes)
        nodal_strain, nodal_stress = m_strain[pick, nodes], m_stress[pick, nodes]

    result = StaticResult(lc, material, plane, U, reactions, applied, elements, nodal_strain,
                          nodal_stress, K=K, gravity=tuple(gravity) if gravity is not None else None,
                          body_force=b if b.any() else None, alpha=alpha, delta_T=delta_T,
                          materials=mats, alphas=alphas, material_stress=m_stress, material_strain=m_strain)
    result.checks = _equilibrium_checks(result, bs)
    return result


def _vec(v, ndim: int, what: str) -> np.ndarray:
    a = np.asarray(v, dtype=float).ravel()
    if a.size == 3 and ndim == 2:
        if a[2] != 0:
            raise ValueError(f"{what}: a 2D model has no z component")
        a = a[:2]
    if a.size != ndim:
        raise ValueError(f"{what}: expected {ndim} components, got {a.size}")
    return a


def _strain_stress(B, Ue, material, plane, alpha, dT):
    """Full 3D strain and stress (e, q, 6) from B and element displacements."""
    e2 = np.einsum("eqvi,ei->eqv", B, Ue)          # governing equation 2
    if plane is None:
        return e2, cl.hooke_stress(e2, material.E, material.nu, alpha, dT)     # equation 4, Form A
    return cl.complete_2d(e2, material.E, material.nu, plane, alpha, dT)


def _strain_stress_by_material(B, Ue, midx, mats, alphas, plane, dT):
    """:func:`_strain_stress` for elements of several materials (``midx``: index per element)."""
    if len(mats) == 1:
        return _strain_stress(B, Ue, mats[0], plane, alphas[0], dT)
    strain = stress = None
    for i in np.unique(midx):
        sel = midx == i
        s, t = _strain_stress(B[sel], Ue[sel], mats[i], plane, alphas[i], dT)
        if strain is None:
            strain = np.zeros((len(midx),) + s.shape[1:])
            stress = np.zeros((len(midx),) + t.shape[1:])
        strain[sel], stress[sel] = s, t
    return strain, stress


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------


def _equilibrium_checks(res: StaticResult, bs) -> dict:
    lc, ndim, mesh = res.load_case, res.ndim, res.mesh
    u = res.displacement.ravel()
    F = res.applied.ravel()
    Fscale = max(np.abs(F).sum(), np.abs(res.reactions).sum(), 1e-300)
    # (c) global balance: reactions + applied loads = 0
    glob = float(np.linalg.norm(res.reactions.sum(axis=0) + res.applied.sum(axis=0)) / Fscale)
    # (a) every free node: internal force K u equals the external force
    r = res.K @ u - F
    free = np.flatnonzero(np.repeat(~lc.constrained_node_mask(), ndim))   # dofs of unsupported nodes
    nodal = float(np.abs(r[free]).max() / max(np.abs(F).max(), np.abs(res.reactions).max(), 1e-300)) if free.size else 0.0
    # (b) every element: its internal nodal forces f_e = integral B^T sig dV balance
    worst_f = worst_m = 0.0
    f_int = np.zeros((mesh.n_nodes, ndim))
    for er in res.elements:
        et, conn = er.block.etype, er.block.connectivity
        pts, w = _rule(et)
        X = mesh.nodes[conn][:, :, :ndim]
        N, dNdx, det = _jacobian(et, X, pts)
        B = _B(dNdx, ndim)
        sig = er.stress if ndim == 3 else er.stress[..., [0, 1, 5]]
        # Forces on the element: nodal forces from its neighbours (f_e - fb_e) plus the body force
        # (sum of fb_e). Their sum, and their moment, reduce to those of f_e alone, because
        # sum_a N_a = 1 and sum_a x_a N_a = x (isoparametric). So f_e must balance by itself.
        total = np.einsum("eqvi,eqv,eq->ei", B, sig, er.dV).reshape(len(conn), -1, ndim)
        np.add.at(f_int, conn, total)
        scale = np.abs(total).sum(axis=(1, 2)) + 1e-300
        worst_f = max(worst_f, float((np.linalg.norm(total.sum(axis=1), axis=1) / scale).max()))
        Xc = mesh.nodes[conn][:, :, :ndim] - mesh.nodes[conn][:, :1, :ndim]
        if ndim == 2:
            mom = Xc[..., 0] * total[..., 1] - Xc[..., 1] * total[..., 0]
            m = np.abs(mom.sum(axis=1))
        else:
            m = np.linalg.norm(np.cross(Xc, total).sum(axis=1), axis=1)
        size = np.linalg.norm(Xc, axis=2).max(axis=1) + 1e-300
        worst_m = max(worst_m, float((m / (scale * size)).max()))
    res.internal_forces = f_int
    # (d) point-wise strong form inside the elements
    interior = _interior_residual(res, bs)
    # Hooke's law: Form B applied to the Form A stresses gives back the strains
    hooke = 0.0
    for er in res.elements:
        idx = er.material_indices()
        back = np.zeros_like(er.stress)
        for i in np.unique(idx):
            m = res.materials[i]
            back[idx == i] = cl.hooke_strain(er.stress[idx == i], m.E, m.nu, res.alphas[i], res.delta_T)
        if res.plane == "stress":
            back[..., 2] = er.strain[..., 2]
        scale = np.abs(er.strain).max() + 1e-300
        hooke = max(hooke, float(np.abs(back - er.strain).max() / scale))
    return {"global": glob, "nodal": nodal, "element_force": worst_f, "element_moment": worst_m,
            "interior": interior, "hooke": hooke}


def _field_at(res: StaticResult, er: ElementResults, xi: np.ndarray, what: str) -> np.ndarray:
    """Strain or stress (e, 6) at reference point xi of every element of a block."""
    et, conn = er.block.etype, er.block.connectivity
    ndim = res.ndim
    X = res.mesh.nodes[conn][:, :, :ndim]
    _, dNdx, _ = _jacobian(et, X, xi[None, :])
    Ue = res.displacement[conn].reshape(len(conn), -1)
    s, t = _strain_stress_by_material(_B(dNdx, ndim), Ue, er.material_indices(), res.materials, res.alphas,
                                      res.plane, res.delta_T)
    return (s if what == "strain" else t)[:, 0, :]


def _reference_gradient(res, er, xi0, what, h):
    """d f / d xi (e, 6, d) and d2 f / d xi d xi (e, 6, d, d) by central differences."""
    d = len(xi0)
    f0 = _field_at(res, er, xi0, what)
    grad = np.zeros(f0.shape + (d,))
    hess = np.zeros(f0.shape + (d, d))
    I = np.eye(d) * h
    for i in range(d):
        fp = _field_at(res, er, xi0 + I[i], what)
        fm = _field_at(res, er, xi0 - I[i], what)
        grad[..., i] = (fp - fm) / (2 * h)
        hess[..., i, i] = (fp - 2 * f0 + fm) / h ** 2
        for j in range(i + 1, d):
            fpp = _field_at(res, er, xi0 + I[i] + I[j], what)
            fpm = _field_at(res, er, xi0 + I[i] - I[j], what)
            fmp = _field_at(res, er, xi0 - I[i] + I[j], what)
            fmm = _field_at(res, er, xi0 - I[i] - I[j], what)
            hess[..., i, j] = hess[..., j, i] = (fpp - fpm - fmp + fmm) / (4 * h ** 2)
    return f0, grad, hess


def _physical_derivatives(res, er, xi0, grad, hess=None):
    """Convert reference-coordinate derivatives to x, y, z derivatives at xi0."""
    et, conn = er.block.etype, er.block.connectivity
    d = res.ndim
    X = res.mesh.nodes[conn][:, :, :d]
    _, dN = shape_functions(et, xi0[None, :])
    J = np.einsum("ead,ak->edk", X, dN[0])
    Jinv = np.linalg.inv(J)                                    # dxi_k/dx_d
    gx = np.einsum("efk,ekd->efd", grad, Jinv)                 # df/dx_d
    if hess is None:
        return gx, None
    # d2x/dxi_k dxi_l for the (possibly curved) element geometry
    d2x = np.zeros((len(conn), d, d, d))
    for k in range(d):
        for l in range(d):
            orders = [0] * d
            orders[k] += 1
            orders[l] += 1
            d2N = shape_derivatives(et, xi0[None, :], tuple(orders))[0]
            d2x[:, :, k, l] = np.einsum("ead,a->ed", X, d2N)
    corrected = hess - np.einsum("efm,emkl->efkl", gx, d2x)   # H_xi f - sum_m df/dx_m H_xi x_m
    hx = np.einsum("eka,efkl,elb->efab", Jinv, corrected, Jinv)
    return gx, hx


def _interior_residual(res: StaticResult, bs: np.ndarray, h: float = 1e-3) -> float:
    """max over elements of |div(sigma) + b| * size / max|sigma| at the element centres."""
    d = res.ndim
    smax = max(float(np.abs(er.stress).max()) for er in res.elements) + 1e-300
    worst = 0.0
    for er in res.elements:
        et = er.block.etype
        xi0 = reference_centroid(et)[:d]
        f0 = _field_at(res, er, xi0, "stress")
        g = np.zeros(f0.shape + (d,))
        for i in range(d):
            step = np.eye(d)[i] * h
            g[..., i] = (_field_at(res, er, xi0 + step, "stress") - _field_at(res, er, xi0 - step, "stress")) / (2 * h)
        gx, _ = _physical_derivatives(res, er, xi0, g)
        # stress tensor components sigma_ij from Voigt [xx, yy, zz, yz, xz, xy]
        idx = [[0, 5, 4], [5, 1, 3], [4, 3, 2]]
        div = np.stack([sum(gx[:, idx[i][j], j] for j in range(d)) for i in range(d)], axis=1) \
            + np.asarray(bs)[er.material_indices()]
        size = er.volume ** (1.0 / d)
        worst = max(worst, float((np.linalg.norm(div, axis=1) * size / smax).max()))
    return worst


def _compatibility_check(res: StaticResult, h: float) -> dict:
    d = res.ndim
    emax = max(float(np.abs(er.strain).max()) for er in res.elements) + 1e-300
    worst = np.zeros(6 if d == 3 else 1)
    for er in res.elements:
        et = er.block.etype
        xi0 = reference_centroid(et)[:d]
        _, grad, hess = _reference_gradient(res, er, xi0, "strain", h)
        _, H = _physical_derivatives(res, er, xi0, grad, hess)     # H[e, comp, a, b] = d2 eps_comp / dx_a dx_b
        # tensor strains: eps_ij = gamma_ij / 2 for shear
        exx, eyy, ezz = H[:, 0], H[:, 1], H[:, 2]
        eyz, exz, exy = H[:, 3] / 2, H[:, 4] / 2, H[:, 5] / 2
        x, y, z = 0, 1, 2
        eqs = [exx[:, y, y] + eyy[:, x, x] - 2 * exy[:, x, y]]                       # (3) in your sheet
        if d == 3:
            eqs = [
                eyy[:, z, z] + ezz[:, y, y] - 2 * eyz[:, y, z],                          # (1)
                ezz[:, x, x] + exx[:, z, z] - 2 * exz[:, z, x],                          # (2)
                exx[:, y, y] + eyy[:, x, x] - 2 * exy[:, x, y],                          # (3)
                exx[:, y, z] + eyz[:, x, x] - exy[:, z, x] - exz[:, y, x],               # (4)
                eyy[:, z, x] + exz[:, y, y] - eyz[:, y, x] - exy[:, z, y],               # (5)
                ezz[:, x, y] + exy[:, z, z] - eyz[:, z, x] - exz[:, z, y],               # (6)
            ]
        size2 = er.volume ** (2.0 / d)
        for k, r in enumerate(eqs):
            worst[k] = max(worst[k], float((np.abs(r) * size2 / emax).max()))
    return {"max_residual": float(worst.max()), "per_equation": worst.tolist(), "equations": len(worst)}
