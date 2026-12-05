"""Boundary conditions and loads.

A :class:`LoadCase` collects, for one :class:`~fea.mesh.Mesh`:

* **supports**: fixed (zero) or prescribed displacements on a physical group or node set,
  for all or selected components (``fix``, ``displacement``);
* **point loads**: a force at one node, chosen by a point physical group, by
  coordinates or by node index (``point_load``);
* **distributed loads** on a boundary group: a traction vector, a normal
  pressure, or a total force spread uniformly (``distributed_load``). They are
  converted to consistent nodal forces by integrating ``N_a * t dA`` over the
  boundary elements with their shape functions (line2/3/4 edges in 2D,
  tri3/6/10 and quad4/8/9/16 faces in 3D).

It produces the global load vector and the constrained degrees of freedom, and
helps the solver reduce ``K u = F`` and recover reactions.

Units and conventions
---------------------
Consistent units: mm, N, MPa (N/mm^2), as used by the examples and
:mod:`fea.materials`.

* Degrees of freedom: ``ndim`` per node (2 for planar 2D meshes, 3 for 3D);
  global dof index = ``node * ndim + component`` with component 0, 1, 2 = x, y, z.
* Point loads: force in N.
* Distributed loads: traction / pressure in MPa (force per unit area). In 2D the
  boundary is an edge of a plate of thickness ``LoadCase.thickness``, so the
  load per unit edge length is ``traction * thickness`` (N/mm). With the
  default ``thickness=1`` a 2D traction is simply a line load in N/mm.
* Pressure: positive pressure pushes *into* the body (along the inward normal),
  e.g. internal pressure in a hole pushes the hole wall outwards. The outward
  normal of each boundary edge/face is found from the domain element it belongs to.

Example
-------
>>> from fea import load_mesh                                    # doctest: +SKIP
>>> from fea.boundary_conditions import LoadCase                 # doctest: +SKIP
>>> mesh = load_mesh("examples/geometry/cantilever_quad.geo")    # doctest: +SKIP
>>> lc = LoadCase(mesh, thickness=10.0)                          # doctest: +SKIP
>>> lc.fix("fixed")                       # clamp the left edge  # doctest: +SKIP
>>> lc.point_load((0.0, -500.0), group="tip_top")   # 500 N down at the tip  # doctest: +SKIP
>>> lc.distributed_load("tip", traction=(0.0, -2.0))  # 2 MPa on the tip edge  # doctest: +SKIP
>>> F = lc.load_vector()                   # (ndof,) global forces  # doctest: +SKIP
>>> K_ff, F_f = lc.reduce(K)               # once the stiffness K exists  # doctest: +SKIP
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .mesh.element_types import ElementType
from .mesh.mesh import ElementBlock, Mesh, PhysicalGroup

__all__ = ["LoadCase", "Support", "PointLoad", "DistributedLoad", "facet_shape_functions"]

_COMPONENT_NAMES = "xyz"


def _fmt(v) -> str:
    """Format a vector as '(1, -2.5)'."""
    return "(" + ", ".join(f"{float(x):.6g}" for x in np.ravel(v)) + ")"

# ---------------------------------------------------------------------------
# Shape functions and quadrature for boundary facets (lines and surfaces)
# ---------------------------------------------------------------------------


def _monomial_exponents(etype: ElementType) -> np.ndarray:
    """Polynomial basis (exponents) spanning the shape functions of a facet type."""
    n, p = etype.num_nodes, etype.order
    if etype.family == "line":
        if n != p + 1:
            raise NotImplementedError(f"unsupported line element {etype.name}")
        return np.array([[i] for i in range(n)])
    if etype.family == "triangle":
        if n != (p + 1) * (p + 2) // 2:
            raise NotImplementedError(f"incomplete triangle {etype.name} is not supported")
        return np.array([[i, j] for i in range(p + 1) for j in range(p + 1 - i)])
    if etype.family == "quadrilateral":
        if n == (p + 1) ** 2:  # Lagrange (tensor product): quad4, quad9, quad16
            return np.array([[i, j] for i in range(p + 1) for j in range(p + 1)])
        if n == 8:  # serendipity quad8
            return np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2], [2, 1], [1, 2]])
        raise NotImplementedError(f"unsupported quadrilateral {etype.name}")
    raise NotImplementedError(
        f"{etype.name} is not a boundary facet type (expected line, triangle or quadrilateral)"
    )


@lru_cache(maxsize=None)
def _facet_basis(etype: ElementType) -> tuple[np.ndarray, np.ndarray]:
    """Monomial exponents and inverse Vandermonde matrix (ElementType hashes by Gmsh id)."""
    exps = _monomial_exponents(etype)
    local = np.asarray(etype.local_coords, dtype=float)[:, : exps.shape[1]]
    V = np.prod(local[:, None, :] ** exps[None, :, :], axis=2)  # (nodes, monomials)
    return exps, np.linalg.inv(V)


def facet_shape_functions(etype: ElementType, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shape functions of a boundary facet type and their derivatives.

    Built from Gmsh's own reference node coordinates, so the node order always
    matches the mesh connectivity.

    Parameters
    ----------
    etype : ElementType
        A line, triangle or quadrilateral type (e.g. line3, tri6, quad8).
    points : (q, d) array
        Reference coordinates (d = 1 for lines, 2 for surfaces).

    Returns
    -------
    N : (q, n) array
        ``N[q, a]`` = shape function of node ``a`` at point ``q``.
    dN : (q, n, d) array
        Derivatives with respect to the reference coordinates.
    """
    exps, Vinv = _facet_basis(etype)
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    M = np.prod(pts[:, None, :] ** exps[None, :, :], axis=2)  # (q, m)
    N = M @ Vinv
    d = exps.shape[1]
    dM = np.empty((pts.shape[0], exps.shape[0], d))
    for k in range(d):
        e = exps.copy()
        coef = e[:, k].astype(float)
        e[:, k] = np.maximum(e[:, k] - 1, 0)
        dM[:, :, k] = coef[None, :] * np.prod(pts[:, None, :] ** e[None, :, :], axis=2)
    dN = np.einsum("qmk,ma->qak", dM, Vinv)
    return N, dN


def _quadrature(etype: ElementType, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss points/weights on the Gmsh reference facet (n points per direction)."""
    g, w = np.polynomial.legendre.leggauss(n)
    if etype.family == "line":  # [-1, 1]
        return g[:, None], w
    if etype.family == "quadrilateral":  # [-1, 1]^2
        u, v = np.meshgrid(g, g, indexing="ij")
        wu, wv = np.meshgrid(w, w, indexing="ij")
        return np.column_stack([u.ravel(), v.ravel()]), (wu * wv).ravel()
    if etype.family == "triangle":  # (0,0), (1,0), (0,1): collapsed (Duffy) Gauss rule
        u, v = np.meshgrid(g, g, indexing="ij")
        wu, wv = np.meshgrid(w, w, indexing="ij")
        xi = (1.0 + u) / 2.0
        eta = (1.0 - xi) * (1.0 + v) / 2.0
        weights = wu * wv * (1.0 - xi) / 4.0  # d(xi) d(eta) = (1 - xi)/4 du dv; sum = 1/2
        return np.column_stack([xi.ravel(), eta.ravel()]), weights.ravel()
    raise NotImplementedError(etype.name)


def _reference_centroid(etype: ElementType) -> np.ndarray:
    if etype.family == "triangle":
        return np.array([[1.0 / 3.0, 1.0 / 3.0]])
    return np.zeros((1, 1 if etype.family == "line" else 2))


# local corner-node faces of domain elements (Gmsh corner numbering), used to find the
# domain element that owns each boundary facet (for outward normals)
_ELEMENT_FACETS = {
    "triangle": [(0, 1), (1, 2), (2, 0)],
    "quadrilateral": [(0, 1), (1, 2), (2, 3), (3, 0)],
    "tetrahedron": [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
    "hexahedron": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    "prism": [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    "pyramid": [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Support:
    """Prescribed displacement on a node set (``value`` 0 = fixed)."""

    label: str
    nodes: np.ndarray
    components: tuple[int, ...]
    values: tuple[float, ...]
    kind: str = "axes"             # "axes" (x/y/z), "roller", "hinge" or "direction"
    description: str = ""


@dataclass(frozen=True)
class PointLoad:
    """A force (N) applied at one node."""

    label: str
    node: int
    force: np.ndarray


@dataclass(frozen=True)
class DistributedLoad:
    """A load spread over boundary facets, stored as its consistent nodal forces."""

    label: str
    kind: str                      # "traction", "pressure", "total_force" or "moment"
    nodes: np.ndarray              # (k,) node indices that receive force
    forces: np.ndarray             # (k, ndim) nodal forces, N
    area: float                    # loaded length*thickness (2D) or area (3D), mm^2
    description: str = ""

    moment: np.ndarray | None = None   # for kind "moment": the applied moment (N mm)
    center: np.ndarray | None = None   # point the moment acts about

    @property
    def resultant(self) -> np.ndarray:
        """Sum of the nodal forces (N)."""
        return self.forces.sum(axis=0)


# ---------------------------------------------------------------------------
# LoadCase
# ---------------------------------------------------------------------------


@dataclass
class LoadCase:
    """Supports and loads for one analysis of ``mesh``.

    Parameters
    ----------
    mesh : Mesh
        A planar 2D mesh (x-y plane) or a 3D solid mesh.
    thickness : float, optional
        Plate thickness for 2D models (mm); distributed loads on 2D edges act on
        ``edge length * thickness``. Ignored in 3D. Default 1.
    name : str, optional
        Label for summaries.
    """

    mesh: Mesh
    thickness: float = 1.0
    name: str = "load case"
    supports: list[Support] = field(default_factory=list, init=False)
    point_loads: list[PointLoad] = field(default_factory=list, init=False)
    distributed_loads: list[DistributedLoad] = field(default_factory=list, init=False)
    _constraints: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    # constraints along arbitrary directions: node -> [(unit direction (ndim,), value)]
    _skew: dict[int, list] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        mesh = self.mesh
        if mesh.dim == 3:
            self.ndim = 3
        elif mesh.dim == 2 and mesh.is_planar:
            self.ndim = 2
        elif mesh.dim == 2:
            raise ValueError("2D mesh is not in an x-y plane (shells are not supported)")
        else:
            raise ValueError(f"LoadCase needs a 2D or 3D mesh, got a {mesh.dim}D mesh")
        if not self.thickness > 0:
            raise ValueError(f"thickness must be positive, got {self.thickness!r}")
        self.thickness = float(self.thickness)

    # ------------------------------------------------------------------ basics
    @property
    def n_dofs(self) -> int:
        """Total number of degrees of freedom (``n_nodes * ndim``)."""
        return self.mesh.n_nodes * self.ndim

    def dof(self, node: int | np.ndarray, component: int | str) -> np.ndarray | int:
        """Global dof index of ``component`` (0/1/2 or 'x'/'y'/'z') at ``node``."""
        comp = self._components(component)[0] if isinstance(component, str) else int(component)
        if not 0 <= comp < self.ndim:
            raise ValueError(f"component {component!r} does not exist in a {self.ndim}D model")
        return np.asarray(node) * self.ndim + comp

    def _components(self, components) -> tuple[int, ...]:
        if components is None or (isinstance(components, str) and components.lower() == "all"):
            return tuple(range(self.ndim))
        if isinstance(components, (int, np.integer)):
            components = [int(components)]
        out = []
        for c in components:  # a string like "xy" iterates per letter
            if isinstance(c, str):
                c = c.lower()
                if c not in _COMPONENT_NAMES:
                    raise ValueError(f"unknown component {c!r}; use x, y, z or 'all'")
                c = _COMPONENT_NAMES.index(c)
            c = int(c)
            if not 0 <= c < self.ndim:
                raise ValueError(
                    f"component {_COMPONENT_NAMES[c] if c < 3 else c!r} does not exist in a "
                    f"{self.ndim}D model"
                )
            if c not in out:
                out.append(c)
        if not out:
            raise ValueError("no components given")
        return tuple(out)

    def _resolve_nodes(self, where) -> tuple[np.ndarray, str]:
        """Node indices of a physical group (name / tag / PhysicalGroup) or an index array."""
        if isinstance(where, (str, PhysicalGroup, int, np.integer)):
            group = self.mesh.group(where)
            nodes = np.asarray(group.node_indices, dtype=np.int64)
            label = group.label
        else:
            nodes = np.unique(np.asarray(where, dtype=np.int64).ravel())
            label = f"node {int(nodes[0])}" if nodes.size == 1 else f"{nodes.size} nodes"
        if nodes.size == 0:
            raise ValueError(f"{label!r}: no nodes to constrain")
        if nodes.min() < 0 or nodes.max() >= self.mesh.n_nodes:
            raise IndexError(f"{label!r}: node index out of range 0..{self.mesh.n_nodes - 1}")
        return nodes, label

    def _vector(self, value, what: str) -> np.ndarray:
        v = np.asarray(value, dtype=float).ravel()
        if v.size == 3 and self.ndim == 2:
            if v[2] != 0.0:
                raise ValueError(f"{what}: a 2D model has no z component (got {tuple(v)})")
            v = v[:2]
        if v.size != self.ndim:
            raise ValueError(f"{what}: expected {self.ndim} components, got {v.size}")
        if not np.all(np.isfinite(v)):
            raise ValueError(f"{what}: values must be finite, got {tuple(v)}")
        return v

    # ------------------------------------------------------------------ supports
    def fix(self, where, components="all") -> Support:
        """Fix (zero displacement) the nodes of ``where``.

        Parameters
        ----------
        where : str, int, PhysicalGroup or array of node indices
            Physical group (any dimension: point, edge, face or volume) or node indices.
        components : "all", str or sequence, optional
            Which displacement components to fix: ``"all"`` (default, clamped),
            ``"x"`` (roller that only stops x), ``"xy"``, ``("y", "z")``, ``[0, 1]``...

        Returns
        -------
        Support
        """
        comps = self._components(components)
        return self._add_support(where, comps, [0.0] * len(comps))

    def displacement(self, where, *, ux: float | None = None, uy: float | None = None,
                     uz: float | None = None) -> Support:
        """Prescribe displacement values (mm) on the nodes of ``where``.

        Only the components given are constrained, e.g. ``displacement("tip", uy=-0.5)``.
        """
        given = [(i, v) for i, v in enumerate((ux, uy, uz)) if v is not None]
        if not given:
            raise ValueError("give at least one of ux, uy, uz")
        comps = self._components([i for i, _ in given])
        values = [float(v) for _, v in given]
        if not all(np.isfinite(values)):
            raise ValueError("displacement values must be finite")
        return self._add_support(where, comps, values)

    def _add_support(self, where, comps, values) -> Support:
        nodes, label = self._resolve_nodes(where)
        for comp, value in zip(comps, values):
            dofs = nodes * self.ndim + comp
            for d in dofs.tolist():
                old = self._constraints.get(d)
                if old is not None and old != value:
                    node, c = divmod(d, self.ndim)
                    raise ValueError(
                        f"{label!r}: node {node} ({_COMPONENT_NAMES[c]}) is already constrained "
                        f"to {old:g}, cannot also set it to {value:g}"
                    )
            self._constraints.update(dict.fromkeys(dofs.tolist(), value))
        support = Support(label, nodes, tuple(comps), tuple(values))
        self.supports.append(support)
        return support

    # ------------------------------------------------------------------ supports in any direction
    def constrain_direction(self, where, directions, value: float = 0.0, *, kind: str = "direction",
                            description: str = "") -> Support:
        """Constrain the displacement component along ``directions`` (one per node, or one for all).

        ``u . d = value`` at every node of ``where``. Used for rollers (face normal) and hinges
        (radial and axial directions); any direction works, not just x / y / z.
        """
        nodes, label = self._resolve_nodes(where)
        d = np.asarray(directions, dtype=float)
        if d.ndim == 1:
            d = np.tile(d, (nodes.size, 1))
        if d.shape[0] != nodes.size:
            raise ValueError(f"need one direction per node ({nodes.size}), got {d.shape[0]}")
        if d.shape[1] == 3 and self.ndim == 2:
            d = d[:, :2]
        if d.shape[1] != self.ndim:
            raise ValueError(f"directions must have {self.ndim} components")
        norm = np.linalg.norm(d, axis=1)
        if np.any(norm < 1e-12):
            raise ValueError("constraint directions must be non-zero vectors")
        d = d / norm[:, None]
        for n, di in zip(nodes.tolist(), d):
            self._skew.setdefault(int(n), []).append((di, float(value)))
        support = Support(label, nodes, (), (), kind=kind, description=description or "constrained direction")
        self.supports.append(support)
        return support

    def _facet_normals(self, group: PhysicalGroup) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per geometric entity of a boundary group: (node indices, unit normal per node).

        Normals are area-weighted averages of the adjacent facets' normals (consistently
        oriented within each entity; the sign does not matter for constraints).
        """
        if group.dim != self.mesh.dim - 1:
            raise ValueError(f"group {group.label!r}: needs {'edges' if self.ndim == 2 else 'faces'} "
                             f"(dimension {self.mesh.dim - 1}), got dimension {group.dim}")
        blocks = self.mesh.group_elements(group)
        if not blocks:
            raise ValueError(f"group {group.label!r} has no boundary elements in the mesh")
        out = []
        for ent in np.unique(np.concatenate([b.entity_tags for b in blocks])):
            acc = np.zeros((self.mesh.n_nodes, 3))
            for b in blocks:
                rows = b.entity_tags == ent
                if not rows.any():
                    continue
                corners = self.mesh.nodes[b.corner_connectivity[rows]]
                if b.etype.dim == 1:
                    t = corners[:, 1] - corners[:, 0]
                    n = np.column_stack([t[:, 1], -t[:, 0], np.zeros(len(t))])
                elif corners.shape[1] == 3:
                    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                else:
                    n = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
                conn = b.connectivity[rows]
                np.add.at(acc, conn.ravel(), np.repeat(n, conn.shape[1], axis=0))
            nodes = np.flatnonzero(np.linalg.norm(acc, axis=1) > 0)
            nrm = acc[nodes] / np.linalg.norm(acc[nodes], axis=1, keepdims=True)
            out.append((nodes, nrm[:, : self.ndim]))
        return out

    def roller(self, where) -> Support:
        """Roller / frictionless support: no motion through the face (normal direction), free to
        slide along it. Works on faces (3D) or edges (2D) of any orientation, flat or curved."""
        group = self.mesh.group(where)
        all_nodes = []
        for nodes, normals in self._facet_normals(group):
            for n, d in zip(nodes.tolist(), normals):
                self._skew.setdefault(int(n), []).append((d / np.linalg.norm(d), 0.0))
            all_nodes.append(nodes)
        nodes = np.unique(np.concatenate(all_nodes))
        support = Support(group.label, nodes, (), (), kind="roller", description="roller (normal fixed, slides)")
        self.supports.append(support)
        return support

    def hinge(self, where, *, axial: bool = True, axis=None, center=None) -> Support:
        """Pin / hinge on a round hole: the hole surface cannot move sideways (radially), so the
        part can only rotate about the hole's axis; ``axial=True`` also stops sliding along the axis.

        The axis and centre are fitted to the mesh of the hole (3D: cylindrical face(s); 2D: a
        circular edge, axis = z) unless given.
        """
        group = self.mesh.group(where)
        sets = self._facet_normals(group)
        nodes = np.unique(np.concatenate([n for n, _ in sets]))
        pts = self.mesh.nodes[nodes]
        if self.ndim == 3:
            normals = np.concatenate([nr for _, nr in sets])
            a = np.asarray(axis, dtype=float) if axis is not None else _fit_axis(normals)
            a = a / np.linalg.norm(a)
            c = np.asarray(center, dtype=float) if center is not None else _fit_circle_center(pts, a)
            if axis is None and center is None:
                a, c = _refine_cylinder(pts, a, c)
        else:
            a = np.array([0.0, 0.0, 1.0])
            c = np.asarray(center, dtype=float) if center is not None else _fit_circle_center(pts, a)
        rel = pts - c
        radial = rel - np.outer(rel @ a, a)
        rn = np.linalg.norm(radial, axis=1)
        if np.any(rn < 1e-9 * max(1.0, float(rn.max()))):
            raise ValueError(f"{group.label!r}: some nodes lie on the hinge axis; select a round hole surface")
        radius = rn.mean()
        if rn.std() > 0.05 * radius:
            raise ValueError(f"{group.label!r} is not round (radius varies {rn.min():.3g}-{rn.max():.3g}); "
                             "a pin / hinge needs a cylindrical hole face")
        radial = radial / rn[:, None]
        if arc_span(radial, a) < MIN_HINGE_ARC:
            raise ValueError(f"{group.label!r} is not a round hole (it covers only "
                             f"{np.degrees(arc_span(radial, a)):.0f} degrees of a circle); a pin / hinge "
                             "needs the inside face of a hole")
        for n, d in zip(nodes.tolist(), radial[:, : self.ndim]):
            self._skew.setdefault(int(n), []).append((d, 0.0))
        if axial and self.ndim == 3:
            for n in nodes.tolist():
                self._skew.setdefault(int(n), []).append((a.copy(), 0.0))
        what = "radial" + (" + axial" if axial and self.ndim == 3 else "")
        support = Support(group.label, nodes, (), (), kind="hinge",
                          description=f"hinge ({what} fixed, rotates about axis {_fmt(a)} through {_fmt(c)}, "
                                      f"radius {radius:.4g})")
        self.supports.append(support)
        return support

    # ------------------------------------------------------------------ moments
    def moment(self, where, moment) -> DistributedLoad:
        """Apply a moment (N mm) to faces / edges / points as a set of nodal forces.

        The forces have zero resultant and exactly the moment ``moment`` about the weighted
        centroid of the selection (forces are proportional to the tributary area of each node,
        times its distance from the centroid). 2D: ``moment`` is the z-component (scalar).
        """
        group = self.mesh.group(where) if isinstance(where, (str, int, np.integer, PhysicalGroup)) else None
        if group is not None and group.dim == self.mesh.dim - 1 and self.mesh.group_elements(group):
            parts = [self._integrate(b, kind="traction", value=np.eye(self.ndim)[0])
                     for b in self.mesh.group_elements(group)]
            nodes = np.concatenate([p[0] for p in parts])
            wts = np.concatenate([p[1][:, 0] for p in parts])
            uniq, inv = np.unique(nodes, return_inverse=True)
            w = np.zeros(uniq.size)
            np.add.at(w, inv, wts)
            nodes, label = uniq, group.label
        else:
            nodes, label = self._resolve_nodes(where)
            w = np.ones(nodes.size)
        x = self.mesh.nodes[nodes]
        c = (w[:, None] * x).sum(axis=0) / w.sum()
        r = x - c
        if self.ndim == 2:
            mz = float(np.asarray(moment, dtype=float).ravel()[-1])
            J = float((w * (r[:, 0] ** 2 + r[:, 1] ** 2)).sum())
            if J <= 0:
                raise ValueError("a moment needs at least two separate points to act on")
            forces = (w * mz / J)[:, None] * np.column_stack([-r[:, 1], r[:, 0]])
            M = np.array([mz])
        else:
            M = np.asarray(moment, dtype=float).ravel()
            if M.size != 3:
                raise ValueError("a 3D moment needs 3 components")
            I = (w[:, None, None] * ((r ** 2).sum(axis=1)[:, None, None] * np.eye(3)
                                     - r[:, :, None] * r[:, None, :])).sum(axis=0)
            A, *_ = np.linalg.lstsq(I, M, rcond=1e-10)
            forces = w[:, None] * np.cross(A, r)
            achieved = np.cross(r, forces).sum(axis=0)
            if np.linalg.norm(achieved - M) > 1e-6 * max(np.linalg.norm(M), 1e-30):
                raise ValueError(f"{label!r}: this selection cannot carry a moment about that axis "
                                 "(e.g. a straight edge cannot take a moment about its own line)")
        load = DistributedLoad(label, "moment", nodes, forces, float(w.sum()),
                               f"moment {_fmt(M)} N mm about {_fmt(c[: self.ndim])}", moment=M, center=c)
        self.distributed_loads.append(load)
        return load

    # ------------------------------------------------------------------ point loads
    def point_load(self, force: Sequence[float], *, group=None, at: Sequence[float] | None = None,
                   node: int | None = None) -> PointLoad:
        """Apply a concentrated force (N) at one node.

        Give exactly one of:

        group : point physical group (or any group that contains exactly one node);
        at : coordinates ``(x, y[, z])``; the nearest node is used (a warning is issued
            if it is farther than 0.1 % of the model size from ``at``);
        node : node index.
        """
        if sum(x is not None for x in (group, at, node)) != 1:
            raise ValueError("give exactly one of group=, at= or node=")
        f = self._vector(force, "point load")
        if group is not None:
            g = self.mesh.group(group)
            if g.node_indices.size != 1:
                raise ValueError(
                    f"group {g.label!r} has {g.node_indices.size} nodes; a point load needs exactly one. "
                    "Use distributed_load(..., total_force=...) to spread a force over a group, "
                    "or a Physical Point in Gmsh."
                )
            n, label = int(g.node_indices[0]), g.label
        elif at is not None:
            p = np.asarray(at, dtype=float).ravel()
            if p.size not in (self.ndim, 3) or (p.size == 3 and self.ndim == 2 and p[2] != 0.0):
                raise ValueError(f"at= must have {self.ndim} coordinates, got {tuple(p)}")
            p = np.concatenate([p[: self.ndim], np.zeros(3 - min(p.size, 3))])[:3]
            if self.ndim == 2:
                p[2] = self.mesh.nodes[0, 2]
            used = self._used_nodes()
            d = np.linalg.norm(self.mesh.nodes[used] - p, axis=1)
            k = int(np.argmin(d))
            n = int(used[k])
            lo, hi = self.mesh.bounding_box
            tol = 1e-3 * float(np.linalg.norm(hi - lo))
            if d[k] > tol:
                warnings.warn(
                    f"point load at {_fmt(p[: self.ndim])}: nearest node {n} is {d[k]:.4g} away at "
                    f"{_fmt(self.mesh.nodes[n, : self.ndim])}",
                    stacklevel=2,
                )
            label = f"node {n} at {_fmt(self.mesh.nodes[n, : self.ndim])}"
        else:
            n = int(node)
            if not 0 <= n < self.mesh.n_nodes:
                raise IndexError(f"node {n} out of range 0..{self.mesh.n_nodes - 1}")
            label = f"node {n}"
        load = PointLoad(label, n, f)
        self.point_loads.append(load)
        return load

    def _used_nodes(self) -> np.ndarray:
        return np.unique(np.concatenate([b.connectivity.ravel() for b in self.mesh.domain_blocks()]))

    # ------------------------------------------------------------------ distributed loads
    def distributed_load(
        self,
        group,
        *,
        traction: Sequence[float] | Callable[[np.ndarray], np.ndarray] | None = None,
        pressure: float | Callable[[np.ndarray], np.ndarray] | None = None,
        total_force: Sequence[float] | None = None,
    ) -> DistributedLoad:
        """Apply a load distributed over a boundary group (edges in 2D, faces in 3D).

        Give exactly one of:

        traction : vector ``(tx, ty[, tz])`` in MPa (force per unit area; in 2D times
            ``thickness`` gives N/mm along the edge), or a function ``f(points)`` that takes
            an ``(n, 3)`` array of coordinates and returns ``(n, ndim)`` tractions.
        pressure : scalar in MPa, positive pushing into the body (normal to the surface), or
            a function ``p(points)`` returning ``(n,)`` pressures (e.g. hydrostatic).
        total_force : vector ``(Fx, Fy[, Fz])`` in N, spread as a uniform traction so the
            nodal forces add up to exactly this force.

        The group must be a physical group of dimension ``mesh.dim - 1`` whose boundary
        elements are in the mesh (in Gmsh: Physical Curve in 2D, Physical Surface in 3D).

        Returns
        -------
        DistributedLoad
            With the consistent nodal forces and their ``resultant``.
        """
        if sum(x is not None for x in (traction, pressure, total_force)) != 1:
            raise ValueError("give exactly one of traction=, pressure= or total_force=")
        g = self.mesh.group(group)
        if g.dim != self.mesh.dim - 1:
            hint = " (use point_load for a point group)" if g.dim == 0 else ""
            raise ValueError(
                f"group {g.label!r} has dimension {g.dim}; a distributed load needs a boundary group of "
                f"dimension {self.mesh.dim - 1} ({'curve' if self.mesh.dim == 2 else 'surface'}){hint}"
            )
        blocks = self.mesh.group_elements(g)
        if not blocks:
            raise ValueError(
                f"group {g.label!r} has no boundary elements in the mesh. In Gmsh, make it a physical "
                "group before meshing/saving (Mesh.SaveAll=0 drops elements outside physical groups)."
            )

        if total_force is not None:
            F = self._vector(total_force, "total_force")
            area = sum(self._integrate(b, kind="area") for b in blocks)
            const = F / area
            parts = [self._integrate(b, kind="traction", value=const) for b in blocks]
            kind, desc = "total_force", f"total force {_fmt(F)} N"
        elif traction is not None:
            value = traction if callable(traction) else self._vector(traction, "traction")
            parts = [self._integrate(b, kind="traction", value=value) for b in blocks]
            kind = "traction"
            desc = "traction f(x)" if callable(traction) else f"traction {_fmt(value)} MPa"
        else:
            if not callable(pressure):
                pressure = float(pressure)
                if not np.isfinite(pressure):
                    raise ValueError("pressure must be finite")
            parts = [self._integrate(b, kind="pressure", value=pressure, group=g) for b in blocks]
            kind = "pressure"
            desc = "pressure p(x)" if callable(pressure) else f"pressure {pressure:g} MPa"

        nodes = np.concatenate([p[0] for p in parts])
        forces = np.concatenate([p[1] for p in parts])
        uniq, inv = np.unique(nodes, return_inverse=True)
        summed = np.zeros((uniq.size, self.ndim))
        np.add.at(summed, inv, forces)
        area = sum(self._integrate(b, kind="area") for b in blocks)
        load = DistributedLoad(g.label, kind, uniq, summed, float(area), desc)
        self.distributed_loads.append(load)
        return load

    def _integrate(self, block: ElementBlock, *, kind: str, value=None, group=None):
        """Integrate over the facets of ``block``.

        kind="area": returns the loaded measure (length*thickness or area).
        kind="traction"/"pressure": returns (node indices (e*n,), nodal forces (e*n, ndim)).
        """
        et = block.etype
        nq = et.order + 3 if callable(value) else et.order + 2
        pts, w = _quadrature(et, nq)
        N, dN = facet_shape_functions(et, pts)
        X = self.mesh.nodes[block.connectivity]                       # (e, n, 3)
        T = np.einsum("qak,ead->eqkd", dN, X)                         # (e, q, k, 3) tangents
        if et.dim == 1:
            t = T[:, :, 0, :]
            nvec = np.stack([t[..., 1], -t[..., 0], np.zeros_like(t[..., 0])], axis=-1)
            dS = np.linalg.norm(t, axis=-1) * self.thickness           # (e, q)
            nvec = nvec * self.thickness
        else:
            nvec = np.cross(T[:, :, 0, :], T[:, :, 1, :])              # (e, q, 3), |n| = dA/dxi deta
            dS = np.linalg.norm(nvec, axis=-1)
        if kind == "area":
            return float(np.einsum("q,eq->", w, dS))

        xq = np.einsum("qa,ead->eqd", N, X)                           # (e, q, 3) physical points
        if kind == "traction":
            if callable(value):
                tq = np.asarray(value(xq.reshape(-1, 3)), dtype=float)
                if tq.shape != (xq.shape[0] * xq.shape[1], self.ndim):
                    raise ValueError(
                        f"traction function must return an array of shape (n, {self.ndim}), got {tq.shape}"
                    )
                tq = tq.reshape(xq.shape[0], xq.shape[1], self.ndim)
            else:
                tq = np.broadcast_to(value, (xq.shape[0], xq.shape[1], self.ndim))
            fe = np.einsum("q,qa,eq,eqd->ead", w, N, dS, tq)
        else:  # pressure along the inward normal: f = -p * n_out dS
            if callable(value):
                pq = np.asarray(value(xq.reshape(-1, 3)), dtype=float).ravel()
                if pq.size != xq.shape[0] * xq.shape[1]:
                    raise ValueError(f"pressure function must return one value per point, got {pq.shape}")
                pq = pq.reshape(xq.shape[0], xq.shape[1])
            else:
                pq = np.full(xq.shape[:2], value)
            sign = self._outward_sign(block, group)                    # (e,)
            fe = -np.einsum("q,qa,eq,e,eqd->ead", w, N, pq, sign, nvec[..., : self.ndim])
        return block.connectivity.ravel(), fe.reshape(-1, self.ndim)

    def _outward_sign(self, block: ElementBlock, group: PhysicalGroup) -> np.ndarray:
        """+1 where the facet's natural normal points out of its domain element, else -1."""
        et = block.etype
        ncorner = et.num_corner_nodes
        facet_keys = np.sort(block.connectivity[:, :ncorner], axis=1)
        gnodes = np.zeros(self.mesh.n_nodes, dtype=bool)
        gnodes[block.connectivity.ravel()] = True

        cand_keys, cand_centroids = [], []
        for b in self.mesh.domain_blocks():
            faces = _ELEMENT_FACETS.get(b.etype.family)
            if faces is None:
                continue
            centroids = self.mesh.nodes[b.corner_connectivity].mean(axis=1)
            for face in faces:
                if len(face) != ncorner:
                    continue
                corners = b.connectivity[:, list(face)]
                keep = gnodes[corners].all(axis=1)
                if keep.any():
                    cand_keys.append(np.sort(corners[keep], axis=1))
                    cand_centroids.append(centroids[keep])
        if not cand_keys:
            raise ValueError(f"group {group.label!r}: boundary facets do not lie on any domain element")
        keys = np.concatenate(cand_keys)
        cents = np.concatenate(cand_centroids)
        allkeys = np.concatenate([keys, facet_keys])
        _, inv = np.unique(allkeys, axis=0, return_inverse=True)
        inv = inv.ravel()
        owner = np.full(inv.max() + 1, -1, dtype=np.int64)
        owner[inv[: keys.shape[0]]] = np.arange(keys.shape[0])
        facet_owner = owner[inv[keys.shape[0]:]]
        if (facet_owner < 0).any():
            bad = int((facet_owner < 0).sum())
            raise ValueError(
                f"group {group.label!r}: {bad} boundary facet(s) do not belong to any domain element"
            )
        # natural normal at the facet's reference centroid
        N0, dN0 = facet_shape_functions(et, _reference_centroid(et))
        X = self.mesh.nodes[block.connectivity]
        T0 = np.einsum("ak,ead->ekd", dN0[0], X)
        if et.dim == 1:
            n0 = np.stack([T0[:, 0, 1], -T0[:, 0, 0], np.zeros(len(block))], axis=-1)
        else:
            n0 = np.cross(T0[:, 0, :], T0[:, 1, :])
        centre = np.einsum("a,ead->ed", N0[0], X)
        s = np.einsum("ed,ed->e", n0, centre - cents[facet_owner])
        return np.where(s >= 0.0, 1.0, -1.0)

    # ------------------------------------------------------------------ assembly
    def nodal_forces(self) -> np.ndarray:
        """All applied loads as an ``(n_nodes, ndim)`` array of nodal forces (N)."""
        f = np.zeros((self.mesh.n_nodes, self.ndim))
        for p in self.point_loads:
            f[p.node] += p.force
        for d in self.distributed_loads:
            np.add.at(f, d.nodes, d.forces)
        return f

    def load_vector(self) -> np.ndarray:
        """Global load vector ``F`` of length ``n_dofs`` (dof = node * ndim + component)."""
        return self.nodal_forces().ravel()

    def constrained_dofs(self) -> tuple[np.ndarray, np.ndarray]:
        """Sorted constrained dof indices and their prescribed values."""
        if not self._constraints:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        dofs = np.fromiter(self._constraints, dtype=np.int64, count=len(self._constraints))
        vals = np.fromiter(self._constraints.values(), dtype=float, count=len(self._constraints))
        order = np.argsort(dofs)
        return dofs[order], vals[order]

    def free_dofs(self) -> np.ndarray:
        """Sorted unconstrained dof indices (x/y/z supports only; see :meth:`constrained_node_mask`)."""
        mask = np.ones(self.n_dofs, dtype=bool)
        mask[self.constrained_dofs()[0]] = False
        return np.flatnonzero(mask)

    def constrained_node_mask(self) -> np.ndarray:
        """True for every node with any support (x/y/z or along a direction)."""
        mask = np.zeros(self.mesh.n_nodes, dtype=bool)
        if self._constraints:
            mask[np.fromiter(self._constraints, dtype=np.int64) // self.ndim] = True
        if self._skew:
            mask[np.fromiter(self._skew, dtype=np.int64)] = True
        return mask

    def _system(self):
        """Constraint system in local node frames.

        Returns ``(T, fixed, values)``: u = T @ u_local, and the local dofs ``fixed`` take the
        prescribed ``values``. Nodes with only x/y/z supports keep the global frame (T block =
        identity); a node with constraints along other directions gets an orthonormal frame whose
        first axes span those directions, so the constraints become ordinary fixed dofs.
        T is None when no node needs a rotated frame.
        """
        nd = self.ndim
        if not self._skew:
            fixed, values = self.constrained_dofs()
            return None, fixed, values
        per_node: dict[int, list] = {}
        for dof, val in self._constraints.items():
            per_node.setdefault(dof // nd, []).append((np.eye(nd)[dof % nd], val))
        for n, lst in self._skew.items():
            per_node.setdefault(n, []).extend(lst)
        rows, cols, vals_T = [], [], []
        fixed, values = [], []
        rotated = set()
        for n in sorted(per_node):
            lst = per_node[n]
            D = np.array([d for d, _ in lst])
            v = np.array([val for _, val in lst])
            if n not in self._skew:                     # x/y/z only: global frame
                for d, val in lst:
                    fixed.append(n * nd + int(np.argmax(np.abs(d))))
                    values.append(val)
                continue
            _, sv, Vt = np.linalg.svd(D)
            rank = int((sv > 1e-8 * sv[0]).sum())
            B = Vt.T                                     # columns: orthonormal frame, first `rank` span D
            u1, *_ = np.linalg.lstsq(D @ B[:, :rank], v, rcond=None)
            if np.linalg.norm(D @ B[:, :rank] @ u1 - v) > 1e-9 * (1.0 + np.abs(v).max()):
                raise ValueError(f"node {n}: its supports contradict each other (different prescribed "
                                 "displacements along the same direction)")
            rotated.add(n)
            for i in range(nd):
                for j in range(nd):
                    rows.append(n * nd + i)
                    cols.append(n * nd + j)
                    vals_T.append(B[i, j])
            for k in range(rank):
                fixed.append(n * nd + k)
                values.append(u1[k])
        ident = np.array([i for i in range(self.n_dofs) if i // nd not in rotated], dtype=np.int64)
        import scipy.sparse as sp

        T = sp.coo_matrix((np.concatenate([np.array(vals_T), np.ones(ident.size)]),
                           (np.concatenate([np.array(rows, dtype=np.int64), ident]),
                            np.concatenate([np.array(cols, dtype=np.int64), ident]))),
                          shape=(self.n_dofs, self.n_dofs)).tocsr()
        order = np.argsort(fixed)
        return T, np.asarray(fixed, dtype=np.int64)[order], np.asarray(values, dtype=float)[order]

    def reduce(self, K, F: np.ndarray | None = None):
        """Partition ``K u = F`` and eliminate the constrained dofs.

        Returns ``(K_ff, F_f)`` with ``F_f = F_f - K_fc u_c`` (prescribed displacements moved to
        the right-hand side). ``K`` may be a dense array or a scipy.sparse matrix;
        ``F`` defaults to :meth:`load_vector`. Solve ``K_ff u_f = F_f`` and call :meth:`expand`.
        """
        if not self._constraints and not self._skew:
            raise ValueError(
                "no supports defined: the structure can move as a rigid body (singular K). "
                "Use fix(...) on at least one group."
            )
        F = self.load_vector() if F is None else np.asarray(F, dtype=float)
        if K.shape != (self.n_dofs, self.n_dofs) or F.shape != (self.n_dofs,):
            raise ValueError(
                f"K must be {self.n_dofs}x{self.n_dofs} and F length {self.n_dofs}; "
                f"got K {K.shape}, F {F.shape}"
            )
        T, fixed, values = self._system()
        self._T = T
        if T is not None:                      # supports along other directions: local node frames
            import scipy.sparse as sp

            K = (T.T @ sp.csr_matrix(K) @ T).tocsr()
            F = T.T @ F
        mask = np.ones(self.n_dofs, dtype=bool)
        mask[fixed] = False
        free = np.flatnonzero(mask)
        if hasattr(K, "tocsr"):
            K = K.tocsr()
            K_f = K[free]
            K_ff = K_f[:, free]
            K_fc = K_f[:, fixed]
        else:
            K = np.asarray(K)
            K_ff = K[np.ix_(free, free)]
            K_fc = K[np.ix_(free, fixed)]
        F_f = F[free] - K_fc @ values
        return K_ff, np.asarray(F_f).ravel()

    def expand(self, u_free: np.ndarray) -> np.ndarray:
        """Full displacement vector from the free-dof solution (prescribed values filled in)."""
        T, fixed, values = self._system()
        mask = np.ones(self.n_dofs, dtype=bool)
        mask[fixed] = False
        free = np.flatnonzero(mask)
        u_free = np.asarray(u_free, dtype=float).ravel()
        if u_free.size != free.size:
            raise ValueError(f"expected {free.size} free-dof values, got {u_free.size}")
        u = np.zeros(self.n_dofs)
        u[free] = u_free
        u[fixed] = values
        return u if T is None else np.asarray(T @ u).ravel()

    def reactions(self, K, u: np.ndarray) -> np.ndarray:
        """Support reactions ``(n_nodes, ndim)``: ``K u - F`` at constrained dofs, zero elsewhere."""
        r = (np.asarray(K @ np.asarray(u, dtype=float)).ravel() - self.load_vector()).reshape(-1, self.ndim)
        r[~self.constrained_node_mask()] = 0.0
        return r

    # ------------------------------------------------------------------ reporting
    def summary(self) -> str:
        """Readable list of supports and loads, with load resultants."""
        axes = _COMPONENT_NAMES[: self.ndim]

        def vec(v) -> str:
            v = np.where(np.abs(v) < 1e-9 * max(1.0, float(np.abs(v).max())), 0.0, v)  # hide round-off
            return _fmt(v)

        lines = [f"LoadCase {self.name!r}: {self.ndim}D, {self.mesh.n_nodes} nodes, {self.n_dofs} dofs"
                 + (f", thickness {self.thickness:g}" if self.ndim == 2 else "")]
        _, fixed, _ = self._system()
        lines.append(f"  supports ({fixed.size} constrained dofs):")
        for s in self.supports:
            what = ", ".join(
                f"u{axes[c]}={v:g}" for c, v in zip(s.components, s.values)
            ) if s.kind == "axes" else s.description
            lines.append(f"    {s.label:<20} {s.nodes.size:6d} nodes   {what}")
        if not self.supports:
            lines.append("    none  (warning: K will be singular)")
        lines.append("  point loads:")
        for p in self.point_loads:
            lines.append(f"    {p.label:<20} node {p.node:<6d} F = {vec(p.force)} N")
        if not self.point_loads:
            lines.append("    none")
        lines.append("  distributed loads:")
        for d in self.distributed_loads:
            extra = "" if d.moment is None else f"; moment check {vec(self.moment_of(d))} N mm"
            lines.append(
                f"    {d.label:<20} {d.description}; loaded area {d.area:.6g} mm^2; "
                f"{d.nodes.size} nodes; resultant {vec(d.resultant)} N{extra}"
            )
        if not self.distributed_loads:
            lines.append("    none")
        lines.append(f"  total applied force {vec(self.nodal_forces().sum(axis=0))} N")
        return "\n".join(lines)

    def moment_of(self, load: DistributedLoad) -> np.ndarray:
        """Moment (N mm) of a load's nodal forces about its centre (z only in 2D)."""
        center = load.center if load.center is not None else self.mesh.nodes[load.nodes].mean(axis=0)
        r = self.mesh.nodes[load.nodes] - center
        f = np.zeros((load.nodes.size, 3))
        f[:, : self.ndim] = load.forces
        m = np.cross(r, f).sum(axis=0)
        return m[2:] if self.ndim == 2 else m

    def __repr__(self) -> str:
        return (f"LoadCase({self.name!r}, ndim={self.ndim}, supports={len(self.supports)}, "
                f"point_loads={len(self.point_loads)}, distributed_loads={len(self.distributed_loads)})")


MIN_HINGE_ARC = np.radians(90.0)   # a pin needs at least a quarter of a hole (half holes are common in CAD)


def arc_span(radial: np.ndarray, axis: np.ndarray) -> float:
    """Angle (radians) of the circle covered by unit radial vectors around ``axis``.

    A flat face can be fitted by a cylinder of huge radius; it then covers only a tiny arc.
    """
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    e1 = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    r = np.zeros((len(radial), 3))
    r[:, : radial.shape[1]] = radial
    ang = np.sort(np.arctan2(r @ e2, r @ e1))
    if ang.size < 2:
        return 0.0
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    return float(2 * np.pi - gaps.max())


def _fit_axis(normals: np.ndarray) -> np.ndarray:
    """Axis of a cylinder from its surface normals (all perpendicular to the axis)."""
    n = np.asarray(normals, dtype=float)
    _, _, Vt = np.linalg.svd(n - 0.0, full_matrices=False)
    return Vt[-1] / np.linalg.norm(Vt[-1])


def _fit_circle_center(points: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Centre of the circle through ``points`` projected on the plane normal to ``axis``
    (algebraic least-squares fit), placed at the mean axial position."""
    p = np.asarray(points, dtype=float)
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    e1 = np.cross(a, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(a, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    q = p - p.mean(axis=0)
    x, y = q @ e1, q @ e2
    A = np.column_stack([x, y, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    return p.mean(axis=0) + cx * e1 + cy * e2


def _refine_cylinder(points: np.ndarray, axis: np.ndarray, center: np.ndarray):
    """Least-squares cylinder through ``points`` (axis direction, axis point, radius), started
    from an estimate. Mesh nodes of a hole lie on the true surface, so this recovers the axis
    far more accurately than averaged facet normals."""
    from scipy.optimize import least_squares

    p = np.asarray(points, dtype=float)
    a0 = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    e1 = np.cross(a0, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(a0, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a0, e1)
    c0 = np.asarray(center, dtype=float)
    r0 = float(np.linalg.norm((p - c0) - np.outer((p - c0) @ a0, a0), axis=1).mean())

    def geometry(x):
        a = a0 + x[0] * e1 + x[1] * e2
        a = a / np.linalg.norm(a)
        c = c0 + x[2] * e1 + x[3] * e2
        return a, c

    def residual(x):
        a, c = geometry(x)
        rel = p - c
        return np.linalg.norm(rel - np.outer(rel @ a, a), axis=1) - x[4]

    sol = least_squares(residual, np.array([0.0, 0.0, 0.0, 0.0, r0]), x_scale="jac")
    a, c = geometry(sol.x)
    if a @ a0 < 0:
        a = -a
    return a, c
