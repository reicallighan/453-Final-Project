"""Finite-element shape functions and Gauss quadrature.

Shape functions are built from Gmsh's own reference-node coordinates
(``ElementType.local_coords``), so the node order always matches the mesh
connectivity: ``N_a(xi) = sum_k c_ak * m_k(xi)`` where ``m_k`` are the monomials
spanning the element (complete polynomials for simplices, tensor products for
quadrilaterals/hexahedra, serendipity for quad8/hex20) and ``c`` comes from
inverting the Vandermonde matrix at the nodes.

Supported: line2/3/4; tri3/6/10; quad4/8/9/16; tet4/10/20; hex8/20/27;
wedge6/18. (Pyramids and wedge15 are not supported.)
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .mesh.element_types import ElementType

__all__ = ["supported", "shape_functions", "shape_derivatives", "quadrature", "reference_centroid"]


def _exponents(etype: ElementType) -> np.ndarray:
    n, p, fam = etype.num_nodes, etype.order, etype.family
    if fam == "line" and n == p + 1:
        return np.array([[i] for i in range(n)])
    if fam == "triangle" and n == (p + 1) * (p + 2) // 2:
        return np.array([[i, j] for i in range(p + 1) for j in range(p + 1 - i)])
    if fam == "quadrilateral":
        if n == (p + 1) ** 2:
            return np.array([[i, j] for i in range(p + 1) for j in range(p + 1)])
        if n == 8:
            return np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2], [2, 1], [1, 2]])
    if fam == "tetrahedron" and n == (p + 1) * (p + 2) * (p + 3) // 6:
        return np.array([[i, j, k] for i in range(p + 1) for j in range(p + 1 - i) for k in range(p + 1 - i - j)])
    if fam == "hexahedron":
        if n == (p + 1) ** 3:
            return np.array([[i, j, k] for i in range(p + 1) for j in range(p + 1) for k in range(p + 1)])
        if n == 20:   # serendipity: trilinear + quadratic edges
            return np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2],
                             [1, 1, 0], [0, 1, 1], [1, 0, 1], [2, 1, 0], [2, 0, 1], [1, 2, 0], [0, 2, 1],
                             [1, 0, 2], [0, 1, 2], [1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]])
    if fam == "prism":   # triangle (order p) x line (order p), complete Lagrange only
        tri = [(i, j) for i in range(p + 1) for j in range(p + 1 - i)]
        if n == len(tri) * (p + 1):
            return np.array([[i, j, k] for (i, j) in tri for k in range(p + 1)])
    raise NotImplementedError(f"element type {etype.name} is not supported by the solver")


def supported(etype: ElementType) -> bool:
    try:
        _exponents(etype)
        return True
    except NotImplementedError:
        return False


@lru_cache(maxsize=None)
def _basis(etype: ElementType) -> tuple[np.ndarray, np.ndarray]:
    exps = _exponents(etype)
    local = np.asarray(etype.local_coords, dtype=float)[:, : exps.shape[1]]
    V = np.prod(local[:, None, :] ** exps[None, :, :], axis=2)
    return exps, np.linalg.inv(V)


def _monomial_derivative(exps: np.ndarray, pts: np.ndarray, orders: tuple[int, ...]) -> np.ndarray:
    """d^|orders| m_k / d xi^orders at points: (q, m)."""
    coef = np.ones(len(exps))
    e = exps.astype(float).copy()
    for axis, k in enumerate(orders):
        for _ in range(k):
            coef = coef * e[:, axis]
            e[:, axis] = np.maximum(e[:, axis] - 1, 0)
    return coef[None, :] * np.prod(pts[:, None, :] ** e[None, :, :], axis=2)


def shape_functions(etype: ElementType, points) -> tuple[np.ndarray, np.ndarray]:
    """``N`` (q, n) and first derivatives ``dN`` (q, n, d) at reference ``points`` (q, d)."""
    exps, Vinv = _basis(etype)
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    d = exps.shape[1]
    N = _monomial_derivative(exps, pts, (0,) * d) @ Vinv
    dN = np.stack([_monomial_derivative(exps, pts, tuple(int(i == k) for i in range(d))) @ Vinv
                   for k in range(d)], axis=2)
    return N, dN


def shape_derivatives(etype: ElementType, points, orders: tuple[int, ...]) -> np.ndarray:
    """Any mixed reference derivative of the shape functions, e.g. orders=(2, 0): (q, n)."""
    exps, Vinv = _basis(etype)
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    return _monomial_derivative(exps, pts, orders) @ Vinv


def quadrature(etype: ElementType, n: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Gauss points (q, d) and weights (q,) on the Gmsh reference element.

    ``n`` points per direction (default: order + 1, "full" integration of the stiffness
    matrix). Simplices use collapsed (Duffy) Gauss rules, exact for polynomials up to
    degree 2n-2.
    """
    n = n or etype.order + 1
    g, w = np.polynomial.legendre.leggauss(n)
    fam = etype.family
    if fam == "line":
        return g[:, None], w
    if fam == "quadrilateral":
        u, v = np.meshgrid(g, g, indexing="ij")
        wu, wv = np.meshgrid(w, w, indexing="ij")
        return np.column_stack([u.ravel(), v.ravel()]), (wu * wv).ravel()
    if fam == "hexahedron":
        u, v, s = np.meshgrid(g, g, g, indexing="ij")
        wu, wv, ws = np.meshgrid(w, w, w, indexing="ij")
        return np.column_stack([u.ravel(), v.ravel(), s.ravel()]), (wu * wv * ws).ravel()
    if fam in ("triangle", "prism"):
        u, v = np.meshgrid(g, g, indexing="ij")
        wu, wv = np.meshgrid(w, w, indexing="ij")
        xi = (1 + u) / 2
        eta = (1 - xi) * (1 + v) / 2
        wt = wu * wv * (1 - xi) / 4                       # sums to 1/2
        tri_pts = np.column_stack([xi.ravel(), eta.ravel()])
        tri_w = wt.ravel()
        if fam == "triangle":
            return tri_pts, tri_w
        pts = np.column_stack([np.repeat(tri_pts, n, axis=0), np.tile(g, len(tri_w))])
        return pts, np.repeat(tri_w, n) * np.tile(w, len(tri_w))
    if fam == "tetrahedron":
        u, v, s = np.meshgrid(g, g, g, indexing="ij")
        wu, wv, ws = np.meshgrid(w, w, w, indexing="ij")
        a, b, c = (1 + u) / 2, (1 + v) / 2, (1 + s) / 2
        x = a
        y = (1 - a) * b
        z = (1 - a) * (1 - b) * c
        wt = wu * wv * ws * (1 - a) ** 2 * (1 - b) / 8   # sums to 1/6
        return np.column_stack([x.ravel(), y.ravel(), z.ravel()]), wt.ravel()
    raise NotImplementedError(f"no quadrature for {etype.name}")


def reference_centroid(etype: ElementType) -> np.ndarray:
    fam = etype.family
    if fam == "triangle":
        return np.array([1 / 3, 1 / 3])
    if fam == "tetrahedron":
        return np.array([0.25, 0.25, 0.25])
    if fam == "prism":
        return np.array([1 / 3, 1 / 3, 0.0])
    return np.zeros(max(etype.dim, 1))
