"""Faces, edges and corner points for a mesh file that only stores its domain elements.

A ``.msh`` file often holds only the elements of its physical groups, e.g. just the tetrahedra
of the solid. Then there is nothing to draw and nothing to put a fixture or load on. This
module finds the boundary of the mesh (element faces used once in 3D, element edges used
once in 2D) and adds it to the Gmsh model as discrete entities:

* 3D: the boundary triangles / quads are grouped into faces: neighbours whose normals differ
  by less than ``angle`` (default 40 degrees) belong to the same face. The lines between faces
  become edges and the points where three or more faces meet become points.
* 2D: the boundary edges are chained and split at corners sharper than ``angle``.

Elements keep their order: a tet10 mesh gets tri6 faces and line3 edges, so a fixture on a face
also holds its mid-side nodes. Existing node tags are reused; no node is added or moved.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["needs_boundary", "add_boundary"]

# Gmsh element types: (face/edge type code, number of corner nodes)
_TRI = {3: 2, 6: 9}           # nodes per triangle -> gmsh type
_QUAD = {4: 3, 8: 16, 9: 10}
_LINE = {2: 1, 3: 8}


def _types_of_dim(gmsh, dim: int) -> list[int]:
    return [int(t) for t in gmsh.model.mesh.getElementTypes(dim)]


def needs_boundary(gmsh) -> bool:
    """True if the model's highest-dimension elements have no boundary elements stored."""
    dims = [d for d in (3, 2, 1) if _types_of_dim(gmsh, d)]
    if not dims or dims[0] < 2:
        return False
    return not _types_of_dim(gmsh, dims[0] - 1)


def _remove_empty_entities(gmsh, below: int) -> None:
    """Remove the file's entities without elements where Gmsh allows it (it keeps those on the
    boundary of the domain; :meth:`Project.entities` hides them)."""
    empty = []
    for d in range(below):
        for _, t in gmsh.model.getEntities(d):
            if not len(gmsh.model.mesh.getElementTypes(d, t)):
                empty.append((d, t))
    for dt in reversed(empty):               # points last: curves may still use them
        try:
            gmsh.model.removeEntities([dt])
        except Exception:
            pass


def _element_count(gmsh, etype: int) -> int:
    return len(gmsh.model.mesh.getElementsByType(etype)[0])


def _family(gmsh, etype: int) -> str:
    return gmsh.model.mesh.getElementProperties(etype)[0].split()[0].lower()


def _boundary_faces(gmsh) -> list[np.ndarray]:
    """Boundary faces of the 3D elements, one array per face size (rows of face nodes)."""
    faces: dict[int, list[np.ndarray]] = {}
    counts = {"tetrahedron": (4, 0), "hexahedron": (0, 6), "prism": (2, 3), "pyramid": (4, 1)}
    for etype in _types_of_dim(gmsh, 3):
        ntri, nquad = counts.get(_family(gmsh, etype), (0, 0))
        n = _element_count(gmsh, etype)
        for face_type, per in ((3, ntri), (4, nquad)):
            if not per:
                continue
            fn = np.asarray(gmsh.model.mesh.getElementFaceNodes(etype, face_type, -1, False), dtype=np.int64)
            nn = len(fn) // (n * per)
            faces.setdefault(nn, []).append(fn.reshape(-1, nn))
    out = []
    for nn, parts in faces.items():
        f = np.concatenate(parts)
        corners = 3 if nn in _TRI else 4
        key = np.sort(f[:, :corners], axis=1)
        _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
        out.append(f[first[count == 1]])
    return out


def _patches(normals: np.ndarray, edges_of_face: list[list[tuple[int, int]]], cos_limit: float) -> np.ndarray:
    """Group faces into smooth patches (flood fill across edges with a small normal change)."""
    owners: dict[tuple[int, int], list[int]] = {}
    for i, es in enumerate(edges_of_face):
        for e in es:
            owners.setdefault(e, []).append(i)
    label = np.full(len(normals), -1, dtype=np.int64)
    current = 0
    for start in range(len(normals)):
        if label[start] >= 0:
            continue
        label[start] = current
        stack = [start]
        while stack:
            i = stack.pop()
            for e in edges_of_face[i]:
                for j in owners[e]:
                    if label[j] < 0 and abs(float(normals[i] @ normals[j])) >= cos_limit:
                        label[j] = current
                        stack.append(j)
        current += 1
    return label


def _add_3d(gmsh, angle: float) -> None:
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    pos = {int(t): i for i, t in enumerate(tags)}
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    rows: list[np.ndarray] = []                       # all boundary faces (node rows, any size)
    for block in _boundary_faces(gmsh):
        rows.extend(block)
    if not rows:
        raise ValueError("the mesh has no boundary faces")
    normals, edges_of_face, edge_mid = [], [], {}
    for r in rows:
        nn = len(r)
        nc = 3 if nn in _TRI else 4
        c = [int(v) for v in r[:nc]]
        p = xyz[[pos[v] for v in c]]
        n = np.cross(p[1] - p[0], p[2] - p[0]) if nc == 3 else np.cross(p[2] - p[0], p[3] - p[1])
        normals.append(n / max(np.linalg.norm(n), 1e-300))
        es = []
        for k in range(nc):
            a, b = c[k], c[(k + 1) % nc]
            e = (min(a, b), max(a, b))
            es.append(e)
            if nn > nc:                               # gmsh: mid-side nodes follow the corners in edge order
                edge_mid[e] = int(r[nc + k])
        edges_of_face.append(es)
    label = _patches(np.asarray(normals), edges_of_face, math.cos(angle))

    # edges: lines between two different patches; points: where 3+ patches meet
    owners: dict[tuple[int, int], set[int]] = {}
    for i, es in enumerate(edges_of_face):
        for e in es:
            owners.setdefault(e, set()).add(int(label[i]))
    curves: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for e, ps in owners.items():
        if len(ps) == 2:
            curves.setdefault(tuple(sorted(ps)), []).append(e)
    keys = list(curves)
    curve_tags = _add_curves(gmsh, [curves[k] for k in keys], edge_mid)

    # faces: one discrete surface per patch, bounded by its edges
    for patch in range(int(label.max()) + 1):
        idx = np.flatnonzero(label == patch)
        by_size: dict[int, list] = {}
        for i in idx:
            by_size.setdefault(len(rows[i]), []).extend(int(v) for v in rows[i])
        bounds = [c for k, c in zip(keys, curve_tags) if patch in k]
        s = gmsh.model.addDiscreteEntity(2, -1, bounds)
        for nn, nodes in by_size.items():
            gmsh.model.mesh.addElementsByType(s, _TRI.get(nn) or _QUAD[nn], [], nodes)


def _add_curves(gmsh, groups, edge_mid: dict, loop_points: bool = False) -> list[int]:
    """Discrete curves (one per group of edges) bounded by points where curves meet; returns
    the curve tags. ``loop_points``: also put a point on closed loops that touch no other curve."""
    groups = [list(g) for g in groups]
    node_groups: dict[int, set[int]] = {}
    for k, edges in enumerate(groups):
        for a, b in edges:
            node_groups.setdefault(a, set()).add(k)
            node_groups.setdefault(b, set()).add(k)
    point_of: dict[int, int] = {}

    def add_point(v: int) -> None:
        p = gmsh.model.addDiscreteEntity(0)
        gmsh.model.mesh.addElementsByType(p, 15, [], [v])
        point_of[v] = p

    for v, ks in node_groups.items():
        if len(ks) >= 2:
            add_point(v)
    if loop_points:
        for edges in groups:
            if not any(v in point_of for e in edges for v in e):
                add_point(edges[0][0])
    tags = []
    for edges in groups:
        ends = sorted({point_of[v] for e in edges for v in e if v in point_of})
        c = gmsh.model.addDiscreteEntity(1, -1, ends)
        quadratic = all(e in edge_mid for e in edges)
        nodes = []
        for a, b in edges:
            nodes += [a, b, edge_mid[(a, b)]] if quadratic else [a, b]
        gmsh.model.mesh.addElementsByType(c, _LINE[3] if quadratic else _LINE[2], [], nodes)
        tags.append(c)
    return tags


def _add_2d(gmsh, angle: float) -> None:
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    pos = {int(t): i for i, t in enumerate(tags)}
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    rows = []
    for etype in _types_of_dim(gmsh, 2):
        en = np.asarray(gmsh.model.mesh.getElementEdgeNodes(etype, -1, False), dtype=np.int64)
        nn = 3 if gmsh.model.mesh.getElementProperties(etype)[2] > 1 else 2
        rows.append(en.reshape(-1, nn))
    e = np.concatenate(rows)
    key = np.sort(e[:, :2], axis=1)
    _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
    bnd = e[first[count == 1]]
    edge_mid = {}
    adj: dict[int, list[tuple[int, int]]] = {}
    for r in bnd:
        a, b = int(r[0]), int(r[1])
        k = (min(a, b), max(a, b))
        if len(r) > 2:
            edge_mid[k] = int(r[2])
        adj.setdefault(a, []).append(k)
        adj.setdefault(b, []).append(k)

    def corner(v) -> bool:
        if len(adj[v]) != 2:
            return True
        (a0, b0), (a1, b1) = adj[v]
        u = xyz[pos[a0 if b0 == v else b0]] - xyz[pos[v]]
        w = xyz[pos[a1 if b1 == v else b1]] - xyz[pos[v]]
        cosang = float(u @ w) / max(np.linalg.norm(u) * np.linalg.norm(w), 1e-300)
        return cosang > -math.cos(angle)               # turning by more than `angle`

    corners = {v for v in adj if corner(v)}
    used: set[tuple[int, int]] = set()
    chains = []
    starts = list(corners) + [v for v in adj if v not in corners]
    for s in starts:
        for e0 in adj[s]:
            if e0 in used:
                continue
            chain, v, e = [], s, e0
            while e not in used:
                used.add(e)
                chain.append(e)
                v = e[1] if e[0] == v else e[0]
                if v in corners:
                    break
                nxt = [x for x in adj[v] if x not in used]
                if not nxt:
                    break
                e = nxt[0]
            chains.append(chain)
    # (closed loops without corners, e.g. a round hole, get one point so they can be picked)
    _add_curves(gmsh, chains, edge_mid, loop_points=True)


def add_boundary(gmsh, angle_degrees: float = 40.0) -> None:
    """Add boundary faces / edges / points to a mesh-only model (see the module docstring)."""
    dim = 3 if _types_of_dim(gmsh, 3) else 2
    _remove_empty_entities(gmsh, dim)
    if dim == 3:
        _add_3d(gmsh, math.radians(angle_degrees))
    else:
        _add_2d(gmsh, math.radians(angle_degrees))
    gmsh.model.mesh.reclassifyNodes()          # nodes now belong to the faces / edges / points
