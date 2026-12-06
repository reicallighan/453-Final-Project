"""Split lines: divide faces (3D) or edges (2D) so a support or load can act on part of them.

This works like a SolidWorks split line. A plane, or a circle (a round patch), is imprinted on
the selected faces with Gmsh / OpenCASCADE, so one face becomes two or more faces. The part stays
one solid and the mesh stays conforming across the new line. In 2D the selected edges are split
where the plane (a line in the x-y plane) or the circle crosses them.

The module has no Qt; :class:`fea.gui.project.Project` uses it:

* :func:`imprint` carves one split line into the current OCC geometry.
* :func:`snapshot` / :func:`match` follow faces, edges and points through a geometry change, so
  existing fixtures and loads move onto the new pieces.
  Gmsh's own fragment history does not cover a solid's faces, and its exact point-on-face test is
  unreliable on trimmed faces, so the matching is geometric. Points that lie exactly on the new
  entities (mesh nodes) are measured against the old surface triangulation, and the other way
  round.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import units

KINDS = ("plane", "circle")
_AXES = {0: "X", 1: "Y", 2: "Z"}


class SplitMissed(ValueError):
    """The cutter does not cross the selected entities (the geometry was left unchanged)."""


def _xyz(v) -> str:
    return ", ".join(f"{float(units.to_display(c, 'length')):.4g}" for c in v)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float).ravel()[:3]
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("the direction must be a non-zero vector")
    return v / n


@dataclass(frozen=True)
class SplitLine:
    """A plane or circle imprinted on faces (3D) or edges (2D).

    ``anchors`` holds one point on each selected face / edge. Entity numbers change when the
    geometry is split, so the targets are found again from these points whenever the geometry
    is rebuilt (e.g. after deleting an earlier split line).
    """

    name: str
    kind: str                                         # "plane" or "circle"
    dim: int                                          # 2: faces (3D model), 1: edges (2D model)
    anchors: tuple[tuple[float, float, float], ...]
    point: tuple[float, float, float]                 # plane: a point on it; circle: the centre
    normal: tuple[float, float, float] | None = None  # plane normal (circle: axis, None = face normal)
    radius: float | None = None                       # circle only (mm)

    def plane_text(self) -> str:
        n = np.asarray(self.normal, dtype=float)
        k = int(np.argmax(np.abs(n)))
        if abs(abs(n[k]) - 1.0) < 1e-9:
            return f"{_AXES[k]} = {units.to_display(self.point[k], 'length'):.4g} {units.unit('length')}"
        normal = ", ".join(f"{float(c):.4g}" for c in n)
        return f"through ({_xyz(self.point)}), normal ({normal})"

    def describe(self) -> str:
        n = len(self.anchors)
        what = ("face" if self.dim == 2 else "edge") + ("s" if n != 1 else "")
        if self.kind == "plane":
            return f"Plane {self.plane_text()} on {n} {what}"
        return f"Circle r = {units.fmt(self.radius, 'length', 5)} at ({_xyz(self.point)}) on {n} {what}"


# --------------------------------------------------------------------------- imprinting
def _frame(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    return a, np.cross(n, a)


def _make_cutter(occ, split: SplitLine, model_dim: int, reach: float, axis):
    """Helper entities that carve the split, and a test for "this point lies on the cutter"."""
    p = np.asarray(split.point, dtype=float)
    tol = 1e-6 * reach + 1e-7
    if split.kind == "plane":
        n = _unit(split.normal)
        if model_dim == 3:
            a, b = _frame(n)
            corners = [p + reach * (s * a + t * b) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            pts = [occ.addPoint(*c) for c in corners]
            lines = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
            tools = [(2, occ.addPlaneSurface([occ.addCurveLoop(lines)]))]
        else:
            d = np.array([-n[1], n[0], 0.0]) / np.linalg.norm(n[:2])
            tools = [(1, occ.addLine(occ.addPoint(*(p - reach * d)), occ.addPoint(*(p + reach * d))))]

        def on(x):
            return np.abs((x - p) @ n) < tol
    else:
        r = float(split.radius)
        ax = _unit(axis)
        if model_dim == 3:
            start = p - reach * ax
            circle = occ.addCircle(*start, r, zAxis=list(ax))
            tools = [dt for dt in occ.extrude([(1, circle)], *(2 * reach * ax)) if dt[0] == 2]
        else:
            tools = [(1, occ.addCircle(p[0], p[1], 0.0, r))]

        def on(x):
            rel = x - p
            radial = rel - np.outer(rel @ ax, ax)
            return np.abs(np.linalg.norm(radial, axis=1) - r) < tol
    return tools, on


def _entity_points(model, dim: int, tag: int) -> np.ndarray:
    if dim == 0:
        return np.asarray(model.getValue(0, tag, []), dtype=float).reshape(1, 3)
    lo, hi = model.getParametrizationBounds(dim, tag)
    u = np.linspace(lo[0], hi[0], 9)
    return np.asarray(model.getValue(dim, tag, u), dtype=float).reshape(-1, 3)


def imprint(gmsh, split: SplitLine, targets, model_dim: int, reach: float, axis=None) -> None:
    """Carve ``split`` into the selected faces (3D) / edges (2D) ``targets`` of the OCC model.

    How: copies of the targets are fragmented with a cutter (a big plane square, a long line, or
    a tube / circle). The new curves (3D) or points (2D) on the cutter are the split line. They
    are kept, every helper entity is removed, and the model is fragmented with them. That
    imprints the line without cutting the solid. Raises ValueError (and leaves the geometry as it
    was) when the cutter misses the targets.
    """
    occ, model = gmsh.model.occ, gmsh.model
    tdim = model_dim - 1
    before = {d: set(model.getEntities(d)) for d in range(4)}

    def remove_new(keep=()):
        keep = set(keep)
        for d in range(3, -1, -1):
            junk = [dt for dt in model.getEntities(d) if dt not in before[d] and dt not in keep]
            if junk:
                occ.remove(junk, recursive=False)
        occ.synchronize()

    copies = occ.copy([(tdim, int(t)) for t in targets])
    tools, on = _make_cutter(occ, split, model_dim, reach, axis)
    _, pieces_map = occ.fragment(copies, tools)
    occ.synchronize()
    pieces = [dt for mm in pieces_map[: len(copies)] for dt in mm]
    cut = set()
    for d, t in model.getBoundary(pieces, combined=False, oriented=False, recursive=False):
        e = (d, abs(t))
        if e not in cut and np.all(on(_entity_points(model, *e))):
            cut.add(e)
    if not cut:
        remove_new()
        what = "plane" if split.kind == "plane" else "circle"
        raise SplitMissed(f"the {what} does not cross the selected {'faces' if tdim == 2 else 'edges'}")
    keep = occ.copy(sorted(cut))
    occ.synchronize()
    closure = set(keep) | {(d, abs(t)) for d, t in model.getBoundary(keep, combined=False, oriented=False,
                                                                       recursive=True)}
    remove_new(closure)
    n_before = len(model.getEntities(tdim))
    occ.fragment(model.getEntities(model_dim), keep)
    occ.synchronize()
    # helper pieces that did not land on the part (e.g. a circle partly off the face)
    for d in range(tdim - 1, -1, -1):
        free = [(d, t) for _, t in model.getEntities(d) if len(model.getAdjacencies(d, t)[0]) == 0]
        if free:
            occ.remove(free, recursive=False)
            occ.synchronize()
    if len(model.getEntities(tdim)) <= n_before:
        raise ValueError("the split line did not divide the selected "
                         f"{'faces' if tdim == 2 else 'edges'} (does it run along an existing edge?)")


def face_normal(gmsh, tag: int, point) -> np.ndarray:
    """Unit normal of face ``tag`` at (the projection of) ``point``."""
    uv = gmsh.model.getParametrization(2, int(tag), list(map(float, point)))
    return _unit(gmsh.model.getNormal(int(tag), uv))


# --------------------------------------------------------------------------- following entities
@dataclass
class Snapshot:
    """Triangulation of a model's faces, edges and points (from its current mesh), per entity.

    ``simplices[dim] = (coords (k, dim+1, 3), tags (k,))``; ``samples[dim] = (points, tags)``
    are points on each entity (mesh nodes inside it, which lie exactly on the geometry).
    """

    simplices: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)
    scale: float = 1.0


def snapshot(gmsh, max_dim: int, scale: float, per_entity: int = 64) -> Snapshot:
    model = gmsh.model
    tags, xyz, _ = model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
    lookup = np.full(int(tags.max()) + 1 if tags.size else 1, -1, dtype=np.int64)
    lookup[tags] = np.arange(tags.size)
    snap = Snapshot(scale=scale)
    for dim in range(max_dim + 1):
        simp, stag, samp, sptag = [], [], [], []
        for _, t in model.getEntities(dim):
            if dim == 0:
                x = _entity_points(model, 0, t)
                simp.append(x[:, None, :])
                stag.append([t])
                samp.append(x)
                sptag.append([t])
                continue
            cells = []
            for typ, nt in zip(*model.mesh.getElements(dim, t)[::2]):
                _, _, _, nn, _, nc = model.mesh.getElementProperties(int(typ))
                conn = lookup[np.asarray(nt, dtype=np.int64)].reshape(-1, nn)[:, :nc]
                if dim == 2 and nc == 4:                 # quads -> two triangles
                    conn = np.concatenate([conn[:, [0, 1, 2]], conn[:, [0, 2, 3]]])
                cells.append(conn)
            if not cells:
                continue
            c = pts[np.concatenate(cells)]
            simp.append(c)
            stag.append(np.full(len(c), t))
            inner = np.asarray(model.mesh.getNodes(dim, t, includeBoundary=False)[1], dtype=float).reshape(-1, 3)
            if len(inner) == 0:
                inner = c.mean(axis=1)
            if len(inner) > per_entity:
                inner = inner[np.linspace(0, len(inner) - 1, per_entity).astype(int)]
            samp.append(inner)
            sptag.append(np.full(len(inner), t))
        if simp:
            snap.simplices[dim] = (np.concatenate(simp), np.concatenate([np.asarray(s) for s in stag]))
            snap.samples[dim] = (np.concatenate(samp), np.concatenate([np.asarray(s) for s in sptag]))
    return snap


def _segment_distance(p, a, b):
    ab = b - a
    t = np.clip(np.einsum("...i,...i", p - a, ab) / np.maximum(np.einsum("...i,...i", ab, ab), 1e-300), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)


def _triangle_distance(p, a, b, c):
    n = np.cross(b - a, c - a)
    nn = np.linalg.norm(n, axis=-1)
    unit = n / np.maximum(nn, 1e-300)[..., None]
    h = np.einsum("...i,...i", p - a, unit)
    q = p - h[..., None] * unit
    inside = nn > 1e-300
    for u, v in ((a, b), (b, c), (c, a)):
        inside &= np.einsum("...i,...i", np.cross(v - u, q - u), n) >= 0
    edges = np.minimum(np.minimum(_segment_distance(p, a, b), _segment_distance(p, b, c)),
                       _segment_distance(p, c, a))
    return np.where(inside, np.abs(h), edges)


def _nearest(snap: Snapshot, dim: int, points: np.ndarray, k: int = 12):
    """(tag, distance, accepted) of the nearest simplex of ``dim`` for each point."""
    from scipy.spatial import cKDTree

    coords, tags = snap.simplices[dim]
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    k = min(k, len(coords))
    _, idx = cKDTree(coords.mean(axis=1)).query(points, k=k)
    idx = np.asarray(idx).reshape(len(points), k)
    cand = coords[idx]                                      # (n, k, nv, 3)
    p = points[:, None, :]
    if dim == 0:
        d = np.linalg.norm(p - cand[:, :, 0], axis=-1)
    elif dim == 1:
        d = _segment_distance(p, cand[:, :, 0], cand[:, :, 1])
    else:
        d = _triangle_distance(p, cand[:, :, 0], cand[:, :, 1], cand[:, :, 2])
    j = np.argmin(d, axis=1)
    best = idx[np.arange(len(points)), j]
    dist = d[np.arange(len(points)), j]
    c = coords[best]
    size = np.linalg.norm(c - c.mean(axis=1, keepdims=True), axis=-1).max(axis=1) * 2
    accept = dist <= 0.15 * size + 1e-6 * snap.scale     # chords of curved faces sag a little
    return tags[best], dist, accept


def _vote(samples, sample_tags, target: Snapshot, dim: int) -> dict[int, int]:
    """Entity of ``target`` that most samples of each source entity lie on."""
    if dim not in target.simplices or len(samples) == 0:
        return {}
    hit, _, ok = _nearest(target, dim, samples)
    out = {}
    for t in np.unique(sample_tags):
        h = hit[(sample_tags == t) & ok]
        if h.size:
            vals, counts = np.unique(h, return_counts=True)
            out[int(t)] = int(vals[np.argmax(counts)])
    return out


def match(old: Snapshot, new: Snapshot, dim: int) -> tuple[dict[int, int], dict[int, int]]:
    """(new entity -> the old entity it lies on, old entity -> the new entity it lies on)."""
    fwd = _vote(*new.samples[dim], old, dim) if dim in new.samples else {}
    rev = _vote(*old.samples[dim], new, dim) if dim in old.samples else {}
    return fwd, rev


def remap(maps, dim: int, tags) -> tuple[int, ...]:
    """New entities that cover the old entities ``tags`` (split pieces or a merged whole)."""
    fwd, rev = maps[dim]
    s = set(int(t) for t in tags)
    out = {e for e, f in fwd.items() if f in s} | {rev[f] for f in s if f in rev}
    return tuple(sorted(out))


def anchor_points(snap: Snapshot, dim: int, tags) -> tuple[tuple[float, float, float], ...]:
    """One point inside each entity (the sample nearest the middle of its samples)."""
    pts, ptags = snap.samples[dim]
    out = []
    for t in tags:
        s = pts[ptags == int(t)]
        if not len(s):
            raise ValueError(f"{'face' if dim == 2 else 'edge'} {t} has no triangulation")
        out.append(tuple(float(v) for v in s[np.argmin(np.linalg.norm(s - s.mean(axis=0), axis=1))]))
    return tuple(out)


def entities_at(snap: Snapshot, dim: int, points) -> list[int]:
    """Entities of ``dim`` that the points lie on (in order, duplicates and misses removed)."""
    if dim not in snap.simplices or not len(points):
        return []
    hit, _, ok = _nearest(snap, dim, np.asarray(points, dtype=float))
    out = []
    for t, good in zip(hit.tolist(), ok.tolist()):
        if good and int(t) not in out:
            out.append(int(t))
    return out
