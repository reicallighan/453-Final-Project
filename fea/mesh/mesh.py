"""Solver-side mesh data model.

A :class:`Mesh` stores node coordinates, one :class:`ElementBlock` per Gmsh
element type and the :class:`PhysicalGroup` s defined in Gmsh. All indices are
0-based positions into ``Mesh.nodes``; the original Gmsh tags are kept
alongside (``Mesh.node_tags``, ``ElementBlock.element_tags``) for
cross-referencing with Gmsh.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .element_types import ElementType, get_element_type

__all__ = ["ElementBlock", "PhysicalGroup", "MeshReport", "Mesh"]


def _as_int64_1d(values, what: str) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(values))
    if arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"{what} must be a 1-D array, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if not (np.issubdtype(arr.dtype, np.floating) and np.all(np.mod(arr, 1) == 0)):
            raise ValueError(f"{what} must be integers, got dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int64)


def _sorted_unique(arr: np.ndarray) -> np.ndarray:
    """``np.unique`` that is (nearly) free when ``arr`` is already strictly increasing."""
    if arr.size < 2 or np.all(arr[1:] > arr[:-1]):
        return arr
    return np.unique(arr)


# ---------------------------------------------------------------------------
# ElementBlock
# ---------------------------------------------------------------------------


@dataclass
class ElementBlock:
    """All elements of ONE Gmsh element type (merged across geometric entities).

    Attributes
    ----------
    etype : ElementType
        Element type of every element in the block.
    connectivity : numpy.ndarray
        ``(n, etype.num_nodes)`` int64, 0-based indices into ``Mesh.nodes`` in
        Gmsh local node order.
    element_tags : numpy.ndarray
        ``(n,)`` int64 Gmsh element tags.
    entity_tags : numpy.ndarray
        ``(n,)`` int64 tag of the elementary (geometric) entity, of dimension
        ``etype.dim``, that each element belongs to.
    """

    etype: ElementType
    connectivity: np.ndarray
    element_tags: np.ndarray
    entity_tags: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.etype, ElementType):
            self.etype = get_element_type(self.etype)
        conn = np.asarray(self.connectivity)
        nn = self.etype.num_nodes
        if conn.size == 0:
            conn = np.zeros((0, nn), dtype=np.int64)
        if conn.ndim != 2 or conn.shape[1] != nn:
            raise ValueError(
                f"{self.etype.name} connectivity must have shape (n, {nn}), got {conn.shape}"
            )
        if not np.issubdtype(conn.dtype, np.integer):
            raise ValueError(f"connectivity must be integers, got dtype {conn.dtype}")
        self.connectivity = np.ascontiguousarray(conn, dtype=np.int64)
        n = self.connectivity.shape[0]
        self.element_tags = _as_int64_1d(self.element_tags, "element_tags")
        self.entity_tags = _as_int64_1d(self.entity_tags, "entity_tags")
        for what, arr in (("element_tags", self.element_tags), ("entity_tags", self.entity_tags)):
            if arr.shape != (n,):
                raise ValueError(
                    f"{self.etype.name} {what} must have shape ({n},), got {arr.shape}"
                )

    @property
    def name(self) -> str:
        """Short element type name, e.g. ``"tri6"``."""
        return self.etype.name

    @property
    def dim(self) -> int:
        """Topological dimension of the elements."""
        return self.etype.dim

    @property
    def order(self) -> int:
        """Polynomial order of the elements."""
        return self.etype.order

    @property
    def num_nodes(self) -> int:
        """Nodes per element."""
        return self.etype.num_nodes

    @property
    def corner_connectivity(self) -> np.ndarray:
        """``(n, num_corner_nodes)`` connectivity of the corner (vertex) nodes only."""
        return self.connectivity[:, : self.etype.num_corner_nodes]

    def __len__(self) -> int:
        return int(self.connectivity.shape[0])

    def __repr__(self) -> str:
        return f"ElementBlock({self.name!r}, n={len(self)})"

    def subset(self, selection) -> "ElementBlock":
        """Return a new block with the selected elements (copies of the arrays).

        Parameters
        ----------
        selection : array_like
            Boolean mask of length ``len(self)`` or integer element indices.
        """
        sel = np.asarray(selection)
        if sel.dtype == bool:
            if sel.shape != (len(self),):
                raise ValueError(
                    f"boolean selection must have shape ({len(self)},), got {sel.shape}"
                )
        elif sel.size == 0:
            sel = np.zeros(0, dtype=np.int64)
        elif not np.issubdtype(sel.dtype, np.integer):
            raise ValueError("selection must be a boolean mask or integer indices")
        return ElementBlock(
            self.etype,
            self.connectivity[sel].copy(),
            self.element_tags[sel].copy(),
            self.entity_tags[sel].copy(),
        )


# ---------------------------------------------------------------------------
# PhysicalGroup
# ---------------------------------------------------------------------------


@dataclass
class PhysicalGroup:
    """A Gmsh physical group.

    Attributes
    ----------
    dim : int
        Dimension of the group's entities.
    tag : int
        Physical tag.
    name : str
        Physical name (``""`` if unnamed in Gmsh).
    entity_tags : numpy.ndarray
        ``(k,)`` int64 elementary entity tags (of dimension ``dim``).
    node_indices : numpy.ndarray
        Sorted unique int64 indices into ``Mesh.nodes`` of all nodes on the
        group's entities, including their boundary nodes.
    """

    dim: int
    tag: int
    name: str = ""
    entity_tags: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    node_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def __post_init__(self) -> None:
        self.dim = int(self.dim)
        self.tag = int(self.tag)
        self.name = "" if self.name is None else str(self.name)
        self.entity_tags = _as_int64_1d(self.entity_tags, "entity_tags")
        self.node_indices = _sorted_unique(_as_int64_1d(self.node_indices, "node_indices"))

    @property
    def label(self) -> str:
        """``name`` if set, else ``"{dim}D:{tag}"``."""
        return self.name if self.name else f"{self.dim}D:{self.tag}"

    def __repr__(self) -> str:
        return (
            f"PhysicalGroup(dim={self.dim}, tag={self.tag}, name={self.name!r}, "
            f"entities={self.entity_tags.size}, nodes={self.node_indices.size})"
        )


# ---------------------------------------------------------------------------
# MeshReport
# ---------------------------------------------------------------------------


@dataclass
class MeshReport:
    """Result of :meth:`Mesh.check`.

    Attributes
    ----------
    n_nodes : int
    n_elements : dict[str, int]
        Elements per block name.
    inverted : dict[str, int]
        Inverted (negative signed measure) elements per block name, only for
        blocks whose orientation can be checked.
    degenerate : dict[str, int]
        Elements with (near) zero measure or a repeated node, per block name.
    unused_nodes : int
        Nodes referenced by no element block.
    duplicate_nodes : int
        Coincident node pairs.
    warnings : list[str]
    """

    n_nodes: int
    n_elements: dict[str, int]
    inverted: dict[str, int]
    degenerate: dict[str, int]
    unused_nodes: int
    duplicate_nodes: int
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True if there are no inverted/degenerate elements and no unused/duplicate nodes."""
        return (
            not any(self.inverted.values())
            and not any(self.degenerate.values())
            and self.unused_nodes == 0
            and self.duplicate_nodes == 0
        )

    def __str__(self) -> str:
        def fmt(d: dict[str, int]) -> str:
            return ", ".join(f"{k}: {v}" for k, v in d.items()) if d else "-"

        lines = [
            f"Mesh check: {'OK' if self.ok else 'PROBLEMS FOUND'}",
            f"  nodes:             {self.n_nodes}",
            f"  elements:          {fmt(self.n_elements)}",
            f"  inverted:          {fmt(self.inverted)}",
            f"  degenerate:        {fmt(self.degenerate)}",
            f"  unused nodes:      {self.unused_nodes}",
            f"  duplicate nodes:   {self.duplicate_nodes}",
        ]
        if self.warnings:
            lines.append("  warnings:")
            lines.extend(f"    - {w}" for w in self.warnings)
        else:
            lines.append("  warnings:          none")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Mesh
# ---------------------------------------------------------------------------


class Mesh:
    """Finite-element mesh imported from Gmsh.

    Parameters
    ----------
    nodes : array_like
        ``(N, 3)`` (or ``(N, 2)``, padded with z = 0) node coordinates.
    node_tags : array_like
        ``(N,)`` Gmsh node tags, strictly increasing.
    blocks : iterable of ElementBlock
        At most one block per element type; stored sorted by ``(dim, gmsh_id)``.
    physical_groups : iterable of PhysicalGroup, optional
        Stored sorted by ``(dim, tag)``.
    source : str or None, optional
        Where the mesh came from (file path), for display.

    Raises
    ------
    ValueError
        On inconsistent input (unsorted/duplicate node tags, duplicate element
        types, connectivity or group node indices out of range, ...).
    """

    def __init__(
        self,
        nodes,
        node_tags,
        blocks: Iterable[ElementBlock],
        physical_groups: Iterable[PhysicalGroup] = (),
        source: str | None = None,
    ) -> None:
        pts = np.asarray(nodes, dtype=np.float64)
        if pts.size == 0:
            pts = np.zeros((0, 3), dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] not in (2, 3):
            raise ValueError(f"nodes must have shape (N, 3) or (N, 2), got {pts.shape}")
        if pts.shape[1] == 2:
            pts = np.hstack([pts, np.zeros((pts.shape[0], 1))])
        if not np.all(np.isfinite(pts)):
            raise ValueError("node coordinates must be finite")
        self.nodes: np.ndarray = np.ascontiguousarray(pts)
        n = self.nodes.shape[0]

        tags = _as_int64_1d(node_tags, "node_tags")
        if tags.shape != (n,):
            raise ValueError(f"node_tags must have shape ({n},), got {tags.shape}")
        if n > 1 and not np.all(np.diff(tags) > 0):
            raise ValueError("node_tags must be strictly increasing (sort the nodes by tag)")
        self.node_tags: np.ndarray = tags

        blist = list(blocks)
        for b in blist:
            if not isinstance(b, ElementBlock):
                raise ValueError(f"blocks must be ElementBlock instances, got {type(b).__name__}")
        blist.sort(key=lambda b: (b.dim, b.etype.gmsh_id))
        ids = [b.etype.gmsh_id for b in blist]
        if len(set(ids)) != len(ids):
            raise ValueError("at most one ElementBlock per element type is allowed")
        for b in blist:
            if len(b) and (b.connectivity.min() < 0 or b.connectivity.max() >= n):
                raise ValueError(f"{b.name} connectivity refers to node indices outside [0, {n})")
        self.blocks: list[ElementBlock] = blist

        glist = list(physical_groups)
        for g in glist:
            if not isinstance(g, PhysicalGroup):
                raise ValueError(
                    f"physical_groups must be PhysicalGroup instances, got {type(g).__name__}"
                )
            if g.node_indices.size and (g.node_indices[0] < 0 or g.node_indices[-1] >= n):
                raise ValueError(f"physical group {g.label!r} has node indices outside [0, {n})")
        glist.sort(key=lambda g: (g.dim, g.tag))
        keys = [(g.dim, g.tag) for g in glist]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate physical group (dim, tag)")
        self.physical_groups: list[PhysicalGroup] = glist
        self.source: str | None = source

    # ------------------------------------------------------------------ basic properties

    @property
    def dim(self) -> int:
        """Largest element dimension present (0 if there are no blocks)."""
        return max((b.dim for b in self.blocks), default=0)

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return int(self.nodes.shape[0])

    @property
    def n_elements(self) -> int:
        """Number of domain elements (blocks of dimension ``self.dim``)."""
        return sum(len(b) for b in self.domain_blocks())

    @property
    def element_types(self) -> list[str]:
        """Block names in storage order."""
        return [b.name for b in self.blocks]

    @property
    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        """``(min_xyz, max_xyz)`` of the nodes (zeros if there are none)."""
        if self.n_nodes == 0:
            return np.zeros(3), np.zeros(3)
        return self.nodes.min(axis=0), self.nodes.max(axis=0)

    def _diagonal(self) -> float:
        lo, hi = self.bounding_box
        return float(np.linalg.norm(hi - lo))

    @property
    def is_planar(self) -> bool:
        """True if all nodes have the same z (within ``1e-12 * max(1, bbox diagonal)``)."""
        if self.n_nodes == 0:
            return True
        z = self.nodes[:, 2]
        return bool(np.ptp(z) <= 1e-12 * max(1.0, self._diagonal()))

    # ------------------------------------------------------------------ queries

    def node_indices(self, tags) -> np.ndarray:
        """Map Gmsh node tags to 0-based node indices (vectorized).

        Parameters
        ----------
        tags : int or array_like of int

        Returns
        -------
        numpy.ndarray
            int64 indices with the same shape as ``tags``.

        Raises
        ------
        KeyError
            If any tag is not a node of this mesh (up to 10 are listed).
        """
        t = np.asarray(tags)
        if t.size == 0:
            return np.zeros(t.shape, dtype=np.int64)
        t = t.astype(np.int64)
        idx = np.searchsorted(self.node_tags, t)
        clipped = np.minimum(idx, max(self.n_nodes - 1, 0))
        ok = (idx < self.n_nodes) & (self.node_tags[clipped] == t) if self.n_nodes else np.zeros(t.shape, bool)
        if not np.all(ok):
            missing = np.unique(t[~ok])
            shown = ", ".join(str(int(m)) for m in missing[:10])
            more = f" (and {missing.size - 10} more)" if missing.size > 10 else ""
            raise KeyError(f"{missing.size} node tag(s) not in mesh: {shown}{more}")
        return clipped.astype(np.int64)

    def blocks_of_dim(self, dim: int) -> list[ElementBlock]:
        """Blocks whose element dimension is ``dim``."""
        return [b for b in self.blocks if b.dim == dim]

    def domain_blocks(self) -> list[ElementBlock]:
        """Blocks of the highest dimension (the elements to assemble)."""
        return self.blocks_of_dim(self.dim)

    def block(self, key: str | int | ElementType) -> ElementBlock:
        """Return the block of an element type, by name (``"tri6"``) or Gmsh type id.

        Raises
        ------
        KeyError
            If there is no such block; the message lists the available blocks.
        """
        for b in self.blocks:
            if isinstance(key, ElementType):
                if b.etype == key:
                    return b
            elif isinstance(key, str):
                if b.name.lower() == key.strip().lower():
                    return b
            elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
                if b.etype.gmsh_id == int(key):
                    return b
        avail = ", ".join(f"{b.name} (id {b.etype.gmsh_id})" for b in self.blocks) or "none"
        raise KeyError(f"no element block {key!r}; available: {avail}")

    def _resolve_block(self, block: ElementBlock | str | int) -> ElementBlock:
        if isinstance(block, ElementBlock):
            return block
        return self.block(block)

    def group(self, key: str | int | PhysicalGroup, dim: int | None = None) -> PhysicalGroup:
        """Find a physical group by name or tag.

        Parameters
        ----------
        key : str or int
            Name (exact match first, then case-insensitive, then the
            ``"{dim}D:{tag}"`` label of unnamed groups) or physical tag.
        dim : int, optional
            Restrict the search to groups of this dimension.

        Raises
        ------
        KeyError
            No group matches (the message lists all group labels).
        ValueError
            Several groups match (pass ``dim=``).
        """
        if isinstance(key, PhysicalGroup):
            return key
        pool = [g for g in self.physical_groups if dim is None or g.dim == dim]
        if isinstance(key, str):
            matches = [g for g in pool if g.name == key]
            if not matches:
                low = key.strip().lower()
                matches = [g for g in pool if g.name.lower() == low]
            if not matches:
                matches = [g for g in pool if g.label.lower() == key.strip().lower()]
        elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            matches = [g for g in pool if g.tag == int(key)]
        else:
            raise TypeError(f"group key must be a name (str) or tag (int), got {type(key).__name__}")
        if not matches:
            labels = ", ".join(repr(g.label) for g in self.physical_groups) or "none"
            where = f" of dimension {dim}" if dim is not None else ""
            raise KeyError(f"no physical group {key!r}{where}; available: {labels}")
        if len(matches) > 1:
            cands = ", ".join(f"{g.label!r} (dim={g.dim}, tag={g.tag})" for g in matches)
            raise ValueError(
                f"physical group {key!r} is ambiguous: {cands}; pass dim= to select one"
            )
        return matches[0]

    def group_names(self) -> list[str]:
        """Labels of all physical groups in ``(dim, tag)`` order."""
        return [g.label for g in self.physical_groups]

    def group_nodes(self, key: str | int | PhysicalGroup, dim: int | None = None) -> np.ndarray:
        """Sorted node indices of a physical group (a copy)."""
        return self.group(key, dim).node_indices.copy()

    def group_elements(
        self, key: str | int | PhysicalGroup, dim: int | None = None
    ) -> list[ElementBlock]:
        """Element blocks restricted to a physical group's entities (empty blocks omitted)."""
        g = self.group(key, dim)
        out = []
        for b in self.blocks_of_dim(g.dim):
            mask = np.isin(b.entity_tags, g.entity_tags)
            if mask.any():
                out.append(b.subset(mask))
        return out

    def coordinates(self, ndim: int | None = None) -> np.ndarray:
        """Node coordinates ``nodes[:, :ndim]`` (a copy).

        ``ndim`` defaults to 2 for a planar mesh of dimension <= 2, else 3.
        """
        if ndim is None:
            ndim = 2 if (self.dim <= 2 and self.is_planar) else 3
        if ndim not in (1, 2, 3):
            raise ValueError(f"ndim must be 1, 2 or 3, got {ndim}")
        return np.ascontiguousarray(self.nodes[:, :ndim])

    # ------------------------------------------------------------------ geometry checks

    def signed_measures(self, block: ElementBlock | str | int) -> np.ndarray:
        """Signed corner-based area (2D) or volume (3D) of every element of a block.

        2D: ``0.5 * cross_z(x_b - x_a, x_c - x_a)`` using x, y (requires a
        planar mesh). 3D: ``det[x_b - x_a, x_c - x_a, x_d - x_a] / 6``, with
        ``(a, b, c[, d]) = etype.orientation_corners``. Positive means the
        element has the same orientation as the Gmsh reference element. For
        quadrilaterals/hexahedra the magnitude is a corner measure, not the
        exact area/volume.

        Raises
        ------
        ValueError
            For blocks of dimension < 2, or 2D blocks of a non-planar mesh.
        """
        b = self._resolve_block(block)
        if b.dim < 2:
            raise ValueError(f"signed measure is undefined for {b.dim}D elements ({b.name})")
        corners = b.etype.orientation_corners
        if not corners:
            raise ValueError(f"no orientation rule for element family {b.etype.family!r}")
        x = self.nodes
        c = b.connectivity
        xa = x[c[:, corners[0]]]
        e1 = x[c[:, corners[1]]] - xa
        e2 = x[c[:, corners[2]]] - xa
        if b.dim == 2:
            if not self.is_planar:
                raise ValueError(
                    "2D signed areas need a mesh in an x-y plane; this mesh is not planar"
                )
            return 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        e3 = x[c[:, corners[3]]] - xa
        det = (
            e1[:, 0] * (e2[:, 1] * e3[:, 2] - e2[:, 2] * e3[:, 1])
            - e1[:, 1] * (e2[:, 0] * e3[:, 2] - e2[:, 2] * e3[:, 0])
            + e1[:, 2] * (e2[:, 0] * e3[:, 1] - e2[:, 1] * e3[:, 0])
        )
        return det / 6.0

    def _unsigned_measures(self, b: ElementBlock) -> np.ndarray:
        """|measure| for any block: length (1D), area (2D, also non-planar), |volume| (3D)."""
        x = self.nodes
        c = b.connectivity
        if b.dim == 0 or len(b) == 0:
            return np.full(len(b), np.inf)
        if b.dim == 1:
            return np.linalg.norm(x[c[:, 1]] - x[c[:, 0]], axis=1)
        if b.dim == 2 and not self.is_planar:
            a, bb, cc = b.etype.orientation_corners[:3]
            e1 = x[c[:, bb]] - x[c[:, a]]
            e2 = x[c[:, cc]] - x[c[:, a]]
            cr = np.stack(
                [
                    e1[:, 1] * e2[:, 2] - e1[:, 2] * e2[:, 1],
                    e1[:, 2] * e2[:, 0] - e1[:, 0] * e2[:, 2],
                    e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0],
                ],
                axis=1,
            )
            return 0.5 * np.linalg.norm(cr, axis=1)
        return np.abs(self.signed_measures(b))

    def _orientation_checkable(self, b: ElementBlock) -> bool:
        return bool(b.etype.orientation_corners) and (
            b.dim == 3 or (b.dim == 2 and self.is_planar)
        )

    def fix_orientation(self) -> int:
        """Reverse inverted elements in place.

        Every 3D block, and every 2D block if the mesh is planar, has its
        elements with negative signed measure renumbered with
        ``etype.reverse_permutation`` (mid-side/interior nodes are permuted
        consistently). Non-planar 2D blocks (shells) are left untouched.

        Returns
        -------
        int
            Total number of elements flipped.
        """
        flipped = 0
        for b in self.blocks:
            if not self._orientation_checkable(b) or len(b) == 0:
                continue
            neg = self.signed_measures(b) < 0
            k = int(np.count_nonzero(neg))
            if k:
                b.connectivity[neg] = b.connectivity[neg][:, b.etype.reverse_permutation]
                flipped += k
        return flipped

    def _used_nodes(self) -> np.ndarray:
        used = np.zeros(self.n_nodes, dtype=bool)
        for b in self.blocks:
            used[b.connectivity.ravel()] = True
        return used

    def prune_unused_nodes(self) -> int:
        """Remove nodes referenced by no element block, in place.

        Connectivity and physical group node indices are remapped (pruned
        nodes are dropped from groups); ascending tag order is preserved.

        Returns
        -------
        int
            Number of nodes removed.
        """
        used = self._used_nodes()
        removed = int(self.n_nodes - np.count_nonzero(used))
        if removed == 0:
            return 0
        new_index = np.cumsum(used, dtype=np.int64) - 1
        self.nodes = np.ascontiguousarray(self.nodes[used])
        self.node_tags = np.ascontiguousarray(self.node_tags[used])
        for b in self.blocks:
            b.connectivity = np.ascontiguousarray(new_index[b.connectivity])
        for g in self.physical_groups:
            keep = g.node_indices[used[g.node_indices]]
            g.node_indices = new_index[keep]
        return removed

    def _count_duplicate_nodes(self) -> int:
        n = self.n_nodes
        if n < 2:
            return 0
        tol = 1e-10 * self._diagonal()
        try:
            from scipy.spatial import cKDTree
        except ImportError:  # pragma: no cover - scipy is a dependency
            q = np.round(self.nodes / tol) if tol > 0 else self.nodes
            _, counts = np.unique(q, axis=0, return_counts=True)
            return int(np.sum(counts * (counts - 1) // 2))
        pairs = cKDTree(self.nodes).query_pairs(r=tol, output_type="ndarray")
        return int(len(pairs))

    def check(self) -> MeshReport:
        """Check mesh quality and FE-readiness.

        Counts inverted elements (orientation-checkable blocks only),
        degenerate elements (``|measure| <= 1e-12 * h**dim`` with ``h`` the
        bounding-box diagonal, or a repeated node), unused nodes and
        coincident node pairs, and collects warnings about missing boundary
        elements / physical groups.

        Returns
        -------
        MeshReport
        """
        h = self._diagonal()
        n_elements: dict[str, int] = {}
        inverted: dict[str, int] = {}
        degenerate: dict[str, int] = {}
        warnings: list[str] = []
        for b in self.blocks:
            n_elements[b.name] = len(b)
            if len(b) == 0:
                degenerate[b.name] = 0
                if self._orientation_checkable(b):
                    inverted[b.name] = 0
                continue
            srt = np.sort(b.connectivity, axis=1)
            bad = np.any(srt[:, 1:] == srt[:, :-1], axis=1) if b.num_nodes > 1 else np.zeros(len(b), bool)
            tol = 1e-12 * h ** b.dim if b.dim > 0 else -np.inf
            if self._orientation_checkable(b):
                m = self.signed_measures(b)
                small = np.abs(m) <= tol
                inverted[b.name] = int(np.count_nonzero((m < 0) & ~small & ~bad))
            else:
                small = self._unsigned_measures(b) <= tol
            degenerate[b.name] = int(np.count_nonzero(bad | small))

        unused = int(self.n_nodes - np.count_nonzero(self._used_nodes()))
        duplicates = self._count_duplicate_nodes()
        d = self.dim

        if not self.blocks:
            warnings.append("mesh has no elements")
        if d >= 2 and not self.blocks_of_dim(d - 1):
            warnings.append(
                f"no elements of dimension {d - 1}: boundary conditions can only be applied to "
                "node sets / physical groups. In Gmsh, put boundary curves/surfaces in Physical "
                "groups (Mesh.SaveAll=0 drops unassigned elements when saving)"
            )
        if not self.physical_groups:
            warnings.append("no physical groups defined")
        for g in self.physical_groups:
            if not self.group_elements(g):
                warnings.append(f"physical group '{g.label}' has no elements")
        if d == 2 and not self.is_planar:
            warnings.append("2D mesh is not in an x-y plane; element orientation not checked")
        n_inv = sum(inverted.values())
        if n_inv:
            warnings.append(f"{n_inv} inverted element(s); call Mesh.fix_orientation()")
        n_deg = sum(degenerate.values())
        if n_deg:
            warnings.append(f"{n_deg} degenerate element(s) (zero size or repeated node)")
        if unused:
            warnings.append(f"{unused} node(s) not used by any element; call Mesh.prune_unused_nodes()")
        if duplicates:
            warnings.append(
                f"{duplicates} coincident node pair(s): the mesh may not be conforming"
            )
        return MeshReport(
            n_nodes=self.n_nodes,
            n_elements=n_elements,
            inverted=inverted,
            degenerate=degenerate,
            unused_nodes=unused,
            duplicate_nodes=duplicates,
            warnings=warnings,
        )

    # ------------------------------------------------------------------ display

    def summary(self) -> str:
        """Multi-line human-readable description of the mesh."""
        lo, hi = self.bounding_box
        fmt = lambda v: "(" + ", ".join(f"{x:.6g}" for x in v) + ")"  # noqa: E731
        lines = [
            f"Mesh from: {self.source if self.source else '<in-memory>'}",
            f"  dimension:  {self.dim}" + ("  (planar, x-y)" if self.is_planar and self.dim <= 2 else ""),
            f"  nodes:      {self.n_nodes}",
            f"  bbox:       min {fmt(lo)}  max {fmt(hi)}",
            "  element blocks:",
        ]
        if not self.blocks:
            lines.append("    none")
        for b in sorted(self.blocks, key=lambda b: (-b.dim, b.etype.gmsh_id)):
            role = "domain" if b.dim == self.dim else "boundary" if b.dim == self.dim - 1 else ""
            lines.append(
                f"    {b.name:<10s} {len(b):>10d} elements  (dim {b.dim}, order {b.order}, "
                f"{b.num_nodes} nodes, Gmsh type {b.etype.gmsh_id}){'  ' + role if role else ''}"
            )
        lines.append("  physical groups:")
        if not self.physical_groups:
            lines.append("    none")
        for g in self.physical_groups:
            nel = sum(len(b) for b in self.group_elements(g))
            name = repr(g.name) if g.name else "(unnamed)"
            lines.append(
                f"    dim {g.dim}  tag {g.tag:<5d} {name:<20s} {nel:>8d} elements {g.node_indices.size:>8d} nodes"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        elems = {b.name: len(b) for b in sorted(self.blocks, key=lambda b: (-b.dim, b.etype.gmsh_id))}
        return (
            f"Mesh(dim={self.dim}, nodes={self.n_nodes}, elements={elems}, "
            f"groups={self.group_names()})"
        )
