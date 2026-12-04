"""Quick-look plots of an imported :class:`~fea.mesh.mesh.Mesh` with matplotlib.

matplotlib is an optional dependency: it is imported only when :func:`plot_mesh` is
called, so ``import fea`` works without it.

Planar 2D (and 1D) meshes are drawn in an ordinary x-y axes: domain elements as light
polygons with dark edges, boundary physical groups (curves, points) on top in a fixed
categorical color order. 3D meshes (and non-planar shells) are drawn as their outer
surface with ``mpl_toolkits.mplot3d``; boundary surface groups are colored.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from fea.mesh.mesh import ElementBlock, Mesh, PhysicalGroup

__all__ = ["plot_mesh", "GROUP_COLORS"]

#: Categorical colors for physical groups, assigned in this FIXED order (never cycled).
GROUP_COLORS: tuple[str, ...] = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
OTHER_COLOR = "#8c8c8c"      # groups beyond the 8th, all drawn alike and labelled 'other'

INK = "#191919"              # primary text (titles, legend, labels)
INK_SECONDARY = "#666666"    # axis ticks and axis titles
AXIS_COLOR = "#c2c2c2"       # spines
FACE_COLOR = "#eef0f2"       # element fill (light neutral)
EDGE_COLOR = "#4d4d4d"       # element edges (dark gray)
SURFACE = "#ffffff"          # chart surface; used as a ring around point markers

_LABEL_WARN_LIMIT = 2000

# Outward-oriented faces (local corner indices, Gmsh ordering) of positively oriented
# volume elements, split by face size.
_TRI_FACES = {
    "tetrahedron": ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
    "prism": ((0, 2, 1), (3, 4, 5)),
    "pyramid": ((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
    "hexahedron": (),
}
_QUAD_FACES = {
    "tetrahedron": (),
    "prism": ((0, 1, 4, 3), (0, 3, 5, 2), (1, 2, 5, 4)),
    "pyramid": ((0, 3, 2, 1),),
    "hexahedron": ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                   (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
}


def _import_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "plot_mesh needs matplotlib: pip install matplotlib "
            "(or pip install -e .[plot])") from exc
    return plt


def _group_colors(groups: list["PhysicalGroup"]) -> list[tuple["PhysicalGroup", str, bool]]:
    """(group, color, is_other) in fixed order; groups past the palette become gray 'other'."""
    out = []
    for i, g in enumerate(groups):
        if i < len(GROUP_COLORS):
            out.append((g, GROUP_COLORS[i], False))
        else:
            out.append((g, OTHER_COLOR, True))
    return out


def _line_node_order(block: "ElementBlock") -> np.ndarray:
    """Local node order along a line element (Gmsh stores end nodes first, then interior)."""
    return np.argsort(block.etype.local_coords[:, 0], kind="stable")


def _style_axes_2d(ax) -> None:
    for spine in ax.spines.values():
        spine.set_color(AXIS_COLOR)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def _default_title(mesh: "Mesh") -> str:
    name = Path(mesh.source).name if mesh.source else "Mesh"
    counts = ", ".join(f"{len(b):,} {b.name}" for b in mesh.domain_blocks())
    return f"{name}  ({mesh.n_nodes:,} nodes; {counts})" if counts else name


def _legend_handles(shown, kind_of):
    """Build proxy artists: one per group (first 8), plus one 'other (n groups)' entry."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    def handle(kind, color):
        if kind == "point":
            return Line2D([], [], linestyle="none", marker="o", markersize=8,
                          markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.5)
        if kind == "line":
            return Line2D([], [], color=color, linewidth=2.5, solid_capstyle="round")
        return Patch(facecolor=color, edgecolor=EDGE_COLOR, linewidth=0.5)

    handles = [handle(kind_of(g), c) for g, c, other in shown if not other]
    labels = [g.label for g, _, other in shown if not other]
    others = [g for g, _, other in shown if other]
    if others:
        handles.append(handle(kind_of(others[0]), OTHER_COLOR))
        labels.append(f"other ({len(others)} groups)")
    return handles, labels


def _add_legend(ax, handles, labels, *, below: bool) -> None:
    """Legend outside the axes: below wide meshes, to the right of tall ones.

    The 'below' position is offset by a fixed distance in points (clearing the tick
    labels and the x-axis title) so it never overlaps them, however flat the axes is.
    """
    from matplotlib.transforms import offset_copy

    common = dict(frameon=False, fontsize=9, labelcolor=INK, handlelength=2.0)
    if ax.figure.get_layout_engine() is None:
        # user-supplied figure without constrained/tight layout: an outside legend
        # would be cut off, so keep it inside the axes on a translucent surface
        common.update(frameon=True, framealpha=0.85, edgecolor=AXIS_COLOR)
        ax.legend(handles, labels, loc="best", **common)
        return
    if below:
        transform = offset_copy(ax.transAxes, fig=ax.figure, y=-34, units="points")
        leg = ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                        bbox_transform=transform, ncol=min(len(handles), 4),
                        columnspacing=1.5, borderaxespad=0.0, **common)
    else:
        leg = ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                        borderaxespad=0.0, **common)
    leg.set_in_layout(True)


def plot_mesh(mesh: "Mesh", ax=None, *, show_groups: bool = True, node_labels: bool = False,
              element_labels: bool = False, title: str | None = None):
    """Draw a mesh with matplotlib and return the Axes.

    Parameters
    ----------
    mesh : Mesh
        Mesh to draw (from :func:`fea.mesh.load_mesh` or :func:`fea.mesh.from_gmsh_model`).
    ax : matplotlib Axes, optional
        Axes to draw into. For 3D meshes it must be a 3D axes
        (``fig.add_subplot(projection="3d")``). A new figure is created if omitted.
    show_groups : bool, default True
        Draw the lower-dimensional physical groups (boundary curves / points in 2D,
        boundary surfaces in 3D) in categorical colors, with a legend when two or more
        groups are shown.
    node_labels, element_labels : bool, default False
        Annotate nodes / elements with their Gmsh tags. Only readable for small meshes.
    title : str, optional
        Axes title. Default: file name plus node/element counts.

    Returns
    -------
    matplotlib.axes.Axes
        The axes that was drawn into (an ``Axes3D`` for 3D meshes).

    Notes
    -----
    Higher-order elements are drawn with straight edges between their corner nodes;
    higher-order boundary lines (line3, line4) follow all of their nodes.
    """
    plt = _import_pyplot()
    if not mesh.blocks:
        raise ValueError("mesh has no elements to plot")
    if title is None:
        title = _default_title(mesh)
    if (node_labels or element_labels) and mesh.n_nodes > _LABEL_WARN_LIMIT:
        warnings.warn(f"labelling {mesh.n_nodes} nodes/elements will be slow and unreadable",
                      stacklevel=2)
    if mesh.dim <= 2 and mesh.is_planar:
        return _plot_planar(plt, mesh, ax, show_groups, node_labels, element_labels, title)
    return _plot_3d(plt, mesh, ax, show_groups, node_labels, element_labels, title)


# --------------------------------------------------------------------------- 2D / 1D
def _plot_planar(plt, mesh, ax, show_groups, node_labels, element_labels, title):
    from matplotlib.collections import LineCollection, PolyCollection

    xy = mesh.nodes[:, :2]
    lo, hi = mesh.bounding_box
    width, height = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    aspect = height / width if width > 0 else 1.0

    groups = [g for g in mesh.physical_groups if g.dim < mesh.dim] if show_groups else []
    shown = _group_colors(groups)
    legend_below = aspect < 0.6

    if ax is None:
        # size the figure to the mesh so the equal-aspect axes fills it
        fig_w = 8.0
        legend_right = (not legend_below) and len(shown) >= 2
        plot_w = fig_w - 0.9 - (1.6 if legend_right else 0.0)
        plot_h = min(max(plot_w * aspect, 0.6), 7.0)
        extra = 0.95 + (0.35 if (legend_below and len(shown) >= 2) else 0.0)
        fig = plt.figure(figsize=(fig_w, plot_h + extra), layout="constrained")
        ax = fig.add_subplot()

    # domain elements
    for block in mesh.domain_blocks():
        if block.dim == 2:
            verts = xy[block.corner_connectivity]                     # (n, k, 2)
            ax.add_collection(PolyCollection(
                verts, facecolors=FACE_COLOR, edgecolors=EDGE_COLOR, linewidths=0.6,
                zorder=1))
        elif block.dim == 1:
            segs = xy[block.connectivity[:, _line_node_order(block)]]
            ax.add_collection(LineCollection(segs, colors=EDGE_COLOR, linewidths=1.0, zorder=1))
        else:  # a mesh of points only
            pts = xy[block.connectivity[:, 0]]
            ax.scatter(pts[:, 0], pts[:, 1], s=12, color=EDGE_COLOR, zorder=1)

    # boundary groups on top (lines before points so points stay visible)
    def kind_of(g):
        return "point" if g.dim == 0 else "line"

    for g, color, _ in sorted(shown, key=lambda s: -s[0].dim):
        blocks = mesh.group_elements(g.tag, dim=g.dim)
        if g.dim == 1 and blocks:
            for b in blocks:
                segs = xy[b.connectivity[:, _line_node_order(b)]]
                ax.add_collection(LineCollection(segs, colors=color, linewidths=2.5,
                                                 capstyle="round", zorder=3))
        elif len(g.node_indices):
            # point groups, or a curve group whose line elements were not saved
            pts = xy[g.node_indices]
            ax.scatter(pts[:, 0], pts[:, 1], s=64, color=color, edgecolors=SURFACE,
                       linewidths=1.5, zorder=4)

    if node_labels:
        used = np.unique(np.concatenate([b.connectivity.ravel() for b in mesh.blocks]))
        for i in used:
            ax.annotate(str(mesh.node_tags[i]), xy[i], xytext=(2, 2), textcoords="offset points",
                        fontsize=6, color=INK_SECONDARY, zorder=5)
    if element_labels:
        for block in mesh.domain_blocks():
            centers = xy[block.corner_connectivity].mean(axis=1)
            for tag, c in zip(block.element_tags, centers):
                ax.text(c[0], c[1], str(tag), fontsize=6, color=INK, ha="center",
                        va="center", zorder=5)

    pad = 0.03 * max(width, height, 1e-12)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    _style_axes_2d(ax)
    _set_title(ax, title, shown)
    if len(shown) >= 2:
        handles, labels = _legend_handles(shown, kind_of)
        _add_legend(ax, handles, labels, below=legend_below)
    return ax


def _set_title(ax, title, shown):
    ax.set_title(title, color=INK, fontsize=10)
    if len(shown) == 1:   # a single group gets no legend box: name it at the top right
        g, _, _ = shown[0]
        ax.set_title(f"highlighted: {g.label}", color=INK_SECONDARY, fontsize=8, loc="right")


# --------------------------------------------------------------------------- 3D
def _exterior_faces(mesh) -> list[np.ndarray]:
    """Faces (as arrays of node indices, outward ordered) that belong to exactly one
    domain element. Returns one array per face size (triangles, quadrilaterals)."""
    out = []
    for size, table in ((3, _TRI_FACES), (4, _QUAD_FACES)):
        faces = []
        for block in mesh.domain_blocks():
            local = table.get(block.etype.family, ())
            if local:
                corners = block.corner_connectivity
                faces.append(corners[:, np.asarray(local)].reshape(-1, size))
        if not faces:
            continue
        faces = np.concatenate(faces)
        keys = np.sort(faces, axis=1)
        _, first, counts = np.unique(keys, axis=0, return_index=True, return_counts=True)
        out.append(faces[first[counts == 1]])
    return out


def _match_rows(candidates: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Boolean mask over rows of `candidates` whose sorted node set occurs in `targets`."""
    if len(targets) == 0 or len(candidates) == 0:
        return np.zeros(len(candidates), dtype=bool)
    a, b = np.sort(candidates, axis=1), np.sort(targets, axis=1)
    _, inv = np.unique(np.concatenate([a, b]), axis=0, return_inverse=True)
    inv = inv.ravel()
    return np.isin(inv[: len(a)], inv[len(a):])


_VIEW_ELEV = 28.0
_VIEW_AZIMS = (-58.0, -122.0, 122.0, 58.0)   # first = default; others tried if they show more


def _eye(elev: float, azim: float) -> np.ndarray:
    e, a = np.radians(elev), np.radians(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _plot_3d(plt, mesh, ax, show_groups, node_labels, element_labels, title):
    from matplotlib.colors import to_rgba
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    X = mesh.nodes
    groups = [g for g in mesh.physical_groups if g.dim < mesh.dim] if show_groups else []
    shown = _group_colors(groups)
    solid = mesh.dim == 3

    own_figure = ax is None
    if own_figure:
        # constrained layout handles 3D axes poorly (clips the z label): fixed margins,
        # with a right-hand margin for the legend when there is one
        wide = len(shown) >= 2
        fig = plt.figure(figsize=(9.0 if wide else 8.0, 5.6))
        ax = fig.add_subplot(projection="3d")
        fig.subplots_adjust(left=0.0, right=0.80 if wide else 0.92, bottom=0.03, top=0.93)
    elif getattr(ax, "name", "") != "3d":
        raise ValueError("this mesh is 3D (or a non-planar shell): pass an Axes created with "
                         "fig.add_subplot(projection='3d')")

    if solid:
        face_sets = _exterior_faces(mesh)
    else:  # non-planar shell: the elements themselves are the surface
        face_sets = [b.corner_connectivity for b in mesh.domain_blocks() if b.dim == 2]

    # Which surface group (index into `shown`) each outer face belongs to (-1: none).
    owners = []
    for faces in face_sets:
        owner = np.full(len(faces), -1, dtype=np.int64)
        for k, (g, _, _) in enumerate(shown):
            if g.dim != 2:
                continue
            targets = [b.corner_connectivity for b in mesh.group_elements(g.tag, dim=2)
                       if b.corner_connectivity.shape[1] == faces.shape[1]]
            if targets:
                hit = _match_rows(faces, np.concatenate(targets))
            elif len(g.node_indices):
                # surface elements not saved in the file: use the group's node set
                hit = np.isin(faces, g.node_indices).all(axis=1)
            else:
                continue
            owner[hit & (owner < 0)] = k
        owners.append(owner)

    # Unit normals and areas (corner triangle 0-1-2; fine for shading/visibility).
    normals, areas = [], []
    for faces in face_sets:
        P = X[faces]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        a = np.linalg.norm(n, axis=1)
        normals.append(n / np.where(a > 0, a, 1.0)[:, None])
        areas.append(0.5 * a * (2.0 if faces.shape[1] == 4 else 1.0))

    # Pick the view that shows the most surface groups (outward normals face the eye).
    def visible(azim):
        eye = _eye(_VIEW_ELEV, azim)
        vis = []
        for k, (g, _, _) in enumerate(shown):
            if g.dim != 2:
                vis.append(True)
                continue
            tot = seen = 0.0
            for n, a, o in zip(normals, areas, owners):
                m = o == k
                tot += a[m].sum()
                seen += (a[m] * np.clip(n[m] @ eye, 0.0, None)).sum()
            vis.append(not solid or tot == 0.0 or seen > 0.05 * tot)
        return vis

    azim, vis = _VIEW_AZIMS[0], visible(_VIEW_AZIMS[0])
    if solid and not all(vis):
        for cand in _VIEW_AZIMS[1:]:
            v = visible(cand)
            if sum(v) > sum(vis):
                azim, vis = cand, v

    # Gentle Lambert shading (keeps the group colors recognizable, unlike shade=True).
    light = _eye(_VIEW_ELEV + 25.0, azim - 35.0)
    palette = np.array([to_rgba(c) for _, c, _ in shown] + [to_rgba(FACE_COLOR)])
    for faces, n, owner in zip(face_sets, normals, owners):
        lam = np.abs(n @ light) if not solid else np.clip(n @ light, 0.0, 1.0)
        rgba = palette[np.where(owner >= 0, owner, len(shown))].copy()
        lo_i = np.where(owner >= 0, 0.80, 0.74)
        rgba[:, :3] *= (lo_i + (1.0 - lo_i) * lam)[:, None]
        ax.add_collection3d(Poly3DCollection(
            X[faces], facecolors=rgba, edgecolors=EDGE_COLOR, linewidths=0.25))

    for g, color, _ in shown:
        if g.dim == 1:
            for b in mesh.group_elements(g.tag, dim=1):
                ax.add_collection3d(Line3DCollection(
                    X[b.connectivity[:, _line_node_order(b)]], colors=color, linewidths=2.5))
        elif g.dim == 0 and len(g.node_indices):
            p = X[g.node_indices]
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=64, color=color, edgecolors=SURFACE,
                       linewidths=1.5, depthshade=False)

    if node_labels:
        used = np.unique(np.concatenate([b.connectivity.ravel() for b in mesh.blocks]))
        for i in used:
            ax.text(*X[i], str(mesh.node_tags[i]), fontsize=6, color=INK_SECONDARY)
    if element_labels:
        for block in mesh.domain_blocks():
            centers = X[block.corner_connectivity].mean(axis=1)
            for tag, c in zip(block.element_tags, centers):
                ax.text(*c, str(tag), fontsize=6, color=INK, ha="center", va="center")

    lo, hi = mesh.bounding_box
    size = max(float(np.max(hi - lo)), 1e-12)
    extent = np.maximum(hi - lo, 1e-3 * size)
    ax.set_xlim(lo[0], lo[0] + extent[0])
    ax.set_ylim(lo[1], lo[1] + extent[1])
    ax.set_zlim(lo[2], lo[2] + extent[2])
    ax.set_box_aspect(tuple(extent), zoom=1.0)
    ax.view_init(elev=_VIEW_ELEV, azim=azim)
    for axis, label, ext in zip((ax.xaxis, ax.yaxis, ax.zaxis), "xyz", extent):
        axis.set_major_locator(MaxNLocator(nbins=max(2, int(round(6 * ext / size)))))
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis._axinfo["grid"]["color"] = "#e7e7e7"   # recessive gridlines
        axis.label.set_color(INK_SECONDARY)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.tick_params(colors=INK_SECONDARY, labelsize=7)
    _set_title(ax, title, shown)

    def kind_of(g: Any) -> str:
        return {0: "point", 1: "line"}.get(g.dim, "surface")

    if len(shown) >= 2:
        handles, labels = _legend_handles(shown, kind_of)
        labels = [lab if vis[k] or k >= len(GROUP_COLORS) else f"{lab} (on the far side)"
                  for k, lab in enumerate(labels)]
        if own_figure:   # in the right-hand margin reserved above
            ax.figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.78, 0.88),
                             frameon=False, fontsize=9, labelcolor=INK)
        else:
            ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0),
                      frameon=False, fontsize=9, labelcolor=INK)
    return ax
