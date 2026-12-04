"""fea.mesh.plotting.plot_mesh with the non-interactive Agg backend."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

from fea.mesh.element_types import element_type_from_name  # noqa: E402
from fea.mesh.gmsh_io import load_mesh  # noqa: E402
from fea.mesh.mesh import ElementBlock, Mesh, PhysicalGroup  # noqa: E402
from fea.mesh.plotting import plot_mesh  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def _handle_colors(handle) -> set[str]:
    cols = set()
    for getter in ("get_color", "get_markerfacecolor", "get_markeredgecolor", "get_edgecolor", "get_facecolor"):
        fn = getattr(handle, getter, None)
        if fn is None:
            continue
        try:
            val = fn()
        except Exception:  # noqa: BLE001
            continue
        arr = np.atleast_2d(np.asarray(matplotlib.colors.to_rgba_array(val)))
        for row in arr:
            if row[3] > 0:
                cols.add(to_hex(row[:3]))
    return cols


def _legend_handles(legend):
    return getattr(legend, "legend_handles", None) or getattr(legend, "legendHandles", [])


@pytest.fixture
def mixed(cfg):
    return load_mesh(cfg.DATA_DIR / "mixed_2d_v22.msh")


def test_plot_2d_returns_axes_with_legend(mixed):
    ax = plot_mesh(mixed)
    assert isinstance(ax, Axes)
    assert ax.name != "3d"
    legend = ax.get_legend()
    assert legend is not None, "legend expected with >= 2 groups shown"
    labels = [t.get_text() for t in legend.get_texts()]
    assert "fixed" in labels and "load" in labels
    assert ax.get_xlabel() == "x" and ax.get_ylabel() == "y"
    assert ax.get_aspect() in (1.0, "equal")
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    assert xmin <= 0 and xmax >= 3 and ymin <= 0 and ymax >= 0.75
    ax.figure.canvas.draw()


def test_group_colors_from_fixed_palette(mixed):
    ax = plot_mesh(mixed)
    handles = _legend_handles(ax.get_legend())
    assert len(handles) >= 2
    used = set()
    for h in handles:
        c = _handle_colors(h) & set(PALETTE)
        assert c, f"legend handle {h} uses no palette color"
        used |= c
    n_groups = len([g for g in mixed.physical_groups if g.dim < mixed.dim])
    assert used == set(PALETTE[:n_groups])


def test_legend_text_not_series_colored(mixed):
    legend = plot_mesh(mixed).get_legend()
    for t in legend.get_texts():
        assert to_hex(t.get_color()) not in PALETTE


def test_plot_into_given_axes_with_title(mixed):
    fig, ax = plt.subplots()
    out = plot_mesh(mixed, ax=ax, title="My mesh")
    assert out is ax
    assert ax.get_title() == "My mesh"


def test_plot_labels(mixed):
    ax = plot_mesh(mixed, node_labels=True, element_labels=True)
    texts = [t.get_text() for t in ax.texts]
    for tag in ("17", "42", "100"):
        assert tag in texts
    for etag in ("101", "205", "150"):
        assert etag in texts


def test_plot_without_groups(mixed):
    ax = plot_mesh(mixed, show_groups=False)
    assert isinstance(ax, Axes)
    assert ax.get_legend() is None


def test_plot_generated_2d_mesh(square_geo):
    m = load_mesh(square_geo(lc=0.2), order=2)
    ax = plot_mesh(m)
    assert isinstance(ax, Axes)
    assert ax.get_legend() is not None  # bottom/right/top/left groups
    ax.figure.canvas.draw()


def test_plot_3d(write_model):
    p, _ = write_model("box.msh", kind="box", size=0.4, save_all=True)
    m = load_mesh(p)
    assert m.dim == 3
    ax = plot_mesh(m)
    assert isinstance(ax, Axes)
    assert ax.name == "3d"
    ax.figure.canvas.draw()


def test_plot_tet_only_mesh_uses_boundary_faces(cfg):
    m = load_mesh(cfg.DATA_DIR / "tets_3d_v22.msh")
    # drop the tri3 block so the plot has to find the faces that occur exactly once
    m3 = Mesh(m.nodes, m.node_tags, [b for b in m.blocks if b.dim == 3])
    ax = plot_mesh(m3)
    assert ax.name == "3d"
    ax.figure.canvas.draw()


def test_more_than_eight_groups_noted_as_other():
    n = 10
    nodes = np.array([[i, 0, 0] for i in range(n + 1)] + [[0, 1, 0]], dtype=float)
    tags = np.arange(1, n + 3)
    line = ElementBlock(etype=element_type_from_name("line2"),
                        connectivity=np.array([[i, i + 1] for i in range(n)]),
                        element_tags=np.arange(1, n + 1), entity_tags=np.arange(1, n + 1))
    tri = ElementBlock(etype=element_type_from_name("tri3"), connectivity=np.array([[0, n, n + 1]]),
                       element_tags=np.array([100]), entity_tags=np.array([100]))
    groups = [PhysicalGroup(dim=1, tag=i, name=f"g{i}", entity_tags=np.array([i]),
                            node_indices=np.array([i - 1, i])) for i in range(1, n + 1)]
    m = Mesh(nodes, tags, [line, tri], groups)
    ax = plot_mesh(m)
    labels = " ".join(t.get_text() for t in ax.get_legend().get_texts()).lower()
    assert "other" in labels
    assert "g1" in labels
