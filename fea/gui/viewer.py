"""3D model view: PyVista (VTK) embedded in Qt, with click-to-select of entities."""

from __future__ import annotations

import math
import time

import numpy as np
from . import vtk_guard

vtk_guard.install()   # before PyVista: tolerate optional VTK modules blocked by Windows

import pyvista as pv  # noqa: E402
from pyvistaqt import QtInteractor  # noqa: E402
from PySide6 import QtCore, QtWidgets
from vtkmodules.vtkRenderingCore import vtkCellPicker  # noqa: E402

from . import units
from .project import DisplayData, Fixture, Load, Project

# categorical colours (fixed order, from the project's chart palette)
COLOR_FIXTURE = "#257de0"     # blue
COLOR_LOAD = "#ec4647"        # red
COLOR_SELECT = "#f2a600"      # yellow
COLOR_HIGHLIGHT = "#00b894"   # aqua: item chosen in the sidebar
COLOR_SPLIT = "#8a5cf6"       # violet: split lines (toolbar / sidebar icon)
COLOR_CONTROL = "#008a17"     # green: mesh controls (as the Mesh button)
COLOR_SURFACE = "#d6dae0"
COLOR_EDGE = "#3c4048"
COLOR_MESH_EDGE = "#6b7078"
BACKGROUND = "#f4f5f7"


# ---------------------------------------------------------------------------
# result colour maps (from the project's chart palette): one hue light->dark for
# magnitudes, blue <-> grey <-> red for signed values; never a rainbow.
# ---------------------------------------------------------------------------
_BLUE_RAMP = ["#e8f1fc", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
_RED_RAMP = ["#fdeeee", "#f9cfcf", "#f4a5a5", "#ef7777", "#ec4647", "#cf3233", "#a82425", "#7e1a1b"]
_DIVERGING = ["#0e3d7e", "#1b64be", "#519ced", "#9dc8f7", "#efefef", "#f4a5a5", "#ef7777", "#cf3233", "#7e1a1b"]


def _cmap(colors, name):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(name, colors)


# SolidWorks-style rainbow: blue (low) -> cyan -> green -> yellow -> red (high). Asked for by the
# team so results look like SolidWorks Simulation; the single-hue palettes below stay available
# ("accessible") because red/green scales are hard to read with colour-vision deficiency.
_SOLIDWORKS = ["#0000ff", "#0080ff", "#00ffff", "#00ff80", "#00ff00", "#80ff00", "#ffff00", "#ff8000", "#ff0000"]
COLOR_SCHEMES = {"solidworks": "SolidWorks (blue → green → red)", "accessible": "Single hue (colour-blind safe)"}


def result_style(field: str, values: np.ndarray, scheme: str = "solidworks"):
    """(colormap, color limits) for a result field."""
    finite = values[np.isfinite(values)]
    if scheme == "solidworks":
        if field == "Factor of safety":
            hi = float(min(finite.max(), max(3.0, 2 * finite.min()))) if finite.size else 3.0
            return _cmap(_SOLIDWORKS[::-1], "sw_fos"), (0.0, max(hi, 1e-9))       # red = low safety
        lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
        if hi - lo <= 1e-12 * max(1.0, abs(hi)):
            hi = lo + max(1e-12, abs(lo) * 1e-6)
        return _cmap(_SOLIDWORKS, "solidworks"), (lo, hi)
    if field == "Factor of safety":
        hi = float(min(finite.max(), max(3.0, 2 * finite.min()))) if finite.size else 3.0
        return _cmap(_RED_RAMP[::-1], "fos"), (0.0, max(hi, 1e-9))   # dark red = low safety
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    if lo < 0 < hi or field.startswith(("Stress", "Strain", "Displacement ", "Max principal", "Min principal")):
        m = max(abs(lo), abs(hi)) or 1.0
        return _cmap(_DIVERGING, "diverging"), (-m, m)
    return _cmap(_BLUE_RAMP, "sequential"), (min(lo, 0.0), hi if hi > 0 else 1.0)


def _surface_cells(block) -> np.ndarray:
    """Flat triangles/quads (VTK cell array) for drawing a 2D element block."""
    c = block.connectivity
    name = block.name
    if name == "tri6":     # 4 sub-triangles through the mid-side nodes
        sub = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
    elif name == "quad9":  # 4 sub-quads through mid-side and centre nodes
        sub = [[0, 4, 8, 7], [4, 1, 5, 8], [8, 5, 2, 6], [7, 8, 6, 3]]
    elif block.etype.family == "triangle":
        sub = [[0, 1, 2]]
    else:
        sub = [[0, 1, 2, 3]]
    parts = [np.hstack([np.full((len(c), 1), len(s)), c[:, s]]) for s in sub]
    return np.concatenate([p.ravel() for p in parts]).astype(np.int64)


# Gmsh -> VTK corner-node order of 3D elements (Gmsh prisms list their base the other way round)
_VTK_CELLS = {"tetrahedron": (int(pv.CellType.TETRA), None),
              "hexahedron": (int(pv.CellType.HEXAHEDRON), None),
              "prism": (int(pv.CellType.WEDGE), [0, 2, 1, 3, 5, 4]),
              "pyramid": (int(pv.CellType.PYRAMID), None)}


def volume_grid(mesh, points: np.ndarray) -> pv.UnstructuredGrid:
    """Linear (corner-node) VTK grid of a 3D mesh's solid elements, on ``points``."""
    cells, types = [], []
    for b in mesh.domain_blocks():
        vtk_type, order = _VTK_CELLS.get(b.etype.family, (None, None))
        if vtk_type is None:
            continue
        c = b.corner_connectivity
        if order is not None:
            c = c[:, order]
        cells.append(np.hstack([np.full((len(c), 1), c.shape[1]), c]).ravel())
        types.append(np.full(len(c), vtk_type, dtype=np.uint8))
    if not cells:
        raise ValueError("the mesh has no solid elements to cut")
    return pv.UnstructuredGrid(np.concatenate(cells).astype(np.int64), np.concatenate(types),
                               np.asarray(points, dtype=float))


def _spread(points: np.ndarray, k: int) -> np.ndarray:
    """Indices of ``k`` points spread evenly over the set (farthest-point sampling)."""
    chosen = [0]
    dist = np.linalg.norm(points - points[0], axis=1)
    for _ in range(1, k):
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(points - points[i], axis=1))
    return np.asarray(chosen)


def auto_scale(umax: float, size: float) -> float:
    """Deformation scale so the largest displacement shows as ~8% of the model size."""
    if umax <= 0:
        return 1.0
    s = 0.08 * size / umax
    if s <= 1.0:
        return 1.0
    mag = 10 ** np.floor(np.log10(s))
    return float(np.floor(s / mag) * mag)     # round down to 1 significant digit


class ModelViewer(QtWidgets.QWidget):
    """Interactive view of a :class:`Project`.

    Left-drag rotates, right-drag zooms, middle-drag pans (VTK defaults). A left
    *click* (no drag) selects the entity under the cursor in the current selection
    mode (points, edges or faces); Ctrl+click adds/removes; clicking empty space clears.
    """

    selectionChanged = QtCore.Signal(int, list)   # dim, tags
    locationPicked = QtCore.Signal(float, float, float)   # a clicked point on the model (pick mode)
    probed = QtCore.Signal(int)                    # result node clicked in probe mode

    def __init__(self, parent=None, *, off_screen: bool = False) -> None:
        super().__init__(parent)
        self.plotter = QtInteractor(self, off_screen=off_screen)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plotter.interactor)
        self.plotter.set_background(BACKGROUND)
        try:
            self.plotter.enable_anti_aliasing("ssaa")
        except Exception:
            pass
        self.project: Project | None = None
        self._highlight_actors: list = []
        self.data: DisplayData | None = None
        self.mode = 2
        self.location_mode = False          # True: a click reports the 3D point under the cursor
        self.probe_mode = False             # True (results): a click reads the result at that spot
        self.probes: list[int] = []         # probed result nodes (kept while the field changes)
        self._probe_tree = None
        self._probe_nodes = np.zeros(0, dtype=np.int64)
        self._result_points = None
        self._result_values = None
        self._result_unit = ""
        # animation of the deformation: (dataset, undeformed points, full deformation) of the result
        self._anim = None
        self._anim_clock = 0.0
        self._anim_timer = QtCore.QTimer(self)
        self._anim_timer.setInterval(40)
        self._anim_timer.timeout.connect(self._anim_step)
        self._minmax_actors: list = []
        self.yield_marker: dict | None = None     # yield strength shown on the colour bar (see _show_yield)
        self._yield_line = None
        self._yield_observer = None
        self.selection: tuple[int, list[int]] = (2, [])
        self._actors: dict[int, object] = {}
        self._datasets: dict[int, pv.PolyData] = {}
        self._overlay_actors: list = []
        self._select_actors: list = []
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.004)
        self._press = None
        if self.plotter.iren is not None:          # None when rendering off-screen (tests)
            # pyvista's camera style swallows button-release events on the VTK interactor, so an
            # observer there never hears a click end (pyvista issue 4976). pyvista's add_observer
            # registers release events on the interaction style instead, where they arrive.
            self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
            self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        if "vtkInteractionWidgets" not in vtk_guard.stubbed:   # axes marker needs VTK widgets
            try:
                self.plotter.add_axes(color="#30343b")
            except Exception:
                pass
        self._show_empty()

    # ------------------------------------------------------------------ building the scene
    def _show_empty(self) -> None:
        self.plotter.add_text("Open a model (File > Open) or create one (New shape)",
                              position="upper_left", font_size=11, color="#30343b", name="hint")

    def set_project(self, project: Project, *, reset_camera: bool = True) -> None:
        """(Re)draw the geometry or mesh of ``project``."""
        self.project = project
        self.plotter.clear_actors()
        self._probe_tree = None                   # (results only)
        self._actors.clear()
        self._datasets.clear()
        self._overlay_actors.clear()
        self._select_actors.clear()
        self._highlight_actors.clear()
        self._clear_result_decorations()
        self.plotter.remove_actor("hint")
        if not project.has_model:
            self._show_empty()
            self.plotter.render()
            return
        self.data = d = project.display_data()
        pts = d.points
        size = project.size

        if d.faces:
            cells = np.concatenate([np.concatenate(([len(f)], f)) for f in d.faces]).astype(np.int64)
            faces = pv.PolyData(pts, faces=cells)
            faces.cell_data["entity"] = d.face_entity
            self._datasets[2] = faces
            self._actors[2] = self.plotter.add_mesh(
                faces, color=COLOR_SURFACE, show_edges=d.is_mesh, edge_color=COLOR_MESH_EDGE,
                line_width=0.6, smooth_shading=not d.is_mesh, specular=0.15, name="faces", pickable=True)
        if len(d.lines):
            cells = np.hstack([np.full((len(d.lines), 1), 2), d.lines]).astype(np.int64).ravel()
            lines = pv.PolyData(pts, lines=cells)
            lines.cell_data["entity"] = d.line_entity
            self._datasets[1] = lines
            self._actors[1] = self.plotter.add_mesh(lines, color=COLOR_EDGE, line_width=2.5, name="edges",
                                                    pickable=True)
        if len(d.vertices):
            r = 0.006 * size
            spheres = [pv.Sphere(radius=r, center=v, theta_resolution=10, phi_resolution=10)
                       for v in d.vertices]
            for s, tag in zip(spheres, d.vertex_tags):
                s.cell_data["entity"] = np.full(s.n_cells, tag)
            verts = pv.merge(spheres)
            self._datasets[0] = verts
            self._actors[0] = self.plotter.add_mesh(verts, color=COLOR_EDGE, name="vertices", pickable=True)

        self._set_mode_visuals()
        self.refresh_annotations()
        if reset_camera:
            self.reset_view()
        self.plotter.render()

    def _clear_result_decorations(self) -> None:
        # add_point_labels(name="minmax") registers "minmax-labels" and "minmax-points"
        for name in ("deform", "hint", "minmax-labels", "minmax-points", "minmax_text", "pick_marker",
                     "probes-labels", "probes-points", "section_text", "yield_line", "yield_note"):
            self.plotter.remove_actor(name)
        if self._yield_line is not None:
            for k in range(1, len(self._yield_line[0])):
                self.plotter.remove_actor(f"yield_line{k}")
        if self._yield_observer is not None:
            self.plotter.renderer.RemoveObserver(self._yield_observer)
            self._yield_observer = None
        self._yield_line = None
        self.yield_marker = None
        for actor in self._minmax_actors:
            self.plotter.remove_actor(actor)
        self._minmax_actors = []
        try:
            for title in list(self.plotter.scalar_bars.keys()):
                self.plotter.remove_scalar_bar(title)
        except Exception:
            pass

    def reset_view(self) -> None:
        if self.project is not None and self.project.model_dim == 2:
            self.plotter.view_xy()
        else:
            self.plotter.view_isometric()
        self.plotter.reset_camera()
        self.plotter.render()

    # ------------------------------------------------------------------ selection
    def set_selection_mode(self, dim: int) -> None:
        """0 = points, 1 = edges, 2 = faces."""
        self.mode = dim
        if self.selection[0] != dim:
            self.set_selection(dim, [], emit=True)
        self._set_mode_visuals()

    def _set_mode_visuals(self) -> None:
        # vertices are only shown (and pickable) in point mode, to keep the view clean
        if 0 in self._actors:
            self._actors[0].SetVisibility(self.mode == 0)
        self.plotter.render()

    def set_selection(self, dim: int, tags, *, emit: bool = False) -> None:
        self.selection = (dim, sorted(set(int(t) for t in tags)))
        for a in self._select_actors:
            self.plotter.remove_actor(a)
        self._select_actors = self._entity_overlay(dim, self.selection[1], COLOR_SELECT, width=6, lift=2.0)
        self.plotter.render()
        if emit:
            self.selectionChanged.emit(dim, list(self.selection[1]))

    def highlight(self, dim: int | None, tags=()) -> None:
        """Show entities of a sidebar item in a highlight colour (None clears)."""
        for a in self._highlight_actors:
            self.plotter.remove_actor(a)
        self._highlight_actors = []
        if dim is not None:
            self._highlight_actors = self._entity_overlay(dim, tags, COLOR_HIGHLIGHT, width=7, lift=3.0)
        self.plotter.render()

    def _on_press(self, *_args) -> None:
        self._press = self.plotter.iren.interactor.GetEventPosition()

    def _on_release(self, *_args) -> None:
        # the event may come from the interaction style, so read it from the interactor
        iren = self.plotter.iren.interactor
        if self._press is None or self.project is None or not self.project.has_model:
            return
        x, y = iren.GetEventPosition()
        x0, y0 = self._press
        self._press = None
        if abs(x - x0) + abs(y - y0) > 4:      # it was a drag (rotate), not a click
            return
        if self.probe_mode and self._probe_tree is not None:
            node = self.probe_at(x, y)
            if node is not None:
                self.add_probe(node)
            return
        if self.location_mode:
            point = self.pick_point(x, y)
            if point is not None:
                self.show_pick_marker(point)
                self.locationPicked.emit(*map(float, point))
            return
        tag = self.pick(x, y)
        dim, tags = self.selection
        if dim != self.mode:
            tags = []
        if iren.GetControlKey():
            if tag is not None:
                tags = [t for t in tags if t != tag] if tag in tags else tags + [tag]
        else:
            tags = [] if tag is None else [tag]
        self.set_selection(self.mode, tags, emit=True)

    def pick(self, x: int, y: int) -> int | None:
        """Entity tag (in the current mode) under display position (x, y), or None."""
        actor = self._actors.get(self.mode)
        if actor is None:
            return None
        self._picker.InitializePickList()
        self._picker.AddPickList(actor)
        self._picker.PickFromListOn()
        self._picker.SetTolerance(0.004 if self.mode == 2 else 0.012)
        if not self._picker.Pick(x, y, 0, self.plotter.renderer):
            return None
        cell = self._picker.GetCellId()
        if cell < 0:
            return None
        return int(self._datasets[self.mode].cell_data["entity"][cell])

    def pick_point(self, x: int, y: int):
        """3D point on the model surface under display position (x, y), or None."""
        actor = self._actors.get(2)
        if actor is None:
            return None
        picker = vtkCellPicker()
        picker.SetTolerance(0.002)
        picker.InitializePickList()
        picker.AddPickList(actor)
        picker.PickFromListOn()
        if not picker.Pick(x, y, 0, self.plotter.renderer) or picker.GetCellId() < 0:
            return None
        return np.array(picker.GetPickPosition())

    def show_pick_marker(self, point) -> None:
        self.plotter.remove_actor("pick_marker")
        if point is not None and self.project is not None:
            self.plotter.add_mesh(pv.Sphere(radius=0.01 * self.project.size, center=point), color=COLOR_SELECT,
                                  name="pick_marker", pickable=False, reset_camera=False)
        self.plotter.render()

    # ------------------------------------------------------------------ overlays
    def _entity_overlay(self, dim: int, tags, color: str, *, width: float = 5, lift: float = 1.0) -> list:
        """Actors drawing the given entities in ``color`` (on top of the model)."""
        tags = list(tags)
        if not tags or dim not in self._datasets:
            return []
        ds = self._datasets[dim]
        mask = np.isin(ds.cell_data["entity"], tags)
        if not mask.any():
            return []
        sub = ds.extract_cells(np.flatnonzero(mask))
        if dim == 2:
            actor = self.plotter.add_mesh(sub, color=color, opacity=0.85, pickable=False,
                                          show_edges=False, reset_camera=False)
            mapper = actor.GetMapper()
            mapper.SetResolveCoincidentTopologyToPolygonOffset()
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-lift, -lift * 2)
        elif dim == 1:
            actor = self.plotter.add_mesh(sub, color=color, line_width=width, pickable=False,
                                          render_lines_as_tubes=True, reset_camera=False)
        else:   # points: the vertex spheres (drawn even when vertices are hidden)
            actor = self.plotter.add_mesh(sub, color=color, pickable=False, reset_camera=False)
        return [actor]

    def refresh_annotations(self) -> None:
        """Redraw fixture and load markers from the project."""
        for a in self._overlay_actors:
            self.plotter.remove_actor(a)
        self._overlay_actors = []
        p = self.project
        if p is None or not p.has_model:
            return
        for f in p.fixtures:
            self._overlay_actors += self._fixture_glyphs(f)
        for ld in p.loads:
            self._overlay_actors += self._load_glyphs(ld)
        legend = []
        if p.fixtures:
            legend.append(["Fixtures", COLOR_FIXTURE])
        if p.loads:
            legend.append(["Loads", COLOR_LOAD])
        self.plotter.remove_legend()
        if legend:
            self.plotter.add_legend(legend, bcolor="white", border=True, size=(0.085, 0.035 * len(legend)),
                                    loc="upper right", face="rectangle")
        self.plotter.render()

    def _sample(self, dim: int, tags, max_points: int = 24):
        """Evenly spread points on the entities, their (unoriented) normals and entity tags."""
        d = self.data
        if dim == 0:
            m = np.isin(d.vertex_tags, list(tags))
            pts = d.vertices[m]
            return pts, np.zeros_like(pts), d.vertex_tags[m]
        if dim == 1:
            m = np.isin(d.line_entity, list(tags))
            seg = d.lines[m]
            ent = d.line_entity[m]
            a, b = d.points[seg[:, 0]], d.points[seg[:, 1]]
            pts = (a + b) / 2
            t = b - a
            nrm = np.column_stack([t[:, 1], -t[:, 0], np.zeros(len(t))])     # in-plane normal (2D)
        else:
            idx = np.flatnonzero(np.isin(d.face_entity, list(tags)))
            faces = [d.faces[i] for i in idx]
            ent = d.face_entity[idx]
            pts = np.array([d.points[f].mean(axis=0) for f in faces]).reshape(-1, 3)
            nrm = np.array([np.cross(d.points[f[1]] - d.points[f[0]], d.points[f[2]] - d.points[f[0]])
                            for f in faces]).reshape(-1, 3)
        if len(pts) > max_points:
            keep = _spread(pts, max_points)
            pts, nrm, ent = pts[keep], nrm[keep], ent[keep]
        return pts, nrm, ent

    def _fixture_glyphs(self, f: Fixture) -> list:
        actors = self._entity_overlay(f.dim, f.tags, COLOR_FIXTURE, width=6, lift=1.5)
        pts, nrm, ent = self._sample(f.dim, f.tags, max_points=16)
        size = 0.025 * self.project.size
        if f.kind == "hinge":                   # a pin through the hole
            try:
                axis, center, radius = self.project.hinge_geometry(f.dim, f.tags)
            except ValueError:
                return actors
            if self.project.model_dim == 3:
                proj = (pts - center) @ axis if len(pts) else np.zeros(1)
                height = float(proj.max() - proj.min()) + 2.5 * radius
                center = center + axis * float(proj.max() + proj.min()) / 2
            else:
                height = 0.02 * self.project.size
            pin = pv.Cylinder(center=center, direction=axis, radius=0.55 * radius, height=height, resolution=32)
            actors.append(self.plotter.add_mesh(pin, color=COLOR_FIXTURE, pickable=False, reset_camera=False))
            return actors
        if f.kind == "roller" and len(pts) and np.any(nrm):      # balls: free to roll along the face
            pts, dirs = self.project.inward_directions(pts, nrm, f.dim, ent)
            balls = [pv.Sphere(radius=size * 0.35, center=p - v * size * 0.4, theta_resolution=12,
                               phi_resolution=12) for p, v in zip(pts, dirs)]
            actors.append(self.plotter.add_mesh(pv.merge(balls), color=COLOR_FIXTURE, pickable=False,
                                                reset_camera=False))
            return actors
        if f.is_moving and len(pts):            # enforced displacement: arrows along the motion
            v = np.zeros(3)
            for c, val in zip(f.components, f.values):
                v["xyz".index(c)] = val
            v /= np.linalg.norm(v)
            length = 0.05 * self.project.size
            arrows = [pv.Arrow(start=p, direction=v, scale=length, tip_length=0.35, tip_radius=0.14,
                               shaft_radius=0.05) for p in pts[: 8]]
            actors.append(self.plotter.add_mesh(pv.merge(arrows), color=COLOR_FIXTURE, pickable=False,
                                                reset_camera=False))
            return actors
        if len(pts):
            size = 0.025 * self.project.size
            cones = []
            if f.dim == 0 or not np.any(nrm):
                dirs = np.tile([0.0, -1.0, 0.0] if self.project.model_dim == 2 else [0.0, 0.0, -1.0],
                               (len(pts), 1))
            else:
                pts, dirs = self.project.inward_directions(pts, nrm, f.dim, ent)
            for p, v in zip(pts, dirs):
                cones.append(pv.Cone(center=p - v * size * 0.5, direction=v, height=size,
                                     radius=size * 0.45, resolution=12))
            actors.append(self.plotter.add_mesh(pv.merge(cones), color=COLOR_FIXTURE, pickable=False,
                                                reset_camera=False))
        return actors

    def _load_glyphs(self, ld: Load) -> list:
        length = 0.07 * self.project.size
        if ld.location is not None:             # force at a point anywhere on the part
            v = np.asarray(ld.direction, dtype=float)
            p = np.asarray(ld.location, dtype=float)
            arrow = pv.Arrow(start=p - v * length * 1.4, direction=v, scale=length * 1.4, tip_length=0.3,
                             tip_radius=0.12, shaft_radius=0.04)
            dot = pv.Sphere(radius=0.008 * self.project.size, center=p)
            return [self.plotter.add_mesh(pv.merge([arrow, dot]), color=COLOR_LOAD, pickable=False,
                                          reset_camera=False)]
        actors = self._entity_overlay(ld.dim, ld.tags, COLOR_LOAD, width=6, lift=1.5)
        pts, nrm, ent = self._sample(ld.dim, ld.tags, max_points=20)
        if not len(pts):
            return actors
        if ld.kind == "moment":                 # arrows circling the axis (right-hand rule)
            axis = np.asarray(ld.direction, dtype=float) * np.sign(ld.magnitude)
            centre = pts.mean(axis=0)
            tang = np.cross(axis, pts - centre)
            keep = np.linalg.norm(tang, axis=1) > 1e-9 * self.project.size
            if keep.any():
                tang = tang[keep] / np.linalg.norm(tang[keep], axis=1, keepdims=True)
                arrows = [pv.Arrow(start=s, direction=v, scale=length * 0.8, tip_length=0.35, tip_radius=0.14,
                                   shaft_radius=0.045) for s, v in zip(pts[keep], tang)]
                actors.append(self.plotter.add_mesh(pv.merge(arrows), color=COLOR_LOAD, pickable=False,
                                                    reset_camera=False))
            return actors
        if ld.kind == "bearing":                # arrows on the loaded half, sized by cos(theta)
            try:
                axis, center, radius = self.project.hinge_geometry(ld.dim, ld.tags)
            except ValueError:
                return actors
            pts, _, _ = self._sample(ld.dim, ld.tags, max_points=48)
            rel = pts - center
            rel -= np.outer(rel @ axis, axis)
            radial = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-300)
            c = radial @ np.asarray(ld.direction, dtype=float)
            keep = c > 0.15
            if not keep.any():
                return actors
            arrows = [pv.Arrow(start=p - v * length * w, direction=v, scale=length * w, tip_length=0.3,
                               tip_radius=0.12, shaft_radius=0.04)
                      for p, v, w in zip(pts[keep], radial[keep], np.clip(c[keep], 0.3, 1.0))]
            actors.append(self.plotter.add_mesh(pv.merge(arrows), color=COLOR_LOAD, pickable=False,
                                                reset_camera=False))
            return actors
        if ld.kind == "pressure":
            pts, dirs = self.project.inward_directions(pts, nrm, ld.dim, ent)
            dirs = dirs * np.sign(ld.magnitude)
        else:
            dirs = np.tile(np.asarray(ld.direction, dtype=float), (len(pts), 1))
        starts = pts - dirs * length          # arrow tips touch the surface
        arrows = [pv.Arrow(start=s, direction=v, scale=length, tip_length=0.3, tip_radius=0.12,
                           shaft_radius=0.04) for s, v in zip(starts, dirs)]
        actors.append(self.plotter.add_mesh(pv.merge(arrows), color=COLOR_LOAD, pickable=False,
                                            reset_camera=False))
        return actors

    # ------------------------------------------------------------------ results
    def show_result(self, result, field: str, *, deformed: bool = True, scale: float | None = None,
                    edges: bool = True, reset_camera: bool = False, colors: str = "solidworks",
                    minmax: bool = True, section: tuple[int, float, bool] | None = None) -> float:
        """Colour the mesh by a result field (optionally on the deformed shape).

        ``section = (axis, position, flip)`` (3D): cut the part with the plane
        x/y/z (axis 0/1/2) = position (mm) and show the stresses inside; the part on the +axis
        side is removed (``flip``: the -axis side). Values are shown in the current display units.
        Returns the deformation scale factor used.
        """
        mesh = result.mesh
        if getattr(self, "_shown_result", None) is not result:
            self.probes = []                     # probes belong to one solution
        self._shown_result = result
        self.plotter.clear_actors()
        self.plotter.remove_legend()
        self._clear_result_decorations()
        self._actors.clear()
        self._datasets.clear()
        self._overlay_actors, self._select_actors, self._highlight_actors = [], [], []
        self._probe_tree = None
        blocks = mesh.domain_blocks() if mesh.dim == 2 else mesh.blocks_of_dim(2)
        if not blocks:     # 3D mesh without stored surface elements: nothing to draw
            return 1.0
        cells = np.concatenate([_surface_cells(b) for b in blocks])
        U = np.zeros((mesh.n_nodes, 3))
        U[:, : result.ndim] = result.displacement
        umax = float(np.linalg.norm(U, axis=1).max())
        if scale is None:
            scale = auto_scale(umax, self.project.size if self.project else 1.0)
        shift = scale * U if deformed else np.zeros_like(U)
        pts = mesh.nodes + shift
        quantity = units.field_quantity(field)
        values = units.to_display(np.asarray(result.field(field), dtype=float), quantity)
        unit = units.unit(quantity)
        self._result_points, self._result_values, self._result_unit = pts, values, unit
        self._result_field = field
        cmap, clim = result_style(field, values, colors)
        title = f"{field}" + (f" ({unit})" if unit else "")
        limits = self._limits(result, field, values)
        on_bar = [(v, label) for v, label in (limits["lines"] if limits else [])
                  if clim[0] <= v <= clim[1]]
        shown = pv.PolyData(pts, faces=cells)
        probe_nodes = None
        if section is not None and mesh.dim == 3:
            axis, position, flip = int(section[0]), float(section[1]), bool(section[2])
            grid = volume_grid(mesh, mesh.nodes)            # cut the undeformed part, then deform
            grid.point_data["shift"] = shift
            grid.point_data["value"] = values
            normal = np.zeros(3)
            normal[axis] = -1.0 if flip else 1.0
            origin = np.zeros(3)
            origin[axis] = position
            cut = grid.clip(normal=normal, origin=origin, invert=True)
            if cut.n_cells:
                cut.points = cut.points + cut.point_data["shift"]
                shown = cut
                corners = np.unique(np.concatenate([b.corner_connectivity.ravel() for b in mesh.domain_blocks()]))
                side = (mesh.nodes[corners, axis] - position) * normal[axis]
                probe_nodes = corners[side <= 1e-9 * (self.project.size if self.project else 1.0)]
            self.plotter.add_text(f"Section {'XYZ'[axis]} = {units.fmt(position, 'length', 5)}"
                                  + ("  (viewing the + side)" if flip else ""),
                                  position="lower_left", font_size=9, color="#30343b", name="section_text")
        else:
            shown.point_data["value"] = values
            shown.point_data["shift"] = shift
        self.plotter.add_mesh(shown, scalars="value", cmap=cmap, clim=clim, show_edges=edges,
                              edge_color="#5a5f66", line_width=0.4, name="result",
                              nan_color="#bbbbbb", interpolate_before_map=True,
                              # flat 2D: no shading, so colours match the scale bar exactly
                              lighting=mesh.dim == 3, ambient=0.35 if mesh.dim == 3 else 0.0,
                              annotations=dict(on_bar) if on_bar else None,
                              scalar_bar_args=dict(title=title, color="#30343b", vertical=True,
                                                   position_x=0.86, position_y=0.12, height=0.7, width=0.05,
                                                   fmt="%.3g", n_labels=6, title_font_size=12,
                                                   label_font_size=11))
        if deformed and scale > 0 and umax > 0:
            outline = pv.PolyData(mesh.nodes.copy(), faces=cells).extract_feature_edges(
                boundary_edges=True, feature_edges=mesh.dim == 3, manifold_edges=False,
                non_manifold_edges=False, feature_angle=30)
            self.plotter.add_mesh(outline, color="#9aa0a8", line_width=1.0, name="undeformed",
                                  reset_camera=False)
        if limits is not None:
            self._show_limits(limits, clim, title, on_bar)
        surface_nodes = np.unique(np.concatenate([b.connectivity.ravel() for b in blocks]))
        if probe_nodes is None:
            probe_nodes = surface_nodes
        self._set_probe_nodes(probe_nodes)
        if minmax:
            self._show_minmax(pts, surface_nodes, values, field, unit)
        self._draw_probes()
        label = (f"Deformation x{scale:.3g}" if deformed else "Undeformed shape") + \
                f"   |   max |u| = {units.fmt(umax, 'length')}"
        self.plotter.add_text(label, position="lower_right", font_size=9, color="#30343b", name="deform")
        self._anim = None
        if deformed and scale > 0 and umax > 0:
            ds = self.plotter.actors["result"].mapper.dataset
            sh = np.array(ds.point_data["shift"])
            self._anim = (ds, np.array(ds.points) - sh, sh)
        if self.animating:
            if self._anim is None:
                self.stop_animation()
            else:
                self._set_label_visibility(False)
                self._anim_step()
        if reset_camera:
            self.reset_view()
        self.plotter.render()
        return scale

    # ------------------------------------------------------------------ yield strength / FoS = 1
    YIELD_FIELDS = ("von Mises stress", "Tresca stress")

    @staticmethod
    def _short_name(name: str) -> str:
        """'Structural Steel ASTM A36' -> 'A36' (for labels on the colour bar)."""
        return name.split()[-1] if name.split() else name

    @staticmethod
    def _limits(result, field: str, values) -> dict | None:
        """Where yielding starts on the colour bar of ``field`` (display units), and a note.

        von Mises / Tresca stress: the yield strength of each material (one line per value).
        Factor of safety: 1. Returns None for other fields.
        """
        finite = values[np.isfinite(values)]
        if field == "Factor of safety":
            low = float(finite.min()) if finite.size else math.inf
            yields = low < 1.0
            text = (f"Min factor of safety {low:.3g} < 1: the part yields" if yields
                    else f"Min factor of safety {low:.3g}: no yielding")
            return {"lines": [(1.0, "FoS 1 (yield)")], "exceeded": yields, "text": text, "value": 1.0,
                    "min": low, "max": float(finite.max()) if finite.size else 0.0}
        if field not in ModelViewer.YIELD_FIELDS:
            return None
        mats = list(getattr(result, "materials", None) or [getattr(result, "material", None)])
        if not mats or mats[0] is None or not all(getattr(m, "yield_strength", None) for m in mats):
            return None
        regions = result.region_nodes() if hasattr(result, "region_nodes") else [np.arange(len(values))]
        u = f" {units.unit('stress')}"
        rows = []                                  # (ratio, max stress, yield, material)
        for m, nodes in zip(mats, regions):
            v = values[nodes] if len(nodes) else np.zeros(0)
            v = v[np.isfinite(v)]
            if not v.size:
                continue
            sy = float(units.to_display(m.yield_strength, "stress"))
            rows.append((float(v.max()) / sy, float(v.max()), sy, m))
        if not rows:
            return None
        lines: dict[float, str] = {}
        single = len({r[2] for r in rows}) == 1
        for _, _, sy, m in rows:
            label = f"Yield {sy:.3g}" if single else f"Yield {ModelViewer._short_name(m.name)} {sy:.3g}"
            lines[sy] = label if sy not in lines else f"Yield {sy:.3g}"
        ratio, vmax, sy, m = max(rows, key=lambda r: r[0])
        exceeded = ratio > 1.0
        if len(rows) == 1:
            text = (f"Max {vmax:.4g}{u} exceeds the yield strength {sy:.4g}{u}" if exceeded else
                    f"Below the yield strength {sy:.4g}{u}" + (f" (factor of safety {1 / ratio:.3g})"
                                                               if ratio > 0 else ""))
        else:
            text = (f"Max {vmax:.4g}{u} in {m.name} exceeds its yield strength {sy:.4g}{u}" if exceeded else
                    "Below the yield strength of every material"
                    + (f" (factor of safety {1 / ratio:.3g}, {m.name})" if ratio > 0 else ""))
        return {"lines": sorted(lines.items()), "exceeded": exceeded, "text": text, "value": sy,
                "max": float(finite.max()) if finite.size else 0.0}

    def _show_limits(self, limits: dict, clim, title: str, on_bar) -> None:
        """Lines across the colour bar where yielding starts (SolidWorks style) and a note
        below it. A yield line is only on the bar when the stress range reaches it, i.e. when
        that material yields somewhere."""
        color = "#c62828" if limits["exceeded"] else "#30343b"
        note = self.plotter.add_text(limits["text"], position=(0.985, 0.065), viewport=True, font_size=9,
                                     color=color, name="yield_note")
        note.GetTextProperty().SetJustificationToRight()
        self.yield_marker = dict(limits, on_bar=bool(on_bar), shown=[v for v, _ in on_bar])
        if not on_bar:
            return
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkActor2D, vtkCoordinate, vtkPolyDataMapper2D

        lines = []
        for k, (value, _label) in enumerate(on_bar):
            points = vtkPoints()
            points.SetNumberOfPoints(2)
            cells = vtkCellArray()
            cells.InsertNextCell(2, [0, 1])
            poly = vtkPolyData()
            poly.SetPoints(points)
            poly.SetLines(cells)
            coord = vtkCoordinate()
            coord.SetCoordinateSystemToDisplay()
            mapper = vtkPolyDataMapper2D()
            mapper.SetInputData(poly)
            mapper.SetTransformCoordinate(coord)
            line = vtkActor2D()
            line.SetMapper(mapper)
            line.GetProperty().SetColor(0.07, 0.07, 0.07)
            line.GetProperty().SetLineWidth(3)
            line.SetVisibility(False)                 # until the bar's place on screen is known
            self.plotter.add_actor(line, name="yield_line" if k == 0 else f"yield_line{k}", reset_camera=False)
            lines.append((line, points, poly, float(value)))
        self._yield_line = (lines, title, float(clim[0]), float(clim[1]))
        self._yield_observer = self.plotter.renderer.AddObserver("EndEvent", self._place_yield_line)

    def limit_line_points(self) -> list[tuple[float, float, float, float]]:
        """(value, x0, y, x1) in display coordinates of each line on the colour bar."""
        if self._yield_line is None:
            return []
        out = []
        for line, pts, _, value in self._yield_line[0]:
            if line.GetVisibility():
                (x0, y, _), (x1, _, _) = pts.GetPoint(0), pts.GetPoint(1)
                out.append((value, x0, y, x1))
        return out

    def yield_line_points(self):
        """Display coordinates (x0, y, x1) of the (first) line on the colour bar, or None."""
        pts = self.limit_line_points()
        return pts[0][1:] if pts else None

    def _place_yield_line(self, *_args) -> None:
        """After each render: put the lines across the colour bar at their values (the bar
        moves and resizes with the window, and its place is only known once it is drawn)."""
        if self._yield_line is None:
            return
        lines, title, lo, hi = self._yield_line
        bars = self.plotter.scalar_bars
        if title not in bars:
            return
        rect = [0, 0, 0, 0]
        bars[title].GetScalarBarRect(rect, self.plotter.renderer)
        x, y, w, h = rect
        if w <= 0 or h <= 0:
            return
        moved = False
        for line, points, poly, value in lines:
            yv = y + (value - lo) / (hi - lo) * h if hi > lo else y + h
            new = ((x - 5, yv, 0.0), (x + w + 5, yv, 0.0))
            if line.GetVisibility() and points.GetPoint(0) == new[0] and points.GetPoint(1) == new[1]:
                continue
            points.SetPoint(0, *new[0])
            points.SetPoint(1, *new[1])
            points.Modified()
            poly.Modified()
            line.SetVisibility(True)
            moved = True
        if moved:
            QtCore.QTimer.singleShot(0, self.plotter.render)     # draw them in their new place

    # ------------------------------------------------------------------ animation
    ANIMATION_PERIOD = 2.0           # seconds for undeformed -> deformed -> undeformed

    @property
    def can_animate(self) -> bool:
        return self._anim is not None

    @property
    def animating(self) -> bool:
        return self._anim_timer.isActive()

    def start_animation(self) -> bool:
        """Swing the shown result between the undeformed and the deformed shape. False if the
        result is not shown deformed."""
        if self._anim is None:
            return False
        self._anim_clock = time.monotonic()
        self._set_label_visibility(False)        # labels sit at the fully deformed points
        self._anim_timer.start()
        return True

    def stop_animation(self) -> None:
        self._anim_timer.stop()
        if self._anim is not None:
            self.set_deformation_fraction(1.0)
        self._set_label_visibility(True)

    def set_deformation_fraction(self, f: float) -> None:
        """Show ``f`` (0..1) of the current deformation scale."""
        if self._anim is None:
            return
        ds, base, shift = self._anim
        ds.points = base + float(f) * shift
        self.plotter.render()

    def _anim_step(self) -> None:
        t = (time.monotonic() - self._anim_clock) / self.ANIMATION_PERIOD
        self.set_deformation_fraction(0.5 - 0.5 * math.cos(2 * math.pi * t))

    def _set_label_visibility(self, on: bool) -> None:
        for name in ("minmax-labels", "minmax-points", "probes-labels", "probes-points"):
            actor = self.plotter.actors.get(name)
            if actor is not None:
                actor.SetVisibility(on)
        for actor in self._minmax_actors:
            try:
                actor.SetVisibility(on)
            except AttributeError:
                pass

    def _show_minmax(self, pts, used, values, field: str, unit: str) -> None:
        """Mark where the shown field is largest and smallest (on the visible surface)."""
        v = values[used]
        ok = np.isfinite(v)
        if not ok.any():
            return
        idx = used[ok]
        vmax, vmin = idx[np.argmax(values[idx])], idx[np.argmin(values[idx])]
        u = f" {unit}" if unit else ""
        # short tags at the two locations (they can sit close together), values in a corner box
        actor = self.plotter.add_point_labels(
            np.array([pts[vmax], pts[vmin]]), ["Max", "Min"], point_size=14, point_color="#111111",
            render_points_as_spheres=True, text_color="#111111", font_size=12, shape="rounded_rect",
            shape_color="white", shape_opacity=0.9, always_visible=True, name="minmax", reset_camera=False)
        text = (f"Max  {values[vmax]:.4g}{u}  at ({self._xyz_text(vmax)})\n"
                f"Min  {values[vmin]:.4g}{u}  at ({self._xyz_text(vmin)})")
        self.plotter.add_text(text, position="upper_left", font_size=10, color="#30343b", name="minmax_text")
        self._minmax_actors = [actor]

    def project_coords(self, node: int):
        """Undeformed coordinates of a result node, mm (for the min / max text)."""
        r = getattr(self, "_shown_result", None)
        if r is None:
            return ()
        return r.mesh.nodes[node, : r.ndim]

    def _xyz_text(self, node: int) -> str:
        return ", ".join(f"{units.to_display(c, 'length'):.4g}" for c in self.project_coords(node))

    # ------------------------------------------------------------------ probes
    def _set_probe_nodes(self, nodes) -> None:
        from scipy.spatial import cKDTree

        self._probe_nodes = np.asarray(nodes, dtype=np.int64)
        self._probe_tree = cKDTree(self._result_points[self._probe_nodes]) if len(self._probe_nodes) else None

    def probe_at(self, x: int, y: int) -> int | None:
        """Result node nearest to the spot under display position (x, y), or None."""
        actor = self.plotter.actors.get("result")
        if actor is None or self._probe_tree is None:
            return None
        picker = vtkCellPicker()
        picker.SetTolerance(0.002)
        picker.InitializePickList()
        picker.AddPickList(actor)
        picker.PickFromListOn()
        if not picker.Pick(x, y, 0, self.plotter.renderer) or picker.GetCellId() < 0:
            return None
        return self.nearest_node(picker.GetPickPosition())

    def nearest_node(self, point) -> int | None:
        """Shown result node nearest to a point of the (deformed) view."""
        if self._probe_tree is None:
            return None
        _, i = self._probe_tree.query(np.asarray(point, dtype=float))
        return int(self._probe_nodes[i])

    def probe_value(self, node: int) -> float:
        """Value of the shown field at a node, in display units."""
        return float(self._result_values[node])

    def add_probe(self, node: int) -> None:
        if node not in self.probes:
            self.probes.append(int(node))
        self._draw_probes()
        self.plotter.render()
        self.probed.emit(int(node))

    def clear_probes(self) -> None:
        self.probes = []
        self._draw_probes()
        self.plotter.render()

    def _draw_probes(self) -> None:
        for name in ("probes-labels", "probes-points"):
            self.plotter.remove_actor(name)
        if not self.probes or self._result_points is None:
            return
        u = f" {self._result_unit}" if self._result_unit else ""
        labels = [f"P{k + 1}: {self._result_values[n]:.4g}{u}" for k, n in enumerate(self.probes)]
        self.plotter.add_point_labels(
            self._result_points[self.probes], labels, point_size=12, point_color=COLOR_SELECT,
            render_points_as_spheres=True, text_color="#111111", font_size=11, shape="rounded_rect",
            shape_color="#fff6dc", shape_opacity=0.95, always_visible=True, name="probes", reset_camera=False)

    def screenshot(self, path: str, scale: int = 1) -> None:
        """Save the view as an image (PNG / JPG); ``scale`` 2 doubles the resolution."""
        self.plotter.render()
        self.plotter.screenshot(str(path), scale=max(1, int(scale)))

    def close(self) -> None:  # noqa: D401
        self.plotter.close()
        super().close()
