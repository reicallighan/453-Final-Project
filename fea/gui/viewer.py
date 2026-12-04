"""3D model view: PyVista (VTK) embedded in Qt, with click-to-select of entities."""

from __future__ import annotations

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtWidgets
from vtkmodules.vtkRenderingCore import vtkCellPicker

from .project import DisplayData, Fixture, Load, Project

# categorical colours (fixed order, from the project's chart palette)
COLOR_FIXTURE = "#257de0"     # blue
COLOR_LOAD = "#ec4647"        # red
COLOR_SELECT = "#f2a600"      # yellow
COLOR_HIGHLIGHT = "#00b894"   # aqua: item chosen in the sidebar
COLOR_SURFACE = "#d6dae0"
COLOR_EDGE = "#3c4048"
COLOR_MESH_EDGE = "#6b7078"
BACKGROUND = "#f4f5f7"


def _spread(points: np.ndarray, k: int) -> np.ndarray:
    """Indices of ``k`` points spread evenly over the set (farthest-point sampling)."""
    chosen = [0]
    dist = np.linalg.norm(points - points[0], axis=1)
    for _ in range(1, k):
        i = int(np.argmax(dist))
        chosen.append(i)
        dist = np.minimum(dist, np.linalg.norm(points - points[i], axis=1))
    return np.asarray(chosen)


class ModelViewer(QtWidgets.QWidget):
    """Interactive view of a :class:`Project`.

    Left-drag rotates, right-drag zooms, middle-drag pans (VTK defaults). A left
    *click* (no drag) selects the entity under the cursor in the current selection
    mode (points, edges or faces); Ctrl+click adds/removes; clicking empty space clears.
    """

    selectionChanged = QtCore.Signal(int, list)   # dim, tags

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
        self.selection: tuple[int, list[int]] = (2, [])
        self._actors: dict[int, object] = {}
        self._datasets: dict[int, pv.PolyData] = {}
        self._overlay_actors: list = []
        self._select_actors: list = []
        self._picker = vtkCellPicker()
        self._picker.SetTolerance(0.004)
        self._press = None
        if self.plotter.iren is not None:          # None when rendering off-screen (tests)
            iren = self.plotter.iren.interactor
            iren.AddObserver("LeftButtonPressEvent", self._on_press, 10.0)
            iren.AddObserver("LeftButtonReleaseEvent", self._on_release, 10.0)
        self.plotter.add_axes(color="#30343b")
        self._show_empty()

    # ------------------------------------------------------------------ building the scene
    def _show_empty(self) -> None:
        self.plotter.add_text("Open a model (File > Open) or create one (New shape)",
                              position="upper_left", font_size=11, color="#30343b", name="hint")

    def set_project(self, project: Project, *, reset_camera: bool = True) -> None:
        """(Re)draw the geometry or mesh of ``project``."""
        self.project = project
        self.plotter.clear_actors()
        self._actors.clear()
        self._datasets.clear()
        self._overlay_actors.clear()
        self._select_actors.clear()
        self._highlight_actors.clear()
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

    def _on_press(self, iren, _event) -> None:
        self._press = iren.GetEventPosition()

    def _on_release(self, iren, _event) -> None:
        if self._press is None or self.project is None or not self.project.has_model:
            return
        x, y = iren.GetEventPosition()
        x0, y0 = self._press
        self._press = None
        if abs(x - x0) + abs(y - y0) > 4:      # it was a drag (rotate), not a click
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
        actors = self._entity_overlay(ld.dim, ld.tags, COLOR_LOAD, width=6, lift=1.5)
        pts, nrm, ent = self._sample(ld.dim, ld.tags, max_points=20)
        if not len(pts):
            return actors
        length = 0.07 * self.project.size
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

    def screenshot(self, path: str) -> None:
        self.plotter.screenshot(path)

    def close(self) -> None:  # noqa: D401
        self.plotter.close()
        super().close()
