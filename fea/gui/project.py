"""The FEA model behind the GUI (no Qt here, so it can be tested and scripted).

A :class:`Project` owns a Gmsh session and holds:

* the geometry (opened from a file or built as a simple shape),
* fixtures and loads attached to geometric entities (points, edges, faces),
* the assigned material, 2D thickness and plane stress/strain choice,
* mesh settings and the resulting :class:`~fea.mesh.Mesh`.

When the model is meshed, every fixture and load becomes a Gmsh physical group,
so the mesh carries the node/element sets that :class:`~fea.boundary_conditions.LoadCase`
needs.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..boundary_conditions import LoadCase
from ..materials import Material
from ..mesh.gmsh_io import from_gmsh_model
from ..mesh.mesh import Mesh

__all__ = [
    "Project",
    "Fixture",
    "Load",
    "MeshSettings",
    "EntityInfo",
    "DisplayData",
    "OPEN_FILE_FILTER",
    "SHAPES",
]

GEOMETRY_EXTENSIONS = (".step", ".stp", ".iges", ".igs", ".brep", ".xao", ".geo")
STL_EXTENSIONS = (".stl",)
SOLIDWORKS_EXTENSIONS = (".sldprt",)
MESH_EXTENSIONS = (".msh",)
SUPPORTED_EXTENSIONS = GEOMETRY_EXTENSIONS + STL_EXTENSIONS + SOLIDWORKS_EXTENSIONS + MESH_EXTENSIONS

OPEN_FILE_FILTER = (
    "All supported (*.step *.stp *.iges *.igs *.brep *.geo *.stl *.sldprt *.msh);;"
    "STEP (*.step *.stp);;IGES (*.iges *.igs);;SolidWorks part (*.sldprt);;STL (*.stl);;"
    "Gmsh geometry (*.geo);;Gmsh mesh (*.msh);;BREP (*.brep);;All files (*)"
)

DIM_NAMES = {0: "Point", 1: "Edge", 2: "Face", 3: "Volume"}

#: Simple shapes for "New shape": kind -> (label, model dimension, [(param, label, default)])
SHAPES = {
    "rectangle": ("Rectangle (2D)", 2, [("width", "Width (mm)", 100.0), ("height", "Height (mm)", 20.0)]),
    "plate_with_hole": ("Plate with hole (2D)", 2, [("width", "Width (mm)", 100.0),
                                                    ("height", "Height (mm)", 50.0),
                                                    ("radius", "Hole radius (mm)", 10.0)]),
    "box": ("Box (3D)", 3, [("length", "Length x (mm)", 100.0), ("width", "Width y (mm)", 40.0),
                            ("height", "Height z (mm)", 20.0)]),
    "cylinder": ("Cylinder (3D)", 3, [("radius", "Radius (mm)", 10.0), ("length", "Length z (mm)", 100.0)]),
}

_FEA_GROUP_PREFIX = "fea_"


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityInfo:
    """A geometric entity the user can select."""

    dim: int
    tag: int
    measure: float | None       # length / area / volume (model units), if known
    centroid: tuple[float, float, float]

    @property
    def label(self) -> str:
        unit = {1: "mm", 2: "mm²", 3: "mm³"}.get(self.dim, "")
        if self.measure and self.dim > 0:
            m = self.measure
            size = f"  ({m:,.0f} {unit})" if m >= 1000 else f"  ({m:.4g} {unit})"
        else:
            size = ""
        return f"{DIM_NAMES[self.dim]} {self.tag}{size}"


@dataclass(frozen=True)
class Fixture:
    """A support on geometric entities: the listed displacement components are zero."""

    name: str
    dim: int
    tags: tuple[int, ...]
    components: str = "xyz"     # any of "x", "y", "z"; all of them = fully fixed

    def describe(self, ndim: int = 3) -> str:
        comps = "".join(c for c in self.components if c in "xyz"[:ndim])
        kind = "Fixed" if len(comps) == ndim else "Fixed " + ", ".join(comps.upper())
        return f"{kind} on {_entities_text(self.dim, self.tags)}"


@dataclass(frozen=True)
class Load:
    """A load on geometric entities.

    kind "force": total force (N) along ``direction``; spread uniformly over edges/faces,
    split equally between several points.
    kind "pressure": MPa normal to the surface, positive pushes into the body.
    kind "traction": MPa (force per area) along ``direction``.
    """

    name: str
    kind: str
    dim: int
    tags: tuple[int, ...]
    magnitude: float
    direction: tuple[float, float, float] | None = None

    def vector(self, ndim: int = 3) -> np.ndarray:
        """Load vector (magnitude times unit direction), first ``ndim`` components."""
        if self.direction is None:
            raise ValueError(f"{self.name}: a {self.kind} load has no direction vector")
        d = np.asarray(self.direction, dtype=float)
        return (self.magnitude * d / np.linalg.norm(d))[:ndim]

    @property
    def unit(self) -> str:
        return "N" if self.kind == "force" else "MPa"

    def describe(self) -> str:
        where = _entities_text(self.dim, self.tags)
        if self.kind == "pressure":
            return f"Pressure {self.magnitude:g} MPa on {where}"
        return f"{self.kind.capitalize()} {self.magnitude:g} {self.unit} {_direction_text(self.direction)} on {where}"


@dataclass(frozen=True)
class MeshSettings:
    size: float | None = None   # max element size (mm); None = automatic
    order: int = 1              # 1 linear, 2 quadratic
    quads: bool = False         # 2D only: recombine into quadrilaterals


@dataclass
class DisplayData:
    """Triangles/quads, lines and points to draw, tagged with their geometric entity."""

    points: np.ndarray                     # (N, 3)
    faces: list[np.ndarray] = field(default_factory=list)   # connectivity per cell (3 or 4 nodes)
    face_entity: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    line_entity: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    vertex_tags: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    is_mesh: bool = False                  # True: the analysis mesh; False: a preview tessellation


def _entities_text(dim: int, tags) -> str:
    tags = list(tags)
    name = DIM_NAMES[dim].lower() + ("s" if len(tags) > 1 else "")
    shown = ", ".join(str(t) for t in tags[:6]) + (", ..." if len(tags) > 6 else "")
    return f"{name} {shown}"


def _direction_text(direction) -> str:
    if direction is None:
        return "normal"
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    for i, axis in enumerate("XYZ"):
        if np.allclose(d, np.eye(3)[i]):
            return f"+{axis}"
        if np.allclose(d, -np.eye(3)[i]):
            return f"-{axis}"
    return "along (" + ", ".join(f"{x:.3g}" for x in d) + ")"


# ---------------------------------------------------------------------------
# Project
# ---------------------------------------------------------------------------


class Project:
    """One FEA model: geometry + fixtures + loads + material + mesh (owns a Gmsh session)."""

    def __init__(self) -> None:
        import gmsh

        self._gmsh = gmsh
        self._owns_session = not gmsh.isInitialized()
        if self._owns_session:
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        self.custom_materials: list[Material] = []
        self._reset()

    # ------------------------------------------------------------------ state
    def _reset(self) -> None:
        self.source_path: Path | None = None
        self.name = "untitled"
        self.model_dim = 0
        self.fixtures: list[Fixture] = []
        self.loads: list[Load] = []
        self.material: Material | None = None
        self.thickness = 1.0
        self.plane = "stress"            # 2D: "stress" or "strain"
        self.mesh_settings = MeshSettings()
        self.mesh: Mesh | None = None
        self.mesh_is_current = False
        self._mesh_only = False          # opened a .msh: no geometry to re-mesh
        self._stl_source: Path | None = None
        self._preview = False
        self._counter = {"fixture": 0, "load": 0}
        self._fea_groups: list[tuple[int, int]] = []

    def close(self) -> None:
        """Finalize the Gmsh session (if this project started it)."""
        if self._owns_session and self._gmsh.isInitialized():
            self._gmsh.finalize()

    @property
    def has_model(self) -> bool:
        return self.model_dim > 0

    @property
    def ndim(self) -> int:
        """Displacement components per node (2 for 2D models, 3 for 3D)."""
        return 2 if self.model_dim == 2 else 3

    @property
    def is_mesh_only(self) -> bool:
        return self._mesh_only

    # ------------------------------------------------------------------ loading
    def open(self, path: str | os.PathLike) -> None:
        """Open a geometry or mesh file (STEP, IGES, BREP, GEO, STL, SLDPRT, MSH)."""
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"file not found: {p}")
        ext = p.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"{p.name}: unsupported file type {ext!r}")
        if ext in SOLIDWORKS_EXTENSIONS:
            from ..cad_import import convert_sldprt_to_step

            self._load_file(convert_sldprt_to_step(p), display_name=p.name, source=p)
        else:
            self._load_file(p, display_name=p.name, source=p)

    def _load_file(self, p: Path, *, display_name: str, source: Path) -> None:
        gmsh = self._gmsh
        self._begin_new_model()
        ext = p.suffix.lower()
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")   # STEP/IGES -> mm (see docs)
        try:
            gmsh.merge(str(p))
        except Exception as exc:
            self._reset_model()
            raise RuntimeError(f"Gmsh could not read {display_name}: {exc}") from exc
        if ext in STL_EXTENSIONS:
            self._stl_source = p
            self._make_stl_volume()
        elif ext in MESH_EXTENSIONS:
            if not len(gmsh.model.mesh.getElementTypes()):
                self._reset_model()
                raise ValueError(f"{display_name} contains no mesh")
            self._mesh_only = True
        self._finish_load(display_name, source)

    def _make_stl_volume(self) -> None:
        """Turn an STL triangulation into selectable faces and a meshable volume."""
        gmsh = self._gmsh
        gmsh.model.mesh.classifySurfaces(40 * math.pi / 180, True, True, math.pi)
        gmsh.model.mesh.createGeometry()
        surfaces = [t for _, t in gmsh.model.getEntities(2)]
        if not surfaces:
            raise ValueError("the STL file contains no triangles")
        try:
            loop = gmsh.model.geo.addSurfaceLoop(surfaces)
            gmsh.model.geo.addVolume([loop])
            gmsh.model.geo.synchronize()
        except Exception:
            gmsh.model.geo.synchronize()   # open surface: keep it as a surface model

    def new_shape(self, kind: str, **params: float) -> None:
        """Create a simple test geometry (see :data:`SHAPES`)."""
        if kind not in SHAPES:
            raise ValueError(f"unknown shape {kind!r}; choose from {', '.join(SHAPES)}")
        label, _, spec = SHAPES[kind]
        values = {name: float(params.get(name, default)) for name, _, default in spec}
        if any(v <= 0 for v in values.values()):
            raise ValueError("all dimensions must be positive")
        gmsh = self._gmsh
        self._begin_new_model()
        occ = gmsh.model.occ
        if kind == "rectangle":
            occ.addRectangle(0, 0, 0, values["width"], values["height"])
        elif kind == "plate_with_hole":
            w, h, r = values["width"], values["height"], values["radius"]
            if 2 * r >= min(w, h):
                raise ValueError("the hole must be smaller than the plate")
            plate = occ.addRectangle(0, 0, 0, w, h)
            hole = occ.addDisk(w / 2, h / 2, 0, r, r)
            occ.cut([(2, plate)], [(2, hole)])
        elif kind == "box":
            occ.addBox(0, 0, 0, values["length"], values["width"], values["height"])
        elif kind == "cylinder":
            occ.addCylinder(0, 0, 0, 0, 0, values["length"], values["radius"])
        occ.synchronize()
        dims = ", ".join(f"{v:g}" for v in values.values())
        self._finish_load(f"{label.split(' (')[0]} {dims}", None)

    def _begin_new_model(self) -> None:
        keep_custom = self.custom_materials
        self._reset()
        self.custom_materials = keep_custom
        self._gmsh.clear()
        self._gmsh.model.add("fea")

    def _reset_model(self) -> None:
        self._gmsh.clear()
        self._gmsh.model.add("fea")
        self.model_dim = 0

    def _finish_load(self, display_name: str, source: Path | None) -> None:
        gmsh = self._gmsh
        dim = int(gmsh.model.getDimension())
        if dim < 2:
            self._reset_model()
            raise ValueError(f"{display_name}: the model has no surfaces or volumes (dimension {dim})")
        self.model_dim = dim
        self.name = display_name
        self.source_path = source
        if dim == 2:
            lo, hi = self.bounding_box()
            # OCC bounding boxes are padded by ~1e-7, so allow a small relative thickness
            if abs(hi[2] - lo[2]) > 1e-5 * max(1.0, float(np.linalg.norm(hi - lo))):
                self._reset_model()
                raise ValueError(f"{display_name}: 2D models must lie in the x-y plane")
        self._ensure_preview()

    # ------------------------------------------------------------------ queries
    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        b = self._gmsh.model.getBoundingBox(-1, -1)
        lo, hi = np.array(b[:3]), np.array(b[3:])
        if self._mesh_only or not np.all(np.isfinite(lo)) or np.any(hi < lo):
            nodes = self._gmsh.model.mesh.getNodes()[1].reshape(-1, 3)
            lo, hi = nodes.min(axis=0), nodes.max(axis=0)
        return lo, hi

    @property
    def size(self) -> float:
        """Bounding-box diagonal (mm)."""
        lo, hi = self.bounding_box()
        return float(np.linalg.norm(hi - lo)) or 1.0

    def default_mesh_size(self) -> float:
        return round(self.size / 30.0, 3 - int(math.floor(math.log10(self.size / 30.0))) - 1)

    def entities(self, dim: int) -> list[EntityInfo]:
        """Geometric entities of dimension ``dim`` (for lists in the dialogs)."""
        gmsh = self._gmsh
        out = []
        for d, tag in gmsh.model.getEntities(dim):
            try:
                measure = float(gmsh.model.occ.getMass(d, tag)) if d > 0 else None
            except Exception:
                measure = None
            if d == 0:
                try:
                    c = gmsh.model.getValue(0, tag, [])
                except Exception:
                    b = gmsh.model.getBoundingBox(0, tag)
                    c = [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2]
            else:
                b = gmsh.model.getBoundingBox(d, tag)
                c = [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2]
            out.append(EntityInfo(d, int(tag), measure, tuple(float(x) for x in c)))
        return out

    def named_groups(self) -> list[tuple[str, int, tuple[int, ...]]]:
        """Physical groups defined in the opened file: (name, dim, entity tags)."""
        gmsh = self._gmsh
        out = []
        for d, t in gmsh.model.getPhysicalGroups():
            if (d, t) in self._fea_groups:
                continue
            name = gmsh.model.getPhysicalName(d, t).strip() or f"{DIM_NAMES[d]} group {t}"
            ents = tuple(int(e) for e in gmsh.model.getEntitiesForPhysicalGroup(d, t))
            if ents:
                out.append((name, int(d), ents))
        return out

    def allowed_dims(self, what: str) -> list[int]:
        """Entity dimensions a fixture / load kind can be applied to."""
        boundary = self.model_dim - 1
        if what == "fixture":
            return list(range(0, self.model_dim))
        if what == "force":
            return [0, boundary]
        if what in ("pressure", "traction"):
            return [boundary]
        raise ValueError(what)

    # ------------------------------------------------------------------ fixtures & loads
    def _check_entities(self, dim: int, tags, allowed: list[int], what: str) -> tuple[int, ...]:
        if not self.has_model:
            raise ValueError("open or create a model first")
        tags = tuple(sorted({int(t) for t in tags}))
        if not tags:
            raise ValueError(f"select at least one {' / '.join(DIM_NAMES[d].lower() for d in allowed)} "
                             f"for the {what}")
        if dim not in allowed:
            raise ValueError(f"a {what} can be applied to "
                             f"{' or '.join(DIM_NAMES[d].lower() + 's' for d in allowed)}, "
                             f"not {DIM_NAMES[dim].lower()}s")
        existing = {t for _, t in self._gmsh.model.getEntities(dim)}
        missing = [t for t in tags if t not in existing]
        if missing:
            raise ValueError(f"{DIM_NAMES[dim]} {missing[0]} does not exist in the model")
        return tags

    def _next_name(self, kind: str, prefix: str) -> str:
        self._counter[kind] += 1
        return f"{prefix}-{self._counter[kind]}"

    def make_fixture(self, dim: int, tags, components: str = "xyz", name: str | None = None) -> Fixture:
        tags = self._check_entities(dim, tags, self.allowed_dims("fixture"), "fixture")
        comps = "".join(c for c in "xyz" if c in components.lower())
        if self.ndim == 2:
            if "z" in comps and comps.replace("z", "") == "":
                raise ValueError("a 2D model has no z direction")
            comps = comps.replace("z", "")
        if not comps:
            raise ValueError("choose at least one direction to fix")
        return Fixture(name or self._next_name("fixture", "Fixture"), dim, tags, comps)

    def add_fixture(self, dim: int, tags, components: str = "xyz", name: str | None = None) -> Fixture:
        """Fix the listed displacement components on entities (all = clamped)."""
        f = self.make_fixture(dim, tags, components, name)
        self.fixtures.append(f)
        return f

    def make_load(self, kind: str, dim: int, tags, magnitude: float,
                  direction=None, name: str | None = None) -> Load:
        kind = kind.lower()
        if kind not in ("force", "pressure", "traction"):
            raise ValueError(f"unknown load type {kind!r}")
        tags = self._check_entities(dim, tags, self.allowed_dims(kind), f"{kind} load")
        magnitude = float(magnitude)
        if not math.isfinite(magnitude) or magnitude == 0.0:
            raise ValueError("the load magnitude must be a non-zero number")
        if kind == "pressure":
            direction = None
        else:
            if direction is None:
                raise ValueError("choose a direction for the load")
            d = np.zeros(3)
            d[: len(direction)] = np.asarray(direction, dtype=float)[:3]
            if self.ndim == 2:
                if abs(d[2]) > 1e-12:
                    raise ValueError("a 2D model has no z direction")
                d[2] = 0.0
            n = np.linalg.norm(d)
            if not np.isfinite(n) or n == 0:
                raise ValueError("the load direction must be a non-zero vector")
            direction = tuple(float(x) for x in d / n)
            if kind == "force" and magnitude < 0:
                magnitude, direction = -magnitude, tuple(-x for x in direction)
        return Load(name or self._next_name("load", "Load"), kind, dim, tags, magnitude, direction)

    def add_load(self, kind: str, dim: int, tags, magnitude: float, direction=None,
                 name: str | None = None) -> Load:
        """Add a force (N), pressure (MPa) or traction (MPa) load on entities."""
        load = self.make_load(kind, dim, tags, magnitude, direction, name)
        self.loads.append(load)
        return load

    def replace_item(self, old, new) -> None:
        """Replace a fixture or load (after editing)."""
        items = self.fixtures if isinstance(old, Fixture) else self.loads
        items[items.index(old)] = new

    def remove_item(self, item) -> None:
        (self.fixtures if isinstance(item, Fixture) else self.loads).remove(item)

    # ------------------------------------------------------------------ material / settings
    def set_material(self, material: Material | None) -> None:
        self.material = material

    def set_2d_settings(self, thickness: float | None = None, plane: str | None = None) -> None:
        if thickness is not None:
            if not thickness > 0:
                raise ValueError("thickness must be positive")
            self.thickness = float(thickness)
        if plane is not None:
            if plane not in ("stress", "strain"):
                raise ValueError("plane must be 'stress' or 'strain'")
            self.plane = plane

    def set_mesh_settings(self, settings: MeshSettings) -> None:
        if settings.size is not None and not settings.size > 0:
            raise ValueError("element size must be positive")
        if settings.order not in (1, 2):
            raise ValueError("element order must be 1 or 2")
        if settings != self.mesh_settings:
            self.mesh_settings = settings
            self.mesh_is_current = False

    # ------------------------------------------------------------------ display
    def _ensure_preview(self) -> None:
        """Make sure there is a surface tessellation to draw (a coarse mesh for CAD)."""
        gmsh = self._gmsh
        if len(gmsh.model.mesh.getElementTypes(2)) and len(gmsh.model.mesh.getElementTypes(1)):
            self._preview = not self._mesh_only and self.mesh is None and self._stl_source is None
            return
        gmsh.model.mesh.clear()
        saved = {k: gmsh.option.getNumber(k) for k in
                 ("Mesh.MeshSizeMax", "Mesh.MeshSizeFromCurvature", "Mesh.RecombineAll", "Mesh.Algorithm")}
        try:
            gmsh.option.setNumber("Mesh.MeshSizeMax", self.size / 25.0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
            gmsh.option.setNumber("Mesh.RecombineAll", 0)
            gmsh.model.mesh.generate(2)
        finally:
            for k, v in saved.items():
                gmsh.option.setNumber(k, v)
        self._preview = True

    def display_data(self) -> DisplayData:
        """Surface cells, edge lines and corner points to draw, tagged by entity."""
        gmsh = self._gmsh
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        tags = np.asarray(tags, dtype=np.int64)
        pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
        lookup = np.full(int(tags.max()) + 1 if tags.size else 1, -1, dtype=np.int64)
        lookup[tags] = np.arange(tags.size)

        faces, face_ent = [], []
        for _, t in gmsh.model.getEntities(2):
            types, _, ntags = gmsh.model.mesh.getElements(2, t)
            for typ, nt in zip(types, ntags):
                _, _, _, nn, _, ncorner = gmsh.model.mesh.getElementProperties(int(typ))
                conn = lookup[np.asarray(nt, dtype=np.int64)].reshape(-1, nn)[:, :ncorner]
                faces.extend(conn)
                face_ent.extend([t] * len(conn))
        lines, line_ent = [], []
        for _, t in gmsh.model.getEntities(1):
            types, _, ntags = gmsh.model.mesh.getElements(1, t)
            for typ, nt in zip(types, ntags):
                _, _, _, nn, _, _ = gmsh.model.mesh.getElementProperties(int(typ))
                conn = lookup[np.asarray(nt, dtype=np.int64)].reshape(-1, nn)[:, :2]
                lines.append(conn)
                line_ent.append(np.full(len(conn), t))
        verts, vtags = [], []
        for _, t in gmsh.model.getEntities(0):
            try:
                verts.append(gmsh.model.getValue(0, t, []))
            except Exception:
                b = gmsh.model.getBoundingBox(0, t)
                verts.append([b[0], b[1], b[2]])
            vtags.append(t)
        return DisplayData(
            points=pts,
            faces=faces,
            face_entity=np.asarray(face_ent, dtype=np.int64),
            lines=np.concatenate(lines) if lines else np.zeros((0, 2), dtype=np.int64),
            line_entity=np.concatenate(line_ent) if line_ent else np.zeros(0, dtype=np.int64),
            vertices=np.asarray(verts, dtype=float).reshape(-1, 3),
            vertex_tags=np.asarray(vtags, dtype=np.int64),
            is_mesh=not self._preview,
        )

    def inward_directions(self, points: np.ndarray, normals: np.ndarray, dim: int | None = None,
                          entity_tags=None) -> tuple[np.ndarray, np.ndarray]:
        """Unit normals pointing into the material at boundary points.

        If ``dim`` and ``entity_tags`` (one per point) are given, each point is first
        moved onto its curve/face (display triangles cut corners on curved
        boundaries) and the exact geometric normal is used.

        Returns ``(points_on_boundary, inward_unit_normals)``.
        """
        gmsh = self._gmsh
        points = np.array(points, dtype=float).reshape(-1, 3)
        n = np.array(normals, dtype=float).reshape(-1, 3)
        if dim is not None and entity_tags is not None:
            for i, (p, tag) in enumerate(zip(points, entity_tags)):
                try:
                    c, _ = gmsh.model.getClosestPoint(dim, int(tag), list(p))
                    # (getClosestPoint's parametric output is not reliable for OCC curves in
                    # Gmsh 4.15 - it returns 0 - so ask for the parameter separately)
                    par = gmsh.model.getParametrization(dim, int(tag), list(c))
                    if dim == 2:
                        nn = np.asarray(gmsh.model.getNormal(int(tag), list(par)), dtype=float)
                    else:
                        t = np.asarray(gmsh.model.getDerivative(1, int(tag), list(par)), dtype=float)
                        nn = np.array([t[1], -t[0], 0.0])
                    if np.linalg.norm(nn) > 0 and np.all(np.isfinite(c)):
                        points[i], n[i] = c, nn
                except Exception:
                    pass   # discrete (STL) entities: keep the display point and normal
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        eps = 1e-4 * self.size
        domain = [t for _, t in gmsh.model.getEntities(self.model_dim)]
        lo, hi = self.bounding_box()
        centre = (lo + hi) / 2
        out = n.copy()
        for i, (p, v) in enumerate(zip(points, n)):
            try:
                ahead = any(gmsh.model.isInside(self.model_dim, t, list(p + eps * v)) for t in domain)
                behind = any(gmsh.model.isInside(self.model_dim, t, list(p - eps * v)) for t in domain)
                inside = ahead if ahead != behind else None
            except Exception:
                inside = None
            if inside is None:                      # fall back: towards the model centre
                inside = float(np.dot(centre - p, v)) > 0
            if not inside:
                out[i] = -v
        return points, out

    # ------------------------------------------------------------------ meshing
    def generate_mesh(self, settings: MeshSettings | None = None) -> Mesh:
        """Mesh the geometry with the current (or given) settings and return the mesh."""
        if not self.has_model:
            raise ValueError("open or create a model first")
        if settings is not None:
            self.set_mesh_settings(settings)
        s = self.mesh_settings
        gmsh = self._gmsh
        if self._mesh_only:
            if s.order and s.order != 1:
                gmsh.model.mesh.setOrder(s.order)
        else:
            if self._stl_source is not None:          # re-classify the STL before re-meshing
                gmsh.clear()
                gmsh.model.add("fea")
                gmsh.merge(str(self._stl_source))
                self._make_stl_volume()
            else:
                gmsh.model.mesh.clear()
            size = s.size or self.default_mesh_size()
            saved = {k: gmsh.option.getNumber(k) for k in
                     ("Mesh.MeshSizeMax", "Mesh.MeshSizeMin", "Mesh.RecombineAll",
                      "Mesh.MeshSizeFromCurvature", "Mesh.Algorithm")}
            try:
                gmsh.option.setNumber("Mesh.MeshSizeMax", size)
                gmsh.option.setNumber("Mesh.MeshSizeMin", 0)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
                if self.model_dim == 2 and s.quads:
                    gmsh.option.setNumber("Mesh.RecombineAll", 1)
                    gmsh.option.setNumber("Mesh.Algorithm", 8)   # frontal-Delaunay for quads
                gmsh.model.mesh.generate(self.model_dim)
                if s.order > 1:
                    gmsh.model.mesh.setOrder(s.order)
            except Exception as exc:
                raise RuntimeError(f"meshing failed: {exc}") from exc
            finally:
                for k, v in saved.items():
                    gmsh.option.setNumber(k, v)
        self._preview = False
        self._sync_groups()
        self.mesh = from_gmsh_model()
        self.mesh_is_current = True
        return self.mesh

    def _sync_groups(self) -> None:
        """(Re)create the physical groups for the domain, fixtures and loads."""
        gmsh = self._gmsh
        if self._fea_groups:
            try:
                gmsh.model.removePhysicalGroups(self._fea_groups)
            except Exception:
                pass
        self._fea_groups = []

        def add(dim, tags, name):
            t = gmsh.model.addPhysicalGroup(dim, list(tags), name=name)
            self._fea_groups.append((dim, t))

        add(self.model_dim, [t for _, t in gmsh.model.getEntities(self.model_dim)], f"{_FEA_GROUP_PREFIX}domain")
        for i, f in enumerate(self.fixtures):
            add(f.dim, f.tags, f"{_FEA_GROUP_PREFIX}fixture_{i}")
        for i, ld in enumerate(self.loads):
            add(ld.dim, ld.tags, f"{_FEA_GROUP_PREFIX}load_{i}")

    def build_load_case(self) -> LoadCase:
        """Supports and loads on the current mesh, as a :class:`LoadCase`."""
        if self.mesh is None:
            raise ValueError("mesh the model first")
        self._sync_groups()
        self.mesh = from_gmsh_model()
        lc = LoadCase(self.mesh, thickness=self.thickness if self.ndim == 2 else 1.0, name=self.name)
        for i, f in enumerate(self.fixtures):
            lc.fix(f"{_FEA_GROUP_PREFIX}fixture_{i}", f.components[: 3])
        for i, ld in enumerate(self.loads):
            group = f"{_FEA_GROUP_PREFIX}load_{i}"
            if ld.kind == "pressure":
                lc.distributed_load(group, pressure=ld.magnitude)
            elif ld.kind == "traction":
                lc.distributed_load(group, traction=ld.vector(self.ndim))
            elif ld.dim == 0:
                nodes = self.mesh.group_nodes(group)
                for n in nodes:
                    lc.point_load(ld.vector(self.ndim) / len(nodes), node=int(n))
            else:
                lc.distributed_load(group, total_force=ld.vector(self.ndim))
        return lc

    # ------------------------------------------------------------------ checks
    def issues(self) -> list[tuple[str, str]]:
        """Readiness checks: list of (level, message), level "ok" / "warning"."""
        if not self.has_model:
            return [("warning", "No model: open a file or create a shape")]
        out = []
        out.append(("ok", f"Material: {self.material.name}") if self.material else
                   ("warning", "No material assigned (Material Library)"))
        out.append(("ok", f"{len(self.fixtures)} fixture(s)") if self.fixtures else
                   ("warning", "No fixtures: the part could move freely"))
        out.append(("ok", f"{len(self.loads)} load(s)") if self.loads else ("warning", "No loads"))
        if self.mesh is None:
            out.append(("warning", "Not meshed yet (Mesh button)"))
        elif not self.mesh_is_current:
            out.append(("warning", "Mesh settings changed: re-mesh"))
        else:
            report = self.mesh.check()
            out.append(("ok" if report.ok else "warning",
                        f"Mesh: {self.mesh.n_elements} elements, {self.mesh.n_nodes} nodes"
                        + ("" if report.ok else " (mesh check found problems)")))
        return out

    def summary_lines(self) -> list[str]:
        lines = [f"{self.name}: {self.model_dim}D model"]
        if self.model_dim == 2:
            lines.append(f"thickness {self.thickness:g} mm, plane {self.plane}")
        return lines
