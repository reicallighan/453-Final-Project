"""The FEA model behind the GUI (no Qt here, so it can be tested and scripted).

A :class:`Project` owns a Gmsh session and holds:

* the geometry (opened from a file or built as a simple shape),
* split lines that divide faces (3D) or edges (2D) so supports and loads can act on part of one,
* fixtures and loads attached to geometric entities (points, edges, faces),
* mesh controls (smaller elements on chosen points, edges or faces),
* the assigned material, 2D thickness and plane stress/strain choice,
* mesh settings and the resulting :class:`~fea.mesh.Mesh`.

Every change is recorded, so it can be undone and redone (:meth:`Project.undo`), and the
whole model can be saved to and opened from a ``.feaproj`` project file
(:mod:`fea.gui.project_file`). Lengths are mm, forces N and stresses MPa throughout; the GUI
converts for display (:mod:`fea.gui.units`).

When the model is meshed, every fixture and load becomes a Gmsh physical group,
so the mesh carries the node/element sets that :class:`~fea.boundary_conditions.LoadCase`
needs.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..boundary_conditions import LoadCase
from ..materials import Material
from ..mesh.gmsh_io import from_gmsh_model
from ..mesh.mesh import Mesh
from ..solver import StaticResult, solve_static
from . import split_lines as _split
from . import units
from .split_lines import SplitLine

__all__ = [
    "Project",
    "Fixture",
    "Load",
    "MaterialAssignment",
    "SplitLine",
    "MeshControl",
    "MeshSettings",
    "EntityInfo",
    "DisplayData",
    "OPEN_FILE_FILTER",
    "SHAPES",
    "STL_UNITS",
    "stl_size",
]

PROJECT_EXTENSION = ".feaproj"
GEOMETRY_EXTENSIONS = (".step", ".stp", ".iges", ".igs", ".brep", ".xao", ".geo")
STL_EXTENSIONS = (".stl",)
#: Length units an STL file can be in (STL stores bare numbers), as mm per file unit.
STL_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}
SOLIDWORKS_EXTENSIONS = (".sldprt",)
MESH_EXTENSIONS = (".msh",)
SUPPORTED_EXTENSIONS = GEOMETRY_EXTENSIONS + STL_EXTENSIONS + SOLIDWORKS_EXTENSIONS + MESH_EXTENSIONS

OPEN_FILE_FILTER = (
    "All supported (*.feaproj *.step *.stp *.iges *.igs *.brep *.geo *.stl *.sldprt *.msh);;"
    "FEA project (*.feaproj);;STEP (*.step *.stp);;IGES (*.iges *.igs);;SolidWorks part (*.sldprt);;STL (*.stl);;"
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
    "bonded_strips": ("Two bonded strips (2D)", 2, [("width1", "Width of part 1, x (mm)", 50.0),
                                                     ("width2", "Width of part 2, x (mm)", 50.0),
                                                     ("height", "Height (mm)", 20.0)]),
    "bonded_blocks": ("Two bonded blocks (3D)", 3, [("length1", "Length of block 1, x (mm)", 50.0),
                                                     ("length2", "Length of block 2, x (mm)", 50.0),
                                                     ("width", "Width y (mm)", 40.0),
                                                     ("height", "Height z (mm)", 20.0)]),
}

_FEA_GROUP_PREFIX = "fea_"


def stl_size(path: str | os.PathLike) -> np.ndarray:
    """Bounding-box size (dx, dy, dz) of an STL file in its own (unknown) unit.

    Reads binary and ASCII STL directly, without Gmsh, so the GUI can ask for the unit before
    opening the file.
    """
    p = Path(path)
    raw = p.read_bytes()
    n = int.from_bytes(raw[80:84], "little") if len(raw) >= 84 else -1
    if n >= 0 and len(raw) == 84 + 50 * n:
        rec = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                            count=n, offset=84)
        xyz = rec["v"].reshape(-1, 3).astype(float)
    else:
        import re

        nums = re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", raw)
        xyz = np.array(nums, dtype=float).reshape(-1, 3)
    if not len(xyz):
        raise ValueError(f"{p.name} contains no triangles")
    return xyz.max(axis=0) - xyz.min(axis=0)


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
        if self.measure and self.dim > 0:
            quantity = {1: "length", 2: "area", 3: "volume"}[self.dim]
            m = units.to_display(self.measure, quantity)
            unit = units.unit(quantity)
            size = f"  ({m:,.0f} {unit})" if m >= 1000 else f"  ({m:.4g} {unit})"
        else:
            size = ""
        return f"{DIM_NAMES[self.dim]} {self.tag}{size}"


@dataclass(frozen=True)
class Fixture:
    """A support on geometric entities.

    kind "fixed":  the listed displacement components are zero (all = clamped; on points or
                   edges this acts as a pin: translation fixed, free to rotate).
    kind "roller": roller / frictionless - no motion through the face (normal direction),
                   free to slide along it (faces in 3D, edges in 2D; any orientation, flat or curved).
    kind "hinge":  pin / hinge on a round hole - no sideways (radial) motion, free to rotate about
                   the hole's axis; ``axial`` also stops sliding along the axis (3D).
    kind "displacement": enforced (prescribed) displacement - the listed components move by
                   ``values`` (mm, one per component in ``components``); the others are free.
    """

    name: str
    dim: int
    tags: tuple[int, ...]
    components: str = "xyz"     # kind "fixed": any of "x", "y", "z"
    kind: str = "fixed"
    axial: bool = True          # kind "hinge" (3D): also fix sliding along the axis
    values: tuple[float, ...] = ()   # kind "displacement": mm, one per letter of ``components``

    @property
    def is_moving(self) -> bool:
        """An enforced displacement that is not zero (it loads the part by itself)."""
        return self.kind == "displacement" and any(abs(v) > 0 for v in self.values)

    def describe(self, ndim: int = 3) -> str:
        where = _entities_text(self.dim, self.tags)
        if self.kind == "displacement":
            parts = [f"{c.upper()} = {units.fmt(v, 'length', 5)}" for c, v in zip(self.components, self.values)]
            return f"Displacement {', '.join(parts)} on {where}"
        if self.kind == "roller":
            return f"Roller (slides, no motion through) on {where}"
        if self.kind == "hinge":
            extra = ", no axial slide" if self.axial and ndim == 3 else ""
            return f"Pin / hinge (rotates about hole axis{extra}) on {where}"
        comps = "".join(c for c in self.components if c in "xyz"[:ndim])
        kind = "Fixed" if len(comps) == ndim else "Fixed " + ", ".join(comps.upper())
        return f"{kind} on {where}"


@dataclass(frozen=True)
class Load:
    """A load on geometric entities.

    kind "force": force (N) along ``direction``. ``distribution="total"``: the magnitude is the
    total, spread uniformly over the selected edges/faces or split equally between points.
    ``distribution="per_item"`` (SolidWorks' "Per item"): every selected entity gets the full
    magnitude, so the total is magnitude x number of entities.
    kind "pressure": MPa normal to the surface, positive pushes into the body.
    kind "traction": MPa (force per area) along ``direction``.
    kind "moment": N mm about the axis ``direction`` (right-hand rule), applied to the selected
    faces / edges / points as forces with zero resultant about their centroid.
    ``location`` (force only): apply the force at the mesh node nearest to this point
    (any point on the part) instead of on entities.
    kind "bearing": force (N) of a pin or bolt pushing on a round hole along ``direction``
    (perpendicular to the hole axis), spread as a pressure p0 cos(theta) over the half of the hole
    facing the load (zero on the other half), scaled so the resultant is exactly the force.
    ``display_unit``: the unit the user typed the magnitude in ("kN", "ksi", ...), used to show
    it; "" follows the SI / US setting. The magnitude itself is always in N, MPa or N mm.
    """

    name: str
    kind: str
    dim: int
    tags: tuple[int, ...]
    magnitude: float
    direction: tuple[float, float, float] | None = None
    distribution: str = "total"      # forces only: "total" or "per_item"
    location: tuple[float, float, float] | None = None
    display_unit: str = ""

    @property
    def per_item(self) -> bool:
        return self.kind == "force" and self.distribution == "per_item"

    @property
    def total_magnitude(self) -> float:
        """Total force (N) of a force load (magnitude x items for "per item")."""
        return self.magnitude * (len(self.tags) if self.per_item else 1)

    def vector(self, ndim: int = 3) -> np.ndarray:
        """Load vector (magnitude times unit direction), first ``ndim`` components."""
        if self.direction is None:
            raise ValueError(f"{self.name}: a {self.kind} load has no direction vector")
        d = np.asarray(self.direction, dtype=float)
        return (self.magnitude * d / np.linalg.norm(d))[:ndim]

    @property
    def quantity(self) -> str:
        """Kind of number the magnitude is (for unit conversion): force, moment or stress."""
        return {"force": "force", "bearing": "force", "moment": "moment"}.get(self.kind, "stress")

    @property
    def unit(self) -> str:
        """Unit of the magnitude in the model (N, N·mm or MPa)."""
        return {"force": "N", "bearing": "N", "moment": "N·mm"}.get(self.kind, "MPa")

    def describe(self) -> str:
        """Text for the sidebar, in the current display units."""
        mag = units.fmt_unit(self.magnitude, self.quantity, self.display_unit, 6)
        if self.location is not None:
            at = ", ".join(f"{units.to_display(v, 'length'):.4g}" for v in self.location)
            return f"Force {mag} {_direction_text(self.direction)} at point ({at})"
        where = _entities_text(self.dim, self.tags)
        if self.kind == "moment":
            return f"Moment {mag} about {_direction_text(self.direction)} on {where}"
        if self.kind == "pressure":
            return f"Pressure {mag} on {where}"
        if self.kind == "bearing":
            return f"Bearing load {mag} {_direction_text(self.direction)} on hole {where}"
        text = f"{self.kind.capitalize()} {mag} {_direction_text(self.direction)}"
        if self.per_item and len(self.tags) > 1:
            text += f" per item (total {units.fmt_unit(self.total_magnitude, 'force', self.display_unit, 6)})"
        return f"{text} on {where}"


@dataclass(frozen=True)
class MeshControl:
    """Smaller elements (``size`` mm) on and near the chosen points, edges or faces.

    The element size grows smoothly from ``size`` at the entities to the model's element size
    further away (like a SolidWorks mesh control).
    """

    name: str
    dim: int
    tags: tuple[int, ...]
    size: float

    def describe(self) -> str:
        return f"Element size {units.fmt(self.size, 'length', 5)} on {_entities_text(self.dim, self.tags)}"


@dataclass(frozen=True)
class MaterialAssignment:
    """A material for some bodies (3D: volumes, 2D: faces) instead of the model's main material.

    ``centers`` and ``sizes``: where the bodies are and how big (centre of mass, mm; volume,
    2D: area), to find them again when split lines or a reload renumber the entities (split
    lines never cut a body: they divide faces and edges).
    """

    name: str
    dim: int
    tags: tuple[int, ...]
    material: Material
    centers: tuple[tuple[float, float, float], ...] = ()
    sizes: tuple[float, ...] = ()

    def describe(self) -> str:
        body = "body" if len(self.tags) == 1 else "bodies"
        shown = ", ".join(str(t) for t in self.tags[:6]) + (", ..." if len(self.tags) > 6 else "")
        return f"{self.material.name} on {body} {shown}"


def _bond_bodies(gmsh) -> str:
    """Fragment all bodies of the model together, so bodies that touch share their faces (2D:
    edges) and get one connected mesh: they are bonded. Single bodies are left alone.

    Returns a note when solids overlapped (each overlap becomes a body of its own), else "".
    """
    occ = gmsh.model.occ
    dim = max((d for d, _ in occ.getEntities()), default=0)
    if dim < 2:
        return ""
    bodies = occ.getEntities(dim)
    if len(bodies) < 2:
        return ""
    occ.fragment(bodies, [])
    extra = len(occ.getEntities(dim)) - len(bodies)
    if extra > 0:
        return (f"{extra} {'body was' if extra == 1 else 'bodies were'} added where solids overlap; "
                "each overlap is a body of its own (give it a material with Material of bodies)")
    return ""


@dataclass(frozen=True)
class _State:
    """One entry of the undo history: everything the user can change (no mesh or results)."""

    fixtures: tuple
    loads: tuple
    split_lines: tuple
    mesh_controls: tuple
    material: Material | None
    thickness: float
    plane: str
    mesh_settings: "MeshSettings"
    gravity: tuple
    counter: tuple
    delta_T: float = 0.0
    material_assignments: tuple = ()
    geometry: int = field(default=0, compare=False)   # geometry version the entity tags refer to


def _change_text(before: _State, after: _State) -> str:
    """Short description of what changed between two states ("add Fixture-2", "material", ...)."""
    for attr in ("split_lines", "fixtures", "loads", "mesh_controls", "material_assignments"):
        a = {x.name: x for x in getattr(before, attr)}
        b = {x.name: x for x in getattr(after, attr)}
        added = [n for n in b if n not in a]
        removed = [n for n in a if n not in b]
        if added and removed and len(added) == len(removed):
            return f"edit {', '.join(added)}"                  # renamed while editing
        if added:
            return f"add {', '.join(added)}"
        if removed:
            return f"delete {', '.join(removed)}"
        edited = [n for n in b if a[n] != b[n]]
        if edited:
            return f"edit {', '.join(edited)}"
    if before.material != after.material:
        return "material"
    if (before.thickness, before.plane) != (after.thickness, after.plane):
        return "2D settings"
    if before.mesh_settings != after.mesh_settings:
        return "mesh settings"
    if before.gravity != after.gravity:
        return "gravity"
    if before.delta_T != after.delta_T:
        return "temperature change"
    return "change"


@dataclass(frozen=True)
class MeshSettings:
    size: float | None = None   # max element size (mm); None = automatic
    order: int = 2              # 1 linear, 2 quadratic (default: linear elements lock in bending)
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
        self.split_lines: list[SplitLine] = []
        self.mesh_controls: list[MeshControl] = []
        self.material_assignments: list[MaterialAssignment] = []   # other materials on some bodies
        self.geometry_note = ""          # what the last split-line change did to fixtures / loads
        self.load_note = ""              # what opening the file did (e.g. overlapping solids)
        self._base_geometry: Path | None = None   # BREP of the geometry before any split line
        self._tmpdir: str | None = None
        self.material: Material | None = None
        self.thickness = 1.0
        self.plane = "stress"            # 2D: "stress" or "strain"
        self.mesh_settings = MeshSettings()
        self.mesh: Mesh | None = None
        self.mesh_is_current = False
        self._mesh_only = False          # opened a .msh: no geometry to re-mesh
        self._loaded_from: Path | None = None   # the file Gmsh read (e.g. the STEP made from a .sldprt)
        self._stl_source: Path | None = None
        self._stl_measures: tuple[float, float] | None = None
        self.stl_unit = "mm"             # unit of the numbers in the STL file (scaled to mm on open)
        self._preview = False
        self._counter = {"fixture": 0, "load": 0, "split": 0, "control": 0, "material": 0}
        self._fea_groups: list[tuple[int, int]] = []
        self.gravity_on = False
        self.gravity_direction: tuple[float, float, float] | None = None   # None: -y (2D) / -z (3D)
        self.gravity_magnitude = 9.80665                                  # m/s^2
        self.delta_T = 0.0               # uniform temperature change, K (needs the material's alpha)
        self.result: StaticResult | None = None
        self.convergence = None          # last ConvergenceStudy
        self.mesh_note = ""              # e.g. "adaptive, 4 iterations"
        self.mesh_repair_note = ""       # set when folded elements had to be repaired
        self._version = 0               # bumped by every change; results remember the version
        self._result_version = -1
        # undo / redo: _undo[-1] is the current state; geometry versions tell when entity tags
        # changed (split lines), _snaps keeps a triangulation of each version to follow them
        self._undo: list[_State] = []
        self._redo: list[_State] = []
        self._restoring = False
        self._geometry_version = getattr(self, "_geometry_version", 0) + 1
        self._snaps: dict[int, _split.Snapshot] = {}
        self.project_path: Path | None = None      # the .feaproj file this model was saved to / opened from
        self._saved_state: _State | None = None

    def close(self) -> None:
        """Finalize the Gmsh session (if this project started it)."""
        self._drop_tmpdir()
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
    def open(self, path: str | os.PathLike, *, stl_unit: str = "mm") -> None:
        """Open a geometry or mesh file (STEP, IGES, BREP, GEO, STL, SLDPRT, MSH).

        ``stl_unit``: the length unit of the numbers in an STL file (``mm, cm, m, in``); the part
        is scaled to mm. Other formats carry their unit (STEP, IGES) or are taken as mm.
        """
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"file not found: {p}")
        ext = p.suffix.lower()
        if ext == PROJECT_EXTENSION:
            self.open_project(p)
            return
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"{p.name}: unsupported file type {ext!r}")
        if ext in SOLIDWORKS_EXTENSIONS:
            from ..cad_import import convert_sldprt_to_step

            self._load_file(convert_sldprt_to_step(p), display_name=p.name, source=p)
        else:
            self._load_file(p, display_name=p.name, source=p, stl_unit=stl_unit)

    def _load_file(self, p: Path, *, display_name: str, source: Path, stl_unit: str = "mm") -> None:
        gmsh = self._gmsh
        if p.suffix.lower() in STL_EXTENSIONS and stl_unit not in STL_UNITS:
            raise ValueError(f"unknown STL unit {stl_unit!r}; use one of {', '.join(STL_UNITS)}")
        self._begin_new_model()
        ext = p.suffix.lower()
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")   # STEP/IGES -> mm (see docs)
        try:
            gmsh.merge(str(p))
        except Exception as exc:
            self._reset_model()
            raise RuntimeError(f"Gmsh could not read {display_name}: {exc}") from exc
        self._loaded_from = p
        note = ""
        if ext in STL_EXTENSIONS:
            self._stl_source = p
            self.stl_unit = stl_unit
            try:
                self._make_stl_volume()
            except Exception:
                self._reset_model()
                raise
        elif ext in MESH_EXTENSIONS:
            if not len(gmsh.model.mesh.getElementTypes()):
                self._reset_model()
                raise ValueError(f"{display_name} contains no mesh")
            from . import mesh_boundary

            if mesh_boundary.needs_boundary(gmsh):     # e.g. only the tetrahedra were saved
                try:
                    mesh_boundary.add_boundary(gmsh)
                except Exception as exc:
                    self._reset_model()
                    raise ValueError(f"{display_name}: could not find the outside of the mesh ({exc})") from exc
            self._mesh_only = True
        else:
            try:
                note = _bond_bodies(gmsh)     # touching bodies share their faces: bonded together
            except Exception as exc:          # keep the bodies as they are, unconnected
                note = f"the solids could not be bonded together ({exc})"
            try:
                gmsh.model.occ.synchronize()
            except Exception as exc:
                self._reset_model()
                raise ValueError(f"{display_name}: could not prepare the solids ({exc})") from exc
        self._finish_load(display_name, source)
        self.load_note = note

    def _make_stl_volume(self) -> None:
        """Turn an STL triangulation into selectable faces and a meshable volume."""
        gmsh = self._gmsh
        k = STL_UNITS.get(self.stl_unit, 1.0)
        if k != 1.0:                                    # file units -> mm
            gmsh.model.mesh.affineTransform([k, 0, 0, 0, 0, k, 0, 0, 0, 0, k, 0])
        self._stl_measures = self._stl_volume_and_area()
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

    def _stl_volume_and_area(self) -> tuple[float, float] | None:
        """Volume and surface area of the merged STL triangulation (divergence theorem).

        STL triangles carry outward normals, so sum(x0 . (x1 x x2)) / 6 is the enclosed volume.
        Returns None if the surface does not look closed and consistently oriented.
        """
        gmsh = self._gmsh
        try:
            tags, xyz, _ = gmsh.model.mesh.getNodes()
            _, tri = gmsh.model.mesh.getElementsByType(2)
        except Exception:
            return None
        if len(tri) == 0:
            return None
        lookup = np.full(int(np.max(tags)) + 1, -1, dtype=np.int64)
        lookup[np.asarray(tags, dtype=np.int64)] = np.arange(len(tags))
        pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
        t = pts[lookup[np.asarray(tri, dtype=np.int64)].reshape(-1, 3)]
        t = t - pts.mean(axis=0)                                  # better conditioning
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = 0.5 * float(np.linalg.norm(cross, axis=1).sum())
        volume = abs(float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        if area <= 0 or volume <= 0 or volume > 1.0001 * float(np.prod(hi - lo)):
            return None
        return volume, area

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
        elif kind == "bonded_strips":           # two parts sharing an edge (one material each)
            occ.addRectangle(0, 0, 0, values["width1"], values["height"])
            occ.addRectangle(values["width1"], 0, 0, values["width2"], values["height"])
        elif kind == "bonded_blocks":           # two blocks sharing a face (one material each)
            occ.addBox(0, 0, 0, values["length1"], values["width"], values["height"])
            occ.addBox(values["length1"], 0, 0, values["length2"], values["width"], values["height"])
        _bond_bodies(gmsh)
        occ.synchronize()
        dims = ", ".join(f"{v:g}" for v in values.values())
        self._finish_load(f"{label.split(' (')[0]} {dims}", None)
        self.load_note = ""

    def _drop_tmpdir(self) -> None:
        if getattr(self, "_tmpdir", None):
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None

    def _begin_new_model(self) -> None:
        keep_custom = self.custom_materials
        self._drop_tmpdir()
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
        self.reset_history()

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

    def _measures(self) -> tuple[float, float] | None:
        """(volume, surface area) in 3D or (area, perimeter) in 2D, from the CAD kernel."""
        gmsh = self._gmsh
        d = self.model_dim
        try:
            inside = sum(gmsh.model.occ.getMass(d, t) for _, t in gmsh.model.getEntities(d))
            if d == 3:
                boundary = sum(gmsh.model.occ.getMass(2, t) for _, t in gmsh.model.getEntities(2))
            else:
                boundary = sum(gmsh.model.occ.getMass(1, t) for _, t in gmsh.model.getEntities(1))
        except Exception:
            return getattr(self, "_stl_measures", None)
        if inside > 0 and boundary > 0 and math.isfinite(inside / boundary):
            return float(inside), float(boundary)
        return getattr(self, "_stl_measures", None)

    def characteristic_thickness(self) -> float:
        """Typical thickness of the part's sections (mm).

        3D: 2 x volume / surface area (equals t for a thin plate, about WH/(W+H) for a bar).
        2D: 2 x area / perimeter. Falls back to 0.6 x the smallest bounding-box extent
        for meshes and STL files.
        """
        m = self._measures()
        if m is not None:
            return 2.0 * m[0] / m[1]
        lo, hi = self.bounding_box()
        ext = (hi - lo)[: self.model_dim]
        ext = ext[ext > 1e-9 * max(1.0, float(ext.max(initial=1.0)))]
        return 0.6 * float(ext.min()) if ext.size else self.size / 30.0

    def default_mesh_size(self) -> float:
        """Automatic element size: half the characteristic thickness (about 2 elements through
        the thinnest section), but not so small that the mesh gets huge, and at most diag / 20."""
        size = self.characteristic_thickness() / 2.0
        m = self._measures()
        if m is None:
            lo, hi = self.bounding_box()
            ext = np.maximum((hi - lo)[: self.model_dim], 1e-12)
            m = (float(np.prod(ext)), 0.0)
        if self.model_dim == 3:
            floor = (8.0 * m[0] / 25_000) ** (1.0 / 3.0)       # ~25k tetrahedra at most: first solve in ~1-3 min
        else:
            floor = (2.3 * m[0] / 100_000) ** 0.5             # ~100k triangles at most
        size = min(max(size, floor), self.size / 20.0)
        mag = 10.0 ** (math.floor(math.log10(size)) - 1)     # round DOWN to 2 significant digits
        return round(math.floor(size / mag + 1e-9) * mag, 12)

    def entities(self, dim: int) -> list[EntityInfo]:
        """Geometric entities of dimension ``dim`` (for lists in the dialogs)."""
        gmsh = self._gmsh
        out = []
        cache: dict = {}
        for d, tag in gmsh.model.getEntities(dim):
            if self._mesh_only and not len(gmsh.model.mesh.getElementTypes(d, tag)):
                continue          # an entity of the mesh file without elements: nothing to select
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
                try:
                    b = gmsh.model.getBoundingBox(d, tag)
                    c = [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2]
                except Exception:        # discrete entity made from a mesh file: use its mesh
                    c, _ = self._mesh_entity_info(d, tag, cache, measure=False)
            if d in (1, 2) and not measure:
                measure = self._mesh_entity_info(d, tag, cache)[1]
            out.append(EntityInfo(d, int(tag), measure, tuple(float(x) for x in c)))
        return out

    def _mesh_entity_info(self, dim: int, tag: int, cache: dict | None = None,
                          measure: bool = True) -> tuple[list[float], float | None]:
        """Bounding-box centre and length / area of an entity, from its mesh elements
        (``cache``: shared between calls, holds the node table)."""
        gmsh = self._gmsh
        _, xyz, _ = gmsh.model.mesh.getNodes(dim, tag, includeBoundary=True)
        pts = np.asarray(xyz, dtype=float).reshape(-1, 3)
        if not len(pts):
            return [0.0, 0.0, 0.0], None
        centre = list((pts.min(axis=0) + pts.max(axis=0)) / 2)
        if dim not in (1, 2) or not measure:
            return centre, None
        cache = {} if cache is None else cache
        if "lookup" not in cache:
            all_tags, all_xyz, _ = gmsh.model.mesh.getNodes()
            all_tags = np.asarray(all_tags, dtype=np.int64)
            lookup = np.full(int(all_tags.max()) + 1 if all_tags.size else 1, -1, dtype=np.int64)
            lookup[all_tags] = np.arange(all_tags.size)
            cache["lookup"], cache["xyz"] = lookup, np.asarray(all_xyz, dtype=float).reshape(-1, 3)
        lookup, all_xyz = cache["lookup"], cache["xyz"]
        total = 0.0
        for typ, _, nodes in zip(*gmsh.model.mesh.getElements(dim, tag)):
            _, _, _, nn, _, nc = gmsh.model.mesh.getElementProperties(int(typ))
            c = np.asarray(nodes, dtype=np.int64).reshape(-1, nn)[:, :nc]
            x = all_xyz[lookup[c]]
            if dim == 1:
                total += float(np.linalg.norm(x[:, 1] - x[:, 0], axis=1).sum())
            elif nc == 3:
                total += 0.5 * float(np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1).sum())
            else:
                total += 0.5 * float(np.linalg.norm(np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), axis=1).sum())
        return centre, total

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
        if what in ("fixture", "displacement"):
            return list(range(0, self.model_dim))
        if what in ("roller", "hinge", "split", "bearing"):
            return [boundary]
        if what == "control":
            return list(range(0, self.model_dim))
        if what == "force":
            return [0, boundary]
        if what == "moment":
            return list(range(0, self.model_dim))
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
        self._counter[kind] = self._counter.get(kind, 0) + 1
        return f"{prefix}-{self._counter[kind]}"

    def make_fixture(self, dim: int, tags, components: str = "xyz", name: str | None = None,
                     kind: str = "fixed", axial: bool = True, values=None) -> Fixture:
        kind = kind.lower()
        if kind not in ("fixed", "roller", "hinge", "displacement"):
            raise ValueError(f"unknown fixture type {kind!r}")
        if kind == "displacement":
            return self._make_displacement(dim, tags, components, values, name)
        if kind in ("roller", "hinge"):
            what = "roller" if kind == "roller" else "pin / hinge"
            tags = self._check_entities(dim, tags, self.allowed_dims(kind), what)
            if kind == "hinge":
                self.hinge_geometry(dim, tags)            # raises if the selection is not round
            return Fixture(name or self._next_name("fixture", "Fixture"), dim, tags, "xyz"[: self.ndim],
                           kind, bool(axial))
        tags = self._check_entities(dim, tags, self.allowed_dims("fixture"), "fixture")
        comps = "".join(c for c in "xyz" if c in components.lower())
        if self.ndim == 2:
            if "z" in comps and comps.replace("z", "") == "":
                raise ValueError("a 2D model has no z direction")
            comps = comps.replace("z", "")
        if not comps:
            raise ValueError("choose at least one direction to fix")
        return Fixture(name or self._next_name("fixture", "Fixture"), dim, tags, comps)

    def _make_displacement(self, dim, tags, components, values, name) -> Fixture:
        tags = self._check_entities(dim, tags, self.allowed_dims("displacement"), "enforced displacement")
        if values is None:
            raise ValueError("give the displacement of each chosen direction")
        if isinstance(values, dict):
            by_axis = {str(k).lower()[-1]: v for k, v in values.items()}
        else:
            vals = list(values)
            letters = "".join(c for c in "xyz" if c in components.lower())
            if len(vals) == len(letters):
                by_axis = dict(zip(letters, vals))
            elif len(vals) in (2, 3):
                by_axis = dict(zip("xyz", vals))
            else:
                raise ValueError("give one displacement value per chosen direction")
        comps = "".join(c for c in "xyz"[: self.ndim] if c in components.lower() and c in by_axis)
        if self.ndim == 2 and "z" in components.lower() and not comps:
            raise ValueError("a 2D model has no z direction")
        if not comps:
            raise ValueError("choose at least one direction to move")
        out = []
        for c in comps:
            v = float(by_axis[c])
            if not math.isfinite(v):
                raise ValueError(f"displacement {c.upper()} must be a number")
            out.append(v)
        return Fixture(name or self._next_name("fixture", "Fixture"), dim, tags, comps, "displacement",
                       values=tuple(out))

    def add_fixture(self, dim: int, tags, components: str = "xyz", name: str | None = None,
                    kind: str = "fixed", axial: bool = True, values=None) -> Fixture:
        """Add a support: ``kind`` "fixed" (listed components zero; all = clamped), "roller"
        (no motion through the face, slides along it), "hinge" (round hole: rotates about its
        axis; ``axial`` also stops axial sliding) or "displacement" (the listed components move by
        ``values`` mm: a tuple per component or a dict like ``{"x": 0.1}``)."""
        f = self.make_fixture(dim, tags, components, name, kind, axial, values)
        self.fixtures.append(f)
        self._changed()
        return f

    def make_load(self, kind: str, dim: int, tags, magnitude: float,
                  direction=None, name: str | None = None, distribution: str = "total",
                  location=None, display_unit: str = "") -> Load:
        """A validated load (not added to the model). ``magnitude`` is in N, MPa or N mm;
        ``display_unit`` is only the unit to show it in ("kN", "psi", ...; "": the SI / US one)."""
        kind = kind.lower()
        if kind not in ("force", "pressure", "traction", "moment", "bearing"):
            raise ValueError(f"unknown load type {kind!r}")
        quantity = {"force": "force", "bearing": "force", "moment": "moment"}.get(kind, "stress")
        display_unit = display_unit or ""
        if display_unit and display_unit not in units.LOAD_UNITS[quantity]:
            raise ValueError(f"{display_unit!r} is not a unit of {quantity}; use one of "
                             + ", ".join(units.LOAD_UNITS[quantity]))
        if kind == "bearing" and location is not None:
            raise ValueError("a bearing load acts on a round hole, not at a point")
        if location is not None:
            if kind != "force":
                raise ValueError("only a force can be applied at a point location")
            loc = np.zeros(3)
            loc[: len(location)] = np.asarray(location, dtype=float)[:3]
            lo, hi = self.bounding_box()
            pad = 0.05 * self.size
            if np.any(loc < lo - pad) or np.any(loc > hi + pad):
                raise ValueError(f"the point ({', '.join(f'{v:.4g}' for v in loc)}) is outside the part")
            magnitude, direction = self._load_direction("force", magnitude, direction)
            return Load(name or self._next_name("load", "Load"), "force", -1, (), magnitude, direction,
                        "total", tuple(float(v) for v in loc), display_unit)
        distribution = distribution.lower().replace(" ", "_").replace("-", "_")
        if distribution not in ("total", "per_item"):
            raise ValueError("distribution must be 'total' or 'per_item'")
        if kind != "force":
            distribution = "total"
        tags = self._check_entities(dim, tags, self.allowed_dims(kind), f"{kind} load")
        magnitude, direction = self._load_direction(kind, magnitude, direction)
        if kind == "bearing":
            try:
                axis, _, _ = self.hinge_geometry(dim, tags)
            except ValueError:
                raise ValueError("a bearing load needs a round hole: select the cylindrical inside face(s) "
                                 "of a hole (2D: its circular edge)") from None
            d = np.asarray(direction) - (np.asarray(direction) @ axis) * axis
            if np.linalg.norm(d) < 1e-6:
                raise ValueError("a bearing load acts across the hole: its direction must not be along the "
                                 "hole axis")
            direction = tuple(float(x) for x in d / np.linalg.norm(d))
        return Load(name or self._next_name("load", "Load"), kind, dim, tags, magnitude, direction,
                    distribution, display_unit=display_unit)

    def _load_direction(self, kind: str, magnitude: float, direction):
        """Validated (magnitude, unit direction) of a load; forces keep a positive magnitude."""
        magnitude = float(magnitude)
        if not math.isfinite(magnitude) or magnitude == 0.0:
            raise ValueError("the load magnitude must be a non-zero number")
        if kind == "pressure":
            direction = None
        elif kind == "moment" and self.ndim == 2:
            # 2D: moments act about z; the sign of a given z direction (or of the magnitude)
            # sets counter-clockwise (+) or clockwise (-)
            sign = 1.0
            if direction is not None:
                d = np.asarray(direction, dtype=float).ravel()
                if d.size < 3 or abs(d[2]) < 1e-12 or np.linalg.norm(d[:2]) > 1e-9:
                    raise ValueError("in a 2D model a moment acts about the z axis (+Z or -Z)")
                sign = float(np.sign(d[2]))
            magnitude *= sign                       # stored as |M| about +Z or -Z, like forces
            direction = (0.0, 0.0, 1.0 if magnitude > 0 else -1.0)
            magnitude = abs(magnitude)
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
            if kind in ("force", "moment", "bearing") and magnitude < 0:
                magnitude, direction = -magnitude, tuple(-x for x in direction)
        return magnitude, direction

    def add_load(self, kind: str, dim: int, tags, magnitude: float, direction=None,
                 name: str | None = None, distribution: str = "total", display_unit: str = "") -> Load:
        """Add a force (N), pressure (MPa) or traction (MPa) load on entities.

        For forces, ``distribution`` is ``"total"`` (magnitude shared by the selection) or
        ``"per_item"`` (each selected point/edge/face gets the full magnitude).
        """
        load = self.make_load(kind, dim, tags, magnitude, direction, name, distribution,
                              display_unit=display_unit)
        self.loads.append(load)
        self._changed()
        return load

    def add_point_load(self, location, magnitude: float, direction, name: str | None = None,
                       display_unit: str = "") -> Load:
        """Force (N) at any point of the part (applied at the nearest mesh node)."""
        load = self.make_load("force", -1, (), magnitude, direction, name, location=location,
                              display_unit=display_unit)
        self.loads.append(load)
        self._changed()
        return load

    def _items_of(self, item) -> list:
        if isinstance(item, Fixture):
            return self.fixtures
        if isinstance(item, Load):
            return self.loads
        if isinstance(item, MeshControl):
            return self.mesh_controls
        if isinstance(item, MaterialAssignment):
            return self.material_assignments
        raise TypeError(f"not a fixture, load, split line, mesh control or material: {item!r}")

    def replace_item(self, old, new) -> None:
        """Replace a fixture, load, split line or mesh control (after editing)."""
        if isinstance(old, SplitLine):
            self._rebuild_geometry([new if s is old else s for s in self.split_lines])
            return
        items = self._items_of(old)
        items[items.index(old)] = new
        if isinstance(new, MeshControl):
            self.mesh_is_current = False
        self._changed()

    def remove_item(self, item) -> None:
        if isinstance(item, SplitLine):
            self._rebuild_geometry([s for s in self.split_lines if s is not item])
            return
        self._items_of(item).remove(item)
        if isinstance(item, MeshControl):
            self.mesh_is_current = False
        self._changed()

    def add_item(self, item) -> None:
        """Add an already-built Fixture, Load, SplitLine or MeshControl (from the ``make_*`` methods)."""
        if isinstance(item, SplitLine):
            self._apply_split(item)
            return
        self._items_of(item).append(item)
        if isinstance(item, MeshControl):
            self.mesh_is_current = False
        self._changed()

    # ------------------------------------------------------------------ materials of bodies
    def bodies(self) -> list[EntityInfo]:
        """The bodies of the model (3D: volumes, 2D: faces); a part made of one piece has one."""
        return self.entities(self.model_dim) if self.has_model else []

    def make_material_assignment(self, tags, material: Material, name: str | None = None) -> MaterialAssignment:
        """Build (and check) an assignment of ``material`` to the bodies ``tags``."""
        if not isinstance(material, Material):
            raise ValueError("choose a material")
        tags = self._check_entities(self.model_dim, tags, [self.model_dim], "material")
        sigs = [self._body_signature(t) for t in tags]
        return MaterialAssignment(name or self._next_name("material", "Material"), self.model_dim, tags,
                                  material, tuple(c for c, _ in sigs), tuple(m for _, m in sigs))

    def assign_material(self, tags, material: Material, name: str | None = None) -> MaterialAssignment:
        """Give the bodies ``tags`` (volumes; 2D: faces) their own material."""
        ma = self.make_material_assignment(tags, material, name)
        self.add_item(ma)
        return ma

    def materials_by_body(self) -> dict[int, Material]:
        """{body tag: material} of the bodies that do not use the main material (later
        assignments win)."""
        out: dict[int, Material] = {}
        for ma in self.material_assignments:
            for t in ma.tags:
                out[int(t)] = ma.material
        return out

    def used_materials(self) -> list[Material]:
        """Every material the solve will use: the main one first (if any body still uses it)."""
        assigned = self.materials_by_body()
        out = []
        if self.material is not None and any(b.tag not in assigned for b in self.bodies()):
            out.append(self.material)
        for m in assigned.values():
            if m not in out:
                out.append(m)
        return out

    def bodies_of(self, dim: int, tags) -> list[int]:
        """The bodies that the entities (dim, tags) belong to (e.g. the volume of a clicked face)."""
        if dim == self.model_dim:
            return sorted({int(t) for t in tags})
        gmsh = self._gmsh
        out: set[int] = set()
        for t in tags:
            frontier = {(dim, int(t))}
            while frontier:
                d, tag = frontier.pop()
                if d == self.model_dim:
                    out.add(tag)
                    continue
                up, _ = gmsh.model.getAdjacencies(d, tag)
                frontier |= {(d + 1, int(u)) for u in up}
        return sorted(out)

    def body_faces(self, tags) -> list[int]:
        """Boundary entities (3D: faces, 2D: edges) of bodies, to show them in the 3D view."""
        out: set[int] = set()
        for t in tags:
            _, down = self._gmsh.model.getAdjacencies(self.model_dim, int(t))
            out |= {int(x) for x in down}
        return sorted(out)

    def body_pieces(self) -> list[list[int]]:
        """Bodies grouped into connected pieces: bodies that share a face (2D: an edge), or - for
        a model opened from a .msh file - mesh nodes."""
        bodies = [b.tag for b in self.bodies()]
        if self._mesh_only:
            def links(t):
                _, _, nodes = self._gmsh.model.mesh.getElements(self.model_dim, t)
                return set(int(n) for arr in nodes for n in arr)
        else:
            def links(t):
                return set(self.body_faces([t]))
        bounds = {t: links(t) for t in bodies}
        pieces: list[list[int]] = []
        left = set(bodies)
        while left:
            todo, piece = [left.pop()], []
            while todo:
                t = todo.pop()
                piece.append(t)
                near = [o for o in left if bounds[o] & bounds[t]]
                left -= set(near)
                todo += near
            pieces.append(sorted(piece))
        return sorted(pieces)

    def _body_signature(self, tag: int) -> tuple[tuple[float, float, float], float]:
        """(centre of mass, volume; 2D: area) of a body, to find it again after it is renumbered.
        Exact for CAD bodies (a split line does not change them); otherwise the centre of its
        bounding box and its measure."""
        try:
            occ = self._gmsh.model.occ
            c = occ.getCenterOfMass(self.model_dim, int(tag))
            return tuple(float(x) for x in c), float(occ.getMass(self.model_dim, int(tag)))
        except Exception:
            info = {e.tag: e for e in self.bodies()}[int(tag)]
            return tuple(float(x) for x in info.centroid), float(info.measure or 0.0)

    def _find_bodies(self, centers, sizes=()) -> tuple[int, ...]:
        """Bodies with these centres of mass (and volumes): bodies keep their place and size when
        a split line, a reload or undo renumbers them. Bodies that are no longer there are skipped."""
        sigs = {b.tag: self._body_signature(b.tag) for b in self.bodies()}
        tol = 1e-4 * self.size
        found = set()
        for i, c in enumerate(centers):
            size = sizes[i] if i < len(sizes) else None
            near = [(abs(m - size) / max(abs(size), 1e-300) if size else 0.0, t) for t, (com, m) in sigs.items()
                    if np.linalg.norm(np.subtract(com, c)) <= tol]
            near = [x for x in near if size is None or x[0] <= 1e-4]    # same volume (a shaft is not its sleeve)
            if near:
                found.add(min(near)[1])
        return tuple(sorted(found))

    def _moved(self, ma: MaterialAssignment, tags) -> MaterialAssignment:
        """``ma`` on its renumbered bodies, with their new centres of mass and sizes."""
        sigs = [self._body_signature(t) for t in tags]
        return replace(ma, tags=tuple(tags), centers=tuple(c for c, _ in sigs), sizes=tuple(m for _, m in sigs))

    def _refind_assignments(self, items) -> tuple[list, list[str]]:
        """Material assignments with their bodies found again by position; names of lost ones."""
        existing = {b.tag for b in self.bodies()}
        out, lost = [], []
        for ma in items:
            tags = (self._find_bodies(ma.centers, ma.sizes) if ma.centers
                    else tuple(t for t in ma.tags if t in existing))
            if tags:
                out.append(ma if tags == tuple(ma.tags) else self._moved(ma, tags))
            else:
                lost.append(ma.name)
        return out, lost

    # ------------------------------------------------------------------ mesh controls
    def make_mesh_control(self, dim: int, tags, size: float, name: str | None = None) -> MeshControl:
        """Build (and check) a mesh control: elements of ``size`` mm on the selected entities."""
        if self._mesh_only:
            raise ValueError("a model opened from a .msh file has no geometry to re-mesh")
        tags = self._check_entities(dim, tags, self.allowed_dims("control"), "mesh control")
        size = float(size)
        if not (math.isfinite(size) and size > 0):
            raise ValueError("the element size must be a positive number")
        if size >= self.size:
            raise ValueError("the element size is bigger than the part")
        return MeshControl(name or self._next_name("control", "Mesh control"), dim, tags, size)

    def add_mesh_control(self, dim: int, tags, size: float, name: str | None = None) -> MeshControl:
        """Smaller elements (``size`` mm) on and near the selected points / edges / faces."""
        mc = self.make_mesh_control(dim, tags, size, name)
        self.add_item(mc)
        return mc

    def _control_field(self, mc: MeshControl, coarse: float) -> list[int]:
        """Gmsh size fields (Distance + Threshold) for one mesh control; returns their tags."""
        fld = self._gmsh.model.mesh.field
        h = mc.size
        coarse = max(coarse, h)
        extent = 0.0
        for t in mc.tags:
            b = self._gmsh.model.getBoundingBox(mc.dim, int(t))
            extent = max(extent, float(np.linalg.norm(np.subtract(b[3:], b[:3]))))
        d = fld.add("Distance")
        fld.setNumbers(d, {0: "PointsList", 1: "CurvesList", 2: "SurfacesList"}[mc.dim], [int(t) for t in mc.tags])
        spacing = 0.0
        if mc.dim > 0:
            # points sampled on each curve / surface (per direction) to measure the distance
            limit = 1000 if mc.dim == 1 else 150
            n = int(np.clip(math.ceil(2.0 * extent / h), 20, limit))
            fld.setNumber(d, "Sampling", n)
            spacing = extent / n
        t = fld.add("Threshold")
        fld.setNumber(t, "InField", d)
        fld.setNumber(t, "SizeMin", h)
        fld.setNumber(t, "SizeMax", coarse)
        dist_min = 0.5 * spacing
        fld.setNumber(t, "DistMin", dist_min)
        fld.setNumber(t, "DistMax", dist_min + max(coarse - h, 0.0) / 0.5 + 1e-9 * self.size)  # gentle growth
        return [d, t]

    # ------------------------------------------------------------------ split lines
    def split_unavailable_reason(self) -> str | None:
        """Why split lines cannot be used on this model (None if they can)."""
        if not self.has_model:
            return "open or create a model first"
        if self._mesh_only:
            return "a .msh file has no geometry to split"
        if self._stl_source is not None:
            return ("an STL file is a triangle mesh, not CAD geometry, so its faces cannot be split; "
                    "open the part as STEP or .sldprt")
        if not self._gmsh.model.occ.getEntities(self.model_dim):
            return "split lines need OpenCASCADE geometry (STEP, IGES, SolidWorks part or New shape)"
        return None

    def make_split_line(self, kind: str, dim: int, tags, point, normal=None, radius: float | None = None,
                        name: str | None = None) -> SplitLine:
        """Build (and check) a split line on the selected faces (3D) / edges (2D).

        kind "plane": the faces are divided where the plane through ``point`` with ``normal``
        crosses them (2D: the edges are split where that line crosses them).
        kind "circle": a round patch of ``radius`` (mm) centred at ``point`` is cut out of the
        faces; its axis is the face normal at the centre (2D: the circle splits the edges).
        """
        reason = self.split_unavailable_reason()
        if reason:
            raise ValueError(reason)
        kind = kind.lower()
        if kind not in _split.KINDS:
            raise ValueError(f"unknown split line type {kind!r}; use 'plane' or 'circle'")
        tags = self._check_entities(dim, tags, self.allowed_dims("split"), "split line")
        pt = np.zeros(3)
        pt[: len(point)] = np.asarray(point, dtype=float)[:3]
        if not np.all(np.isfinite(pt)):
            raise ValueError("the point must be a number in x, y and z")
        nrm = None
        rad = None
        if kind == "plane":
            if normal is None:
                raise ValueError("choose the plane's normal direction")
            n = np.zeros(3)
            n[: len(normal)] = np.asarray(normal, dtype=float)[:3]
            if self.model_dim == 2:
                if np.linalg.norm(n[:2]) < 1e-12:
                    raise ValueError("in a 2D model the split plane must cross the x-y plane (normal X or Y)")
                n[2] = 0.0
            nrm = tuple(float(v) for v in _split._unit(n))
        else:
            rad = float(radius) if radius is not None else 0.0
            if not (math.isfinite(rad) and rad > 0):
                raise ValueError("the circle radius must be positive")
            if rad >= self.size:
                raise ValueError("the circle is bigger than the part")
        if self.model_dim == 2:
            pt[2] = 0.0
        self._ensure_preview()
        snap = _split.snapshot(self._gmsh, self.model_dim - 1, self.size)
        anchors = _split.anchor_points(snap, dim, tags)
        return SplitLine(name or self._next_name("split", "Split"), kind, dim, anchors,
                         tuple(float(v) for v in pt), nrm, rad)

    def add_split_line(self, kind: str, dim: int, tags, point, normal=None, radius: float | None = None,
                       name: str | None = None) -> SplitLine:
        """Split faces / edges (see :meth:`make_split_line`); fixtures and loads on a face that
        is split stay on all of its pieces."""
        s = self.make_split_line(kind, dim, tags, point, normal, radius, name)
        self._apply_split(s)
        return s

    def split_entities(self, split: SplitLine) -> list[int]:
        """Current faces / edges at the split line's anchor points (for highlighting)."""
        self._ensure_preview()
        snap = _split.snapshot(self._gmsh, split.dim, self.size)
        return _split.entities_at(snap, split.dim, split.anchors)

    def _imprint(self, split: SplitLine, snap) -> None:
        targets = _split.entities_at(snap, split.dim, split.anchors)
        if not targets:
            raise ValueError(f"{split.name}: the selected faces / edges are no longer there")
        axis = None
        if split.kind == "circle":
            if self.model_dim == 2:
                axis = (0.0, 0.0, 1.0)
            elif split.normal is not None:
                axis = split.normal
            else:            # face normal at the centre, on the selected face nearest to it
                near = _split.entities_at(snap, split.dim, [split.point])
                face = near[0] if near and near[0] in targets else targets[0]
                axis = _split.face_normal(self._gmsh, face, split.point)
        lo, hi = self.bounding_box()
        reach = 2.0 * self.size + float(np.linalg.norm(np.asarray(split.point) - (lo + hi) / 2))
        _split.imprint(self._gmsh, split, targets, self.model_dim, reach, axis)

    def _save_base_geometry(self) -> None:
        if self._base_geometry is None:
            self._tmpdir = self._tmpdir or tempfile.mkdtemp(prefix="megn453-fea-")
            path = Path(self._tmpdir) / "base.brep"
            self._gmsh.write(str(path))
            self._base_geometry = path

    def _apply_split(self, split: SplitLine) -> None:
        reason = self.split_unavailable_reason()
        if reason:
            raise ValueError(reason)
        self._ensure_preview()
        self._save_base_geometry()
        old = self._current_snapshot()
        try:
            self._imprint(split, old)
        except _split.SplitMissed:
            raise
        except Exception:
            # put the geometry back exactly as it was (the imprint may have touched it)
            self._rebuild_geometry(list(self.split_lines), quiet=True)
            raise
        self.split_lines.append(split)
        self._geometry_changed(old)

    def _rebuild_geometry(self, splits: list[SplitLine], quiet: bool = False) -> None:
        """Re-create the geometry from before the first split line and apply ``splits``."""
        if self._base_geometry is None:
            if splits:
                raise RuntimeError("no saved geometry to rebuild from")
            return
        gmsh = self._gmsh
        old = self._current_snapshot()
        gmsh.clear()
        gmsh.model.add("fea")
        self._fea_groups = []
        gmsh.merge(str(self._base_geometry))
        applied, skipped = [], []
        for s in splits:
            gmsh.model.mesh.clear()
            self._ensure_preview()
            snap = _split.snapshot(gmsh, self.model_dim - 1, self.size)
            try:
                self._imprint(s, snap)
                applied.append(s)
            except ValueError:
                skipped.append(s.name)
        self.split_lines = applied
        self._geometry_changed(old)
        if skipped and not quiet:
            self.geometry_note = (self.geometry_note + "; " if self.geometry_note else "") + \
                f"could not re-apply {', '.join(skipped)} (removed)"

    def _geometry_changed(self, old) -> None:
        """After a split: new preview, and fixtures / loads moved onto the new entities."""
        gmsh = self._gmsh
        gmsh.model.mesh.clear()
        self.mesh = None
        self.mesh_is_current = False
        self.mesh_note = ""
        self.mesh_repair_note = ""
        self._ensure_preview()
        new = _split.snapshot(gmsh, self.model_dim - 1, self.size)
        maps = {d: _split.match(old, new, d) for d in range(self.model_dim)}
        dropped = []

        def moved(item):
            if getattr(item, "location", None) is not None:
                return item
            tags = _split.remap(maps, item.dim, item.tags)
            if not tags:
                dropped.append(item.name)
                return None
            return item if tags == tuple(item.tags) else replace(item, tags=tags)

        self.fixtures = [f for f in map(moved, self.fixtures) if f is not None]
        self.loads = [ld for ld in map(moved, self.loads) if ld is not None]
        self.mesh_controls = [c for c in map(moved, self.mesh_controls) if c is not None]
        self.material_assignments, lost = self._refind_assignments(self.material_assignments)
        dropped += lost
        self._snaps.setdefault(self._geometry_version, old)
        self._geometry_version += 1
        self._snaps[self._geometry_version] = new
        self.geometry_note = (f"removed {', '.join(dropped)}: its faces / edges no longer exist"
                              if dropped else "")
        self._changed()

    def _changed(self) -> None:
        self._version += 1
        self._record()

    # ------------------------------------------------------------------ undo / redo
    _MAX_UNDO = 100

    def _state(self) -> _State:
        return _State(tuple(self.fixtures), tuple(self.loads), tuple(self.split_lines), tuple(self.mesh_controls),
                      self.material, self.thickness, self.plane, self.mesh_settings,
                      (self.gravity_on, self.gravity_direction, self.gravity_magnitude),
                      tuple(sorted(self._counter.items())), self.delta_T, tuple(self.material_assignments),
                      self._geometry_version)

    def reset_history(self) -> None:
        """Forget the undo history; the current model becomes the first state."""
        self._undo = [self._state()] if self.has_model else []
        self._redo = []
        self._prune_snapshots()

    def _record(self) -> None:
        if self._restoring or not self.has_model:
            return
        st = self._state()
        if self._undo and self._undo[-1] == st:      # nothing the user sees changed
            self._undo[-1] = st                      # (but keep the current geometry version)
            return
        self._undo.append(st)
        del self._undo[:-self._MAX_UNDO]
        self._redo.clear()
        self._prune_snapshots()

    def _prune_snapshots(self) -> None:
        keep = {s.geometry for s in self._undo + self._redo} | {self._geometry_version}
        for k in [k for k in self._snaps if k not in keep]:
            del self._snaps[k]

    @property
    def can_undo(self) -> bool:
        return len(self._undo) > 1

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_text(self) -> str:
        """What :meth:`undo` would take back, e.g. "add Fixture-2" ("" if nothing)."""
        return _change_text(self._undo[-2], self._undo[-1]) if self.can_undo else ""

    def redo_text(self) -> str:
        return _change_text(self._undo[-1], self._redo[-1]) if self.can_redo else ""

    def undo(self) -> str:
        """Take back the last change (fixture, load, split line, material, settings, ...).

        Returns what was undone. The mesh and results are not part of the history: if the
        change touched the geometry or mesh settings the model has to be meshed again.
        """
        if not self.can_undo:
            raise ValueError("nothing to undo")
        text = self.undo_text()
        current = self._undo.pop()
        self._redo.append(current)
        self._undo[-1] = self._restore(self._undo[-1])
        return text

    def redo(self) -> str:
        if not self.can_redo:
            raise ValueError("nothing to redo")
        text = self.redo_text()
        self._undo.append(self._restore(self._redo.pop()))
        return text

    def _current_snapshot(self) -> _split.Snapshot:
        """Triangulation of the current geometry (cached per geometry version)."""
        snap = self._snaps.get(self._geometry_version)
        if snap is None:
            self._ensure_preview()
            snap = _split.snapshot(self._gmsh, self.model_dim - 1, self.size)
            self._snaps[self._geometry_version] = snap
        return snap

    def _restore(self, st: _State) -> _State:
        """Make ``st`` the current model state; returns it with today's geometry version / tags."""
        self._restoring = True
        try:
            groups = [list(st.fixtures), list(st.loads), list(st.mesh_controls)]
            if st.geometry != self._geometry_version:
                # the split lines differ: rebuild that geometry and find each item's entities
                # again from points on them (entity numbers are not stable across rebuilds)
                snap = self._snaps.get(st.geometry)
                if snap is None:
                    raise RuntimeError("the geometry of that step is no longer available")
                anchored = [[(it, None if getattr(it, "location", None) is not None or it.dim < 0
                              else _split.anchor_points(snap, it.dim, it.tags)) for it in g] for g in groups]
                self._rebuild_geometry(list(st.split_lines), quiet=True)
                new = self._current_snapshot()
                groups = []
                for g in anchored:
                    out = []
                    for it, pts in g:
                        if pts is None:
                            out.append(it)
                            continue
                        tags = tuple(sorted(_split.entities_at(new, it.dim, pts)))
                        if tags:
                            out.append(it if tags == tuple(it.tags) else replace(it, tags=tags))
                    groups.append(out)
            before = (self.mesh_settings, tuple(self.mesh_controls))
            self.fixtures, self.loads, self.mesh_controls = groups
            self.material_assignments = self._refind_assignments(st.material_assignments)[0]
            self.material = st.material
            self.thickness, self.plane = st.thickness, st.plane
            self.mesh_settings = st.mesh_settings
            self.gravity_on, self.gravity_direction, self.gravity_magnitude = st.gravity
            self.delta_T = st.delta_T
            self._counter = dict(st.counter)
            if (self.mesh_settings, tuple(self.mesh_controls)) != before:
                self.mesh_is_current = False
            self.geometry_note = ""
            self._version += 1
        finally:
            self._restoring = False
        restored = self._state()
        self._prune_snapshots()
        return restored

    # ------------------------------------------------------------------ project files
    @property
    def is_modified(self) -> bool:
        """True if the model changed since it was last saved or opened as a project."""
        if not self.has_model:
            return False
        return self._saved_state is None or self._state() != self._saved_state

    def mark_saved(self) -> None:
        self._saved_state = self._state() if self.has_model else None

    def save_project(self, path: str | os.PathLike, *, include_results: bool = False) -> Path:
        """Save the model (geometry, split lines, fixtures, loads, material, mesh settings and
        controls) to a ``.feaproj`` file. ``include_results``: also the mesh, so opening the file
        restores it and solves again (same results); otherwise mesh and solve after opening."""
        from .project_file import save

        return save(self, path, include_results=include_results)

    def open_project(self, path: str | os.PathLike) -> None:
        """Open a ``.feaproj`` file saved by :meth:`save_project`."""
        from .project_file import load

        load(self, path)

    @property
    def result_is_current(self) -> bool:
        return self.result is not None and self._result_version == self._version

    # ------------------------------------------------------------------ material / settings
    def set_material(self, material: Material | None) -> None:
        self.material = material
        self._changed()

    def set_2d_settings(self, thickness: float | None = None, plane: str | None = None) -> None:
        if thickness is not None:
            if not thickness > 0:
                raise ValueError("thickness must be positive")
            self.thickness = float(thickness)
        if plane is not None:
            if plane not in ("stress", "strain"):
                raise ValueError("plane must be 'stress' or 'strain'")
            self.plane = plane
        self._changed()

    def set_mesh_settings(self, settings: MeshSettings) -> None:
        if settings.size is not None and not settings.size > 0:
            raise ValueError("element size must be positive")
        if settings.order not in (1, 2):
            raise ValueError("element order must be 1 or 2")
        if settings != self.mesh_settings:
            self.mesh_settings = settings
            self.mesh_is_current = False
            self._changed()

    # ------------------------------------------------------------------ display
    def _ensure_preview(self) -> None:
        """Make sure there is a surface tessellation to draw (a coarse mesh for CAD)."""
        gmsh = self._gmsh
        if self._mesh_only or (len(gmsh.model.mesh.getElementTypes(2)) and len(gmsh.model.mesh.getElementTypes(1))):
            # (a mesh file's mesh is the model: never replace it with a preview)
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
        for e in self.entities(0):
            verts.append(e.centroid)
            vtags.append(e.tag)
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
    def generate_mesh(self, settings: MeshSettings | None = None, *, size_field=None,
                      size_limits: tuple[float, float] | None = None) -> Mesh:
        """Mesh the geometry with the current (or given) settings and return the mesh.

        ``size_field``: optional list of Gmsh list-view data ``(type, count, values)`` giving
        target element sizes over the old mesh (used by the adaptive convergence study);
        ``size_limits`` = (min, max) element size in that case.
        """
        if not self.has_model:
            raise ValueError("open or create a model first")
        if settings is not None:
            self.set_mesh_settings(settings)
        if size_field is None:
            self.mesh_note = ""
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
                      "Mesh.MeshSizeFromCurvature", "Mesh.Algorithm", "Mesh.MeshSizeExtendFromBoundary",
                      "Mesh.MeshSizeFromPoints")}
            views, fields = [], []
            try:
                gmsh.option.setNumber("Mesh.MeshSizeMax", size)
                gmsh.option.setNumber("Mesh.MeshSizeMin", 0)
                # elements per 2*pi of curvature; off for STL, whose facet edges look like sharp
                # "curvature" and would refine holes and fillets far too much (3x the elements)
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0 if self._stl_source is not None else 12)
                fld = gmsh.model.mesh.field
                background = []                # size fields; the smallest size wins
                coarse = size
                if size_field is not None:     # adaptive: element sizes come from a background field
                    v = gmsh.view.add("fea_target_size")
                    for code, count, values in size_field:
                        gmsh.view.addListData(v, code, count, values)
                    views.append(v)
                    pv_field = fld.add("PostView")
                    fields.append(pv_field)
                    fld.setNumber(pv_field, "ViewTag", v)
                    background.append(pv_field)
                    for k in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints",
                              "Mesh.MeshSizeFromCurvature"):
                        gmsh.option.setNumber(k, 0)
                    if size_limits is not None:
                        gmsh.option.setNumber("Mesh.MeshSizeMin", size_limits[0])
                        gmsh.option.setNumber("Mesh.MeshSizeMax", size_limits[1])
                        coarse = size_limits[1]
                for mc in self.mesh_controls:  # mesh controls: finer elements near chosen entities
                    tags = self._control_field(mc, coarse)
                    fields.extend(tags)
                    background.append(tags[-1])
                if len(background) > 1:
                    smallest = fld.add("Min")
                    fields.append(smallest)
                    fld.setNumbers(smallest, "FieldsList", background)
                    background = [smallest]
                if background:
                    fld.setAsBackgroundMesh(background[0])
                if self.model_dim == 2 and s.quads:
                    gmsh.option.setNumber("Mesh.RecombineAll", 1)
                    gmsh.option.setNumber("Mesh.Algorithm", 8)   # frontal-Delaunay for quads
                gmsh.model.mesh.generate(self.model_dim)
                if s.order > 1:
                    # STL surfaces are flat facets: curving mid-side nodes onto them adds no accuracy
                    # and folds elements at holes and fillets, so STL models get straight-sided
                    # quadratic elements. CAD models (STEP, SLDPRT, ...) keep curved ones.
                    straight = 1 if self._stl_source is not None else 0
                    old = gmsh.option.getNumber("Mesh.SecondOrderLinear")
                    gmsh.option.setNumber("Mesh.SecondOrderLinear", straight)
                    try:
                        gmsh.model.mesh.setOrder(s.order)
                    finally:
                        gmsh.option.setNumber("Mesh.SecondOrderLinear", old)
            except Exception as exc:
                raise RuntimeError(f"meshing failed: {exc}") from exc
            finally:
                for k, v in saved.items():
                    gmsh.option.setNumber(k, v)
                for f in reversed(fields):
                    gmsh.model.mesh.field.remove(f)       # also stops it being the background field
                for v in views:
                    gmsh.view.remove(v)
        self._preview = False
        self._sync_groups()
        self.mesh = from_gmsh_model()
        self.mesh_repair_note = ""
        if not self._mesh_only:
            self._repair_invalid_elements()
        self.mesh_is_current = True
        self._changed()
        return self.mesh

    def _repair_invalid_elements(self) -> None:
        """Fix elements that fold over (det J <= 0) right after meshing.

        Curved second-order elements next to small or faceted surface features (holes,
        fillets, STL facets, adaptive refinement) can turn inside out. The mid-side nodes of
        each folded element are moved back to their straight-edge positions (a straight-sided
        element cannot fold if its corners are valid), repeated a few times because moving a
        shared node also changes the neighbours; if elements still fold, the whole mesh uses
        straight-sided quadratic elements. Linear elements get Gmsh's standard optimizer.
        (Gmsh's own high-order optimizer is not used: it can run for many minutes.)
        """
        from ..elements import shape_functions
        from ..mesh.element_types import element_type_from_name
        from ..solver import invalid_elements

        gmsh = self._gmsh
        bad = invalid_elements(self.mesh)
        if not bad:
            return
        n_bad = sum(len(v) for v in bad.values())
        order = max(b.order for b in self.mesh.domain_blocks())
        if order == 1:
            for method in ("", "Netgen"):
                try:
                    gmsh.model.mesh.optimize(method)
                except Exception:
                    continue
                self._sync_groups()
                self.mesh = from_gmsh_model()
                if not invalid_elements(self.mesh):
                    self.mesh_repair_note = f"repaired {n_bad} inverted element(s) (Gmsh mesh optimizer)"
                    return
            left = invalid_elements(self.mesh)
            self.mesh_repair_note = (f"{sum(len(v) for v in left.values())} element(s) are still inverted - "
                                     "try a different element size")
            return

        linear_name = {"triangle": "tri3", "quadrilateral": "quad4", "tetrahedron": "tet4",
                       "hexahedron": "hex8", "prism": "wedge6"}
        for _ in range(3):
            for blk in self.mesh.domain_blocks():
                rows = bad.get(blk.name)
                if rows is None or blk.etype.family not in linear_name:
                    continue
                et = blk.etype
                lin = element_type_from_name(linear_name[et.family])
                nc = et.num_corner_nodes
                local = np.asarray(et.local_coords, dtype=float)[nc:, : et.dim]
                N_lin, _ = shape_functions(lin, local)                       # (higher nodes, corners)
                corners = self.mesh.nodes[blk.connectivity[rows, :nc]]       # (e, nc, 3)
                straight = np.einsum("hc,ecd->ehd", N_lin, corners)         # straight-edge positions
                tags = self.mesh.node_tags[blk.connectivity[rows, nc:]]
                for tag, xyz in zip(tags.ravel(), straight.reshape(-1, 3)):
                    try:
                        gmsh.model.mesh.setNode(int(tag), [float(v) for v in xyz], [])
                    except Exception:
                        pass
            self.mesh = from_gmsh_model()
            bad = invalid_elements(self.mesh)
            if not bad:
                self._sync_groups()
                self.mesh = from_gmsh_model()
                self.mesh_repair_note = (f"straightened {n_bad} folded curved element(s) "
                                         "(mid-side nodes moved to straight edges)")
                return
        # last resort: straight-sided quadratic elements everywhere
        saved = gmsh.option.getNumber("Mesh.SecondOrderLinear")
        try:
            gmsh.option.setNumber("Mesh.SecondOrderLinear", 1)
            gmsh.model.mesh.setOrder(1)
            gmsh.model.mesh.setOrder(order)
        finally:
            gmsh.option.setNumber("Mesh.SecondOrderLinear", saved)
        self._sync_groups()
        self.mesh = from_gmsh_model()
        left = invalid_elements(self.mesh)
        if not left:
            self.mesh_repair_note = (f"{n_bad} curved element(s) folded over; used straight-sided quadratic "
                                     "elements everywhere")
        else:
            self.mesh_repair_note = (f"{sum(len(v) for v in left.values())} element(s) are still inverted - "
                                     "try a different element size")

    def hinge_geometry(self, dim: int, tags) -> tuple[np.ndarray, np.ndarray, float]:
        """Axis, centre and radius of a round hole (cylindrical faces in 3D, circular edges in 2D),
        fitted to the current mesh or preview tessellation. Raises ValueError if not round."""
        from ..boundary_conditions import (MIN_HINGE_ARC, _fit_axis, _fit_circle_center, _refine_cylinder,
                                           arc_span)

        gmsh = self._gmsh
        pts, normals = [], []
        for t in tags:
            ntags, xyz, _ = gmsh.model.mesh.getNodes(dim, int(t), includeBoundary=True)
            pts.append(np.asarray(xyz, dtype=float).reshape(-1, 3))
            if self.model_dim == 3:
                types, _, enodes = gmsh.model.mesh.getElements(dim, int(t))
                lookup = {int(n): i for i, n in enumerate(gmsh.model.mesh.getNodes()[0])}
                allxyz = gmsh.model.mesh.getNodes()[1].reshape(-1, 3)
                for typ, en in zip(types, enodes):
                    _, _, _, nn, _, nc = gmsh.model.mesh.getElementProperties(int(typ))
                    c = np.array([[lookup[int(k)] for k in row[:nc]]
                                  for row in np.asarray(en, dtype=np.int64).reshape(-1, nn)])
                    x = allxyz[c]
                    normals.append(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]))
        pts = np.unique(np.concatenate(pts), axis=0) if pts else np.zeros((0, 3))
        if len(pts) < 4:
            raise ValueError("the pin / hinge selection is too small; select the inside face of a round hole")
        if self.model_dim == 3:
            n = np.concatenate(normals)
            n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
            axis = _fit_axis(n)
            center = _fit_circle_center(pts, axis)
            axis, center = _refine_cylinder(pts, axis, center)
        else:
            axis = np.array([0.0, 0.0, 1.0])
            center = _fit_circle_center(pts, axis)
        rel = pts - center
        rad = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
        radius = float(rad.mean())
        radial = (rel - np.outer(rel @ axis, axis)) / np.maximum(rad, 1e-300)[:, None]
        if radius <= 0 or rad.std() > 0.05 * radius or arc_span(radial, axis) < MIN_HINGE_ARC:
            raise ValueError("a pin / hinge needs a round hole: select the cylindrical inside face(s) of a "
                             "hole (2D: its circular edge)")
        return axis, center, radius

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
            if ld.location is not None:
                continue
            add(ld.dim, ld.tags, f"{_FEA_GROUP_PREFIX}load_{i}")
            if ld.per_item and ld.dim > 0:          # one group per entity: each gets the full force
                for t in ld.tags:
                    add(ld.dim, [t], f"{_FEA_GROUP_PREFIX}load_{i}_item_{t}")

    def build_load_case(self) -> LoadCase:
        """Supports and loads on the current mesh, as a :class:`LoadCase`."""
        if self.mesh is None:
            raise ValueError("mesh the model first")
        self._sync_groups()
        self.mesh = from_gmsh_model()
        lc = LoadCase(self.mesh, thickness=self.thickness if self.ndim == 2 else 1.0, name=self.name)
        for i, f in enumerate(self.fixtures):
            group = f"{_FEA_GROUP_PREFIX}fixture_{i}"
            if f.kind == "roller":
                lc.roller(group)
            elif f.kind == "hinge":
                lc.hinge(group, axial=f.axial)
            elif f.kind == "displacement":
                lc.displacement(group, **{f"u{c}": v for c, v in zip(f.components, f.values)})
            else:
                lc.fix(group, f.components[: 3])
        for i, ld in enumerate(self.loads):
            group = f"{_FEA_GROUP_PREFIX}load_{i}"
            if ld.location is not None:
                lc.point_load(ld.vector(self.ndim), at=ld.location[: self.ndim])
            elif ld.kind == "moment":
                vec = ld.vector(3)
                lc.moment(group, vec[2] if self.ndim == 2 else vec)
            elif ld.kind == "pressure":
                lc.distributed_load(group, pressure=ld.magnitude)
            elif ld.kind == "bearing":
                lc.distributed_load(group, pressure=self._bearing_pressure(ld, group))
            elif ld.kind == "traction":
                lc.distributed_load(group, traction=ld.vector(self.ndim))
            elif ld.dim == 0:
                nodes = self.mesh.group_nodes(group)
                share = 1.0 if ld.per_item else 1.0 / len(nodes)
                for n in nodes:
                    lc.point_load(ld.vector(self.ndim) * share, node=int(n))
            elif ld.per_item:
                for t in ld.tags:
                    lc.distributed_load(f"{group}_item_{t}", total_force=ld.vector(self.ndim))
            else:
                lc.distributed_load(group, total_force=ld.vector(self.ndim))
        return lc

    def _bearing_pressure(self, ld: Load, group: str):
        """Pressure p(x) = p0 max(0, cos theta) on a hole (theta from the load direction), with p0
        found numerically so the consistent nodal forces add up to exactly the bearing force."""
        axis, center, _ = self.hinge_geometry(ld.dim, ld.tags)
        d = np.asarray(ld.direction, dtype=float)

        def shape(x):
            rel = np.asarray(x, dtype=float) - center
            rel = rel - np.outer(rel @ axis, axis)
            r = np.linalg.norm(rel, axis=1)
            return np.maximum(0.0, (rel @ d) / np.maximum(r, 1e-300))

        probe = LoadCase(self.mesh, thickness=self.thickness if self.ndim == 2 else 1.0)
        along = float(probe.distributed_load(group, pressure=shape).resultant[: self.ndim] @ d[: self.ndim])
        if not along > 0:
            raise ValueError(f"{ld.name}: no part of the selected hole faces the load direction")
        p0 = ld.magnitude / along
        return lambda x: p0 * shape(x)

    def has_linear_elements(self) -> bool:
        """True if the analysis mesh uses first-order (linear) elements."""
        return self.mesh is not None and any(b.order == 1 for b in self.mesh.domain_blocks())

    # ------------------------------------------------------------------ solving
    def set_gravity(self, on: bool, direction=None, magnitude: float | None = None) -> None:
        """Gravity body force (rho g) on/off, its direction and magnitude (m/s^2)."""
        if direction is not None:
            d = np.zeros(3)
            d[: len(direction)] = np.asarray(direction, dtype=float)[:3]
            if self.ndim == 2 and abs(d[2]) > 1e-12:
                raise ValueError("a 2D model has no z direction")
            n = np.linalg.norm(d)
            if n == 0:
                raise ValueError("gravity direction must be a non-zero vector")
            self.gravity_direction = tuple(float(x) for x in d / n)
        if magnitude is not None:
            if not magnitude > 0:
                raise ValueError("gravity must be positive")
            self.gravity_magnitude = float(magnitude)
        self.gravity_on = bool(on)
        self._changed()

    def set_temperature_change(self, delta_T: float) -> None:
        """Uniform temperature change of the whole part, K (= degrees C); 0 turns it off."""
        dt = float(delta_T)
        if not math.isfinite(dt):
            raise ValueError("temperature change must be a number")
        if abs(dt) > 2000:
            raise ValueError("temperature change must be within +-2000 K (linear elasticity)")
        self.delta_T = dt
        self._changed()

    @property
    def has_loading(self) -> bool:
        """Something loads the part: a load, gravity, a temperature change or a moving support."""
        return bool(self.loads or self.gravity_on or self.delta_T or any(f.is_moving for f in self.fixtures))

    def gravity_vector(self) -> np.ndarray:
        d = self.gravity_direction or ((0.0, -1.0, 0.0) if self.ndim == 2 else (0.0, 0.0, -1.0))
        return (self.gravity_magnitude * np.asarray(d))[: self.ndim]

    def solve(self) -> StaticResult:
        """Build the load case on the current mesh and run the static solver."""
        run = self.prepare_solve()
        return self.accept_result(run(), self._version)

    def prepare_solve(self):
        """Check the model and build the load case (uses Gmsh: call it on the GUI thread).

        Returns a function without arguments that runs the solver and returns the
        :class:`StaticResult`; it only uses NumPy / SciPy, so it can run in a worker thread.
        Pass its result to :meth:`accept_result`.
        """
        if not self.has_model:
            raise ValueError("open or create a model first")
        assigned = self.materials_by_body()
        if self.material is None and (not assigned or any(b.tag not in assigned for b in self.bodies())):
            raise ValueError("assign a material first (Material library)")
        if self.mesh is None or not self.mesh_is_current:
            raise ValueError("mesh the model first (Mesh button)")
        if not self.fixtures:
            raise ValueError("add at least one fixture: an unsupported part moves freely and cannot be solved")
        if not self.has_loading:
            raise ValueError("add a load (or gravity, a temperature change or an enforced displacement) first")
        used = self.used_materials()
        for m in used:
            if self.gravity_on and m.density is None:
                raise ValueError(f"{m.name} has no density, so gravity cannot be applied")
            if self.delta_T and m.alpha is None:
                raise ValueError(f"{m.name} has no thermal expansion coefficient, so a temperature "
                                 "change cannot be applied (give one in a custom material)")
        lc = self.build_load_case()
        material = self.material if self.material is not None else used[0]
        options = dict(plane=self.plane, gravity=self.gravity_vector() if self.gravity_on else None,
                       alpha=(material.alpha or 0.0) if self.delta_T else 0.0, delta_T=self.delta_T,
                       materials=assigned or None)
        return lambda: solve_static(lc, material, **options)

    def accept_result(self, result: StaticResult, version: int) -> StaticResult:
        """Keep ``result``, solved for the model as it was at ``version`` (see :meth:`prepare_solve`);
        it counts as current only if the model has not changed since."""
        self.result = result
        self._result_version = version
        return result

    # ------------------------------------------------------------------ mesh convergence
    def run_convergence(self, *, adaptive: bool = True, tolerance: float = 0.02, target_error: float = 0.05,
                        max_iterations: int = 6, max_elements: int | None = None, progress=None,
                        criteria: tuple[str, ...] = ("displacement", "energy", "stress")):
        """Automatic mesh convergence study: solve, estimate the error, refine, repeat.

        Converged when every quantity in ``criteria`` ("displacement" = max displacement,
        "energy" = strain energy, "stress" = max von Mises) changes by less than ``tolerance``
        (relative) between two successive meshes. ``adaptive=True`` refines where the
        Zienkiewicz-Zhu error is high, cutting the estimated error by ~40 % per step (never
        coarsening); ``False`` refines everywhere (element size x 0.7 per step). ``progress(step)`` is called after every solve; returning
        False stops the study. The finest mesh and its result are kept.
        """
        import time

        from ..adaptivity import (ConvergenceStep, ConvergenceStudy, element_sizes, peak_element_size,
                                  refined_sizes, size_field_data, strain_energy, zz_error)

        if self._mesh_only:
            raise ValueError("a model opened from a .msh file has no geometry to re-mesh")
        if not 0 < tolerance < 1 or not 0 < target_error < 1:
            raise ValueError("tolerance and target error must be between 0 and 1")
        if max_iterations < 2:
            raise ValueError("a convergence study needs at least 2 iterations")
        criteria = tuple(criteria)
        if not criteria or not set(criteria) <= {"displacement", "energy", "stress"}:
            raise ValueError("criteria must be a non-empty subset of 'displacement', 'energy', 'stress'")
        if max_elements is None:
            max_elements = 40_000
        if self.mesh is None or not self.mesh_is_current or self.has_linear_elements():
            self.generate_mesh(replace(self.mesh_settings, order=2))
        t_char = self.characteristic_thickness()
        h_min = max(t_char / 100.0, self.size / 5000.0)
        h_max = max(self.size / 10.0, h_min * 2)
        steps: list = []
        converged, reason = False, ""
        singular_note = ""
        # Gmsh builds tetrahedra ~22 % larger than the requested size (triangles match it), so
        # size requests are divided by this factor; otherwise each re-mesh would drift coarser.
        calibration = 1.22 if self.model_dim == 3 else 1.0
        for k in range(max_iterations):
            t0 = time.perf_counter()
            res = self.solve()
            est = zz_error(res)
            sizes_now = element_sizes(res)
            step = ConvergenceStep(
                iteration=k + 1, n_nodes=res.mesh.n_nodes, n_elements=res.mesh.n_elements,
                dofs=res.load_case.n_dofs, max_displacement=float(res.displacement_magnitude.max()),
                strain_energy=strain_energy(res), max_von_mises=res.peak("von Mises stress")[0],
                error_percent=100 * est.relative_error, seconds=time.perf_counter() - t0)
            if steps:
                prev = steps[-1]

                def rel(a, b):
                    return abs(a - b) / max(abs(a), 1e-300)
                step.change_displacement = rel(step.max_displacement, prev.max_displacement)
                step.change_energy = rel(step.strain_energy, prev.strain_energy)
                step.change_von_mises = rel(step.max_von_mises, prev.max_von_mises)
            steps.append(step)
            if progress is not None and progress(step) is False:
                reason = "stopped by the user"
                break
            # A peak stress that is still growing although it already sits in the smallest
            # allowed elements is a stress singularity (sharp inside corner, point load, fixed
            # edge): it would only stop growing because the mesh cannot get finer, so it must not
            # count towards convergence. (A real stress concentration, e.g. at a hole, settles.)
            stress_growing = step.change_von_mises is not None and step.change_von_mises > tolerance
            if "stress" in criteria and not singular_note and stress_growing:
                node = res.peak("von Mises stress")[1]
                if peak_element_size(res, node, sizes_now) <= 1.6 * calibration * h_min:
                    singular_note = ("the peak von Mises stress sits in the smallest elements and keeps "
                                     "growing with refinement - a stress singularity (sharp inside corner, "
                                     "point load or fixed edge). It was left out of the convergence test; "
                                     "read stresses away from that spot")
                    criteria = tuple(c for c in criteria if c != "stress") or ("displacement", "energy")
            changes = {"displacement": step.change_displacement, "energy": step.change_energy,
                       "stress": step.change_von_mises}
            names = {"displacement": "max displacement", "energy": "strain energy",
                     "stress": "max von Mises stress"}
            if step.change_displacement is not None and all(changes[c] <= tolerance for c in criteria):
                converged = True
                reason = (" and ".join(names[c] for c in criteria) + f" changed by less than "
                          f"{100 * tolerance:g} % (estimated error {step.error_percent:.2f} %)")
                break
            if k == max_iterations - 1:
                reason = f"reached {max_iterations} iterations"
                if step.change_displacement is not None:
                    still = [names[c] for c in criteria if changes[c] > tolerance]
                    reason += "; still changing: " + ", ".join(
                        f"{n} ({100 * changes[c]:.2g} %)" for n, c in zip(still, [c for c in criteria if changes[c] > tolerance]))
                    if "stress" in criteria and changes["stress"] > tolerance and changes["displacement"] <= tolerance:
                        reason += (". The peak stress keeps growing while displacements have converged: this is "
                                   "usually a stress singularity (sharp inside corner, point load or fixed edge), "
                                   "where the peak never converges - judge stresses away from that spot")
                break
            target = min(target_error, 0.6 * est.relative_error) if adaptive else target_error
            sizes, predicted = refined_sizes(res, est, target, h_min=calibration * h_min,
                                             h_max=calibration * h_max, max_elements=max_elements,
                                             uniform=not adaptive)
            sizes = [hn / calibration for hn in sizes]       # ask Gmsh for what it will really build
            if k > 0 and step.n_elements >= 0.9 * max_elements and predicted >= 0.9 * max_elements:
                reason = f"element limit ({max_elements}) reached"
                break
            t0 = time.perf_counter()
            # Cap the size at the largest size requested: on curved walls some new mesh points lie
            # just outside the old (faceted) mesh, where the size field has no value and Gmsh would
            # otherwise fall back to a coarse default - making the "refined" mesh coarser.
            largest = float(max(np.max(s) for s in sizes if len(s)))
            self.generate_mesh(size_field=size_field_data(res, sizes),
                               size_limits=(h_min, max(min(h_max, largest), h_min * 1.01)))
            self.mesh_note = f"{'adaptive' if adaptive else 'uniform'} refinement {k + 1}"
        if not self.result_is_current:
            self.solve()
        if singular_note:
            reason = f"{reason}. Note: {singular_note}"
        if any(ld.dim == 0 for ld in self.loads):
            reason += (". Point loads make the displacement right under the load grow with refinement too; "
                       "apply forces on faces or edges for a clean convergence study")
        study = ConvergenceStudy(steps, converged, reason, tolerance, target_error, adaptive)
        self.convergence = study
        return study

    # ------------------------------------------------------------------ checks
    def issues(self) -> list[tuple[str, str]]:
        """Readiness checks: list of (level, message), level "ok" / "warning"."""
        if not self.has_model:
            return [("warning", "No model: open a file or create a shape")]
        out = []
        assigned = self.materials_by_body()
        uncovered = [b.tag for b in self.bodies() if b.tag not in assigned]
        if self.material is not None:
            out.append(("ok", f"Material: {self.material.name}"
                        + (" (other bodies: see Materials)" if assigned and uncovered else "")))
        elif assigned and not uncovered:
            out.append(("ok", "Material: every body has its own"))
        else:
            out.append(("warning", "No material assigned (Material Library)"))
        if self.material_assignments:
            names = ", ".join(dict.fromkeys(m.name for m in assigned.values()))
            out.append(("ok", f"{len(self.material_assignments)} body material(s): {names}"))
        if len(self.bodies()) > 1:
            pieces = self.body_pieces()
            if len(pieces) == 1:
                out.append(("ok", f"{len(self.bodies())} bodies, bonded where they touch"))
            else:
                out.append(("warning", f"{len(self.bodies())} bodies in {len(pieces)} separate pieces: pieces "
                                       "that share no face are not connected, so each needs its own fixtures"))
        if self.load_note:
            out.append(("warning", self.load_note))
        out.append(("ok", f"{len(self.fixtures)} fixture(s)") if self.fixtures else
                   ("warning", "No fixtures: the part could move freely"))
        if self.loads:
            out.append(("ok", f"{len(self.loads)} load(s)"))
        elif not self.has_loading:
            out.append(("warning", "No loads"))
        if self.delta_T:
            no_alpha = [m.name for m in self.used_materials() if m.alpha is None]
            if no_alpha:
                out.append(("warning", f"Temperature change: {', '.join(no_alpha)} has no thermal expansion"))
            else:
                out.append(("ok", f"Temperature change {units.fmt(self.delta_T, 'temperature_change', 4)}"))
        if self.mesh is None:
            out.append(("warning", "Not meshed yet (Mesh button)"))
        elif not self.mesh_is_current:
            out.append(("warning", "Mesh settings or controls changed: re-mesh"))
        else:
            report = self.mesh.check()
            out.append(("ok" if report.ok else "warning",
                        f"Mesh: {self.mesh.n_elements} elements, {self.mesh.n_nodes} nodes"
                        + ("" if report.ok else " (mesh check found problems)")))
            if self.mesh_repair_note:
                out.append(("warning" if "still inverted" in self.mesh_repair_note else "ok",
                            "Mesh " + self.mesh_repair_note))
            if self.has_linear_elements():
                out.append(("warning", "Linear elements are too stiff in bending: "
                                       "use Quadratic in the Mesh dialog"))
            if not self._mesh_only:
                t = self.characteristic_thickness()
                h = self.mesh_settings.size or self.default_mesh_size()
                if h > 0.75 * t:
                    out.append(("warning", f"Elements ({units.fmt(h, 'length', 3)}) are coarse for the "
                                           f"~{units.fmt(t, 'length', 3)} thick section: use about "
                                           f"{units.fmt(t / 2, 'length', 2)} or less"))
        if self.result is None:
            out.append(("warning", "Not solved yet (Solve button)"))
        elif not self.result_is_current:
            out.append(("warning", "Model changed since the last solve: solve again"))
        else:
            fos, _ = self.result.peak("Factor of safety")
            out.append(("ok" if fos >= 1 else "warning",
                        f"Solved: min factor of safety {fos:.3g}" + ("  (yields!)" if fos < 1 else "")))
        return out

    def summary_lines(self) -> list[str]:
        lines = [f"{self.name}: {self.model_dim}D model"]
        if self.model_dim == 2:
            lines.append(f"thickness {units.fmt(self.thickness, 'length', 6)}, plane {self.plane}")
        return lines
