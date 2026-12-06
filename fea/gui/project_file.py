"""Save and open FEA projects (``.feaproj``).

A project file is a zip archive with two members:

* ``project.json``: the material, 2D settings, mesh settings and controls, gravity, split
  lines, fixtures and loads, and the display units;
* ``geometry.*``: the part itself. CAD models (STEP, IGES, SolidWorks, New shape) are stored as
  an OpenCASCADE BREP of the geometry *before* any split line, so the split lines are applied
  again when the project is opened. STL, Gmsh .geo and .msh models are stored as the original
  file.

Gmsh numbers faces and edges as it reads a file, and those numbers can differ between the
original file and the stored copy. So every fixture, load and mesh control also records one
point on each of its entities (``anchors``); opening a project finds the entities at those
points again. The mesh and the results are not saved: mesh and solve again after opening.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

from ..materials import Material
from . import split_lines as _split
from . import units
from .project import (MESH_EXTENSIONS, PROJECT_EXTENSION, STL_EXTENSIONS, Fixture, Load, MeshControl,
                      MeshSettings, Project)
from .split_lines import SplitLine

__all__ = ["save", "load", "FORMAT", "VERSION"]

FORMAT = "megn453-fea-project"
VERSION = 1


# --------------------------------------------------------------------------- helpers
def _material_dict(m: Material | None) -> dict | None:
    if m is None:
        return None
    return {"name": m.name, "E": m.E, "nu": m.nu, "yield_strength": m.yield_strength, "G": m.G,
            "description": m.description, "density": m.density, "alpha": m.alpha}


def _material(d: dict | None) -> Material | None:
    if not d:
        return None
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # G mismatch was already reported when created
        return Material(d["name"], E=d["E"], nu=d["nu"], yield_strength=d["yield_strength"], G=d.get("G"),
                        description=d.get("description", ""), density=d.get("density"),
                        alpha=d.get("alpha"))


def _tuple(v):
    if isinstance(v, list):
        return tuple(_tuple(x) for x in v)
    return v


def _geometry_file(project: Project, folder: Path) -> tuple[str, str | None]:
    """Write the part into ``folder``; returns (member name, kind)."""
    gmsh = project._gmsh
    if project.is_mesh_only:
        src = project._loaded_from
        if src is not None and Path(src).suffix.lower() in MESH_EXTENSIONS and Path(src).is_file():
            shutil.copyfile(src, folder / "geometry.msh")
        else:
            old = gmsh.option.getNumber("Mesh.SaveAll")
            gmsh.option.setNumber("Mesh.SaveAll", 1)
            try:
                gmsh.write(str(folder / "geometry.msh"))
            finally:
                gmsh.option.setNumber("Mesh.SaveAll", old)
        return "geometry.msh", "mesh"
    if project._stl_source is not None:
        shutil.copyfile(project._stl_source, folder / "geometry.stl")
        return "geometry.stl", "stl"
    if gmsh.model.occ.getEntities(project.model_dim):
        if project._base_geometry is not None:     # geometry before the split lines
            shutil.copyfile(project._base_geometry, folder / "geometry.brep")
        else:
            gmsh.write(str(folder / "geometry.brep"))
        return "geometry.brep", "brep"
    src = project._loaded_from                   # built-in kernel .geo: keep the script
    if src is not None and Path(src).suffix.lower() == ".geo" and Path(src).is_file():
        shutil.copyfile(src, folder / "geometry.geo")
        return "geometry.geo", "geo"
    raise ValueError("this model's geometry cannot be saved in a project (open it from a STEP file)")


def _anchored(item, snap) -> dict:
    d = asdict(item)
    if getattr(item, "location", None) is None and item.dim >= 0 and item.tags:
        d["anchors"] = [list(p) for p in _split.anchor_points(snap, item.dim, item.tags)]
    return d


# --------------------------------------------------------------------------- save
def save(project: Project, path: str | os.PathLike) -> Path:
    """Write ``project`` to a ``.feaproj`` file (the extension is added if missing)."""
    if not project.has_model:
        raise ValueError("there is no model to save")
    path = Path(path)
    if path.suffix.lower() != PROJECT_EXTENSION:
        path = path.with_name(path.name + PROJECT_EXTENSION)
    snap = project._current_snapshot()
    s = project.mesh_settings
    data = {
        "format": FORMAT,
        "version": VERSION,
        "name": project.name,
        "model_dim": project.model_dim,
        "source": str(project.source_path) if project.source_path else None,
        "units": units.system(),
        "material": _material_dict(project.material),
        "custom_materials": [_material_dict(m) for m in project.custom_materials],
        "thickness": project.thickness,
        "plane": project.plane,
        "mesh_settings": {"size": s.size, "order": s.order, "quads": s.quads},
        "gravity": {"on": project.gravity_on, "direction": project.gravity_direction,
                    "magnitude": project.gravity_magnitude},
        "delta_T": project.delta_T,
        "counter": dict(project._counter),
        "split_lines": [asdict(x) for x in project.split_lines],
        "fixtures": [_anchored(x, snap) for x in project.fixtures],
        "loads": [_anchored(x, snap) for x in project.loads],
        "mesh_controls": [_anchored(x, snap) for x in project.mesh_controls],
    }
    with tempfile.TemporaryDirectory(prefix="megn453-fea-save-") as tmp:
        member, kind = _geometry_file(project, Path(tmp))
        data["geometry"] = {"file": member, "kind": kind}
        if kind == "stl":
            data["geometry"]["stl_unit"] = project.stl_unit
        part = Path(tmp) / "out.feaproj"
        with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(data, indent=2))
            z.write(Path(tmp) / member, member)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(part), str(path))       # write the whole file, then put it in place
    project.project_path = path
    project.mark_saved()
    return path


# --------------------------------------------------------------------------- open
def load(project: Project, path: str | os.PathLike) -> None:
    """Replace ``project``'s model with the one saved in a ``.feaproj`` file."""
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as z:
            data = json.loads(z.read("project.json").decode("utf-8"))
            if data.get("format") != FORMAT:
                raise ValueError(f"{path.name} is not an FEA project file")
            if int(data.get("version", 0)) > VERSION:
                raise ValueError(f"{path.name} was saved by a newer version of the app")
            member = data["geometry"]["file"]
            folder = Path(tempfile.mkdtemp(prefix="megn453-fea-"))
            try:
                z.extract(member, folder)
            except Exception:
                shutil.rmtree(folder, ignore_errors=True)
                raise
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name} is not a readable FEA project file ({exc})") from exc

    geometry = folder / member
    source = Path(data["source"]) if data.get("source") else None
    try:
        project._load_file(geometry, display_name=data.get("name") or path.stem, source=source or path,
                           stl_unit=data["geometry"].get("stl_unit", "mm"))
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    project._tmpdir = str(folder)                # removed with the model (close / next model)
    if data["geometry"].get("kind") == "brep":
        project._base_geometry = geometry
    if geometry.suffix.lower() in STL_EXTENSIONS:
        project._stl_source = geometry

    notes = []
    project._restoring = True                   # one history entry for the whole file
    try:
        units.set_system(data.get("units", "SI"))
        names = {m.name for m in project.custom_materials}
        for d in data.get("custom_materials", []):
            m = _material(d)
            if m is not None and m.name not in names:
                project.custom_materials.append(m)
        project.material = _material(data.get("material"))
        project.thickness = float(data.get("thickness", 1.0))
        project.plane = data.get("plane", "stress")
        ms = data.get("mesh_settings", {})
        project.mesh_settings = MeshSettings(ms.get("size"), int(ms.get("order", 2)), bool(ms.get("quads", False)))
        g = data.get("gravity", {})
        project.gravity_on = bool(g.get("on", False))
        project.gravity_direction = _tuple(g.get("direction"))
        project.gravity_magnitude = float(g.get("magnitude", 9.80665))
        project.delta_T = float(data.get("delta_T", 0.0))
        project._counter.update({k: int(v) for k, v in data.get("counter", {}).items()})

        splits = [SplitLine(**{k: _tuple(v) for k, v in d.items()}) for d in data.get("split_lines", [])]
        if splits:
            project._rebuild_geometry(splits)
            if project.geometry_note:
                notes.append(project.geometry_note)
        snap = project._current_snapshot()

        def resolve(cls, d):
            d = {k: _tuple(v) for k, v in d.items()}
            anchors = d.pop("anchors", None)
            if d.get("location") is None and d.get("dim", -1) >= 0:
                tags = tuple(sorted(_split.entities_at(snap, d["dim"], anchors))) if anchors else ()
                if not tags:
                    existing = {t for _, t in project._gmsh.model.getEntities(d["dim"])}
                    tags = tuple(t for t in d.get("tags", ()) if t in existing)
                if not tags:
                    notes.append(f"{d['name']}: its {'faces' if d['dim'] == 2 else 'entities'} were not found")
                    return None
                d["tags"] = tags
            return cls(**d)

        project.fixtures = [x for x in (resolve(Fixture, d) for d in data.get("fixtures", [])) if x]
        project.loads = [x for x in (resolve(Load, d) for d in data.get("loads", [])) if x]
        project.mesh_controls = [x for x in (resolve(MeshControl, d) for d in data.get("mesh_controls", [])) if x]
    finally:
        project._restoring = False
    project.geometry_note = "; ".join(notes)
    project.project_path = path
    project._changed()
    project.reset_history()
    project.mark_saved()
