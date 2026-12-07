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
points again.

Optionally (``include_results``) the archive also holds ``mesh.npz``: the analysis mesh, node by
node and element by element for each face / edge / point, and a flag that the model was
solved. Opening puts the mesh back on the entities its nodes lie on (found by position, like
the anchors) and solves it again, which gives the same numbers as before (same mesh, same
loads). Without it, mesh and solve again after opening.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..materials import Material
from . import split_lines as _split
from . import units
from .project import (MESH_EXTENSIONS, PROJECT_EXTENSION, STL_EXTENSIONS, Fixture, Load,
                      MaterialAssignment, MeshControl, MeshSettings, Project)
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


# --------------------------------------------------------------------------- mesh
def _mesh_arrays(project: Project) -> dict[str, np.ndarray]:
    """The analysis mesh, per entity: node tags / coordinates and elements (for ``mesh.npz``)."""
    gmsh = project._gmsh
    out: dict[str, np.ndarray] = {}
    ents = []
    for dim in range(project.model_dim + 1):
        for _, tag in gmsh.model.getEntities(dim):
            ntags, xyz, _ = gmsh.model.mesh.getNodes(dim, tag, includeBoundary=False)
            types, etags, enodes = gmsh.model.mesh.getElements(dim, tag)
            if not len(ntags) and not len(types):
                continue
            i = len(ents)
            ents.append((dim, tag))
            out[f"n{i}"] = np.asarray(ntags, dtype=np.int64)
            out[f"x{i}"] = np.asarray(xyz, dtype=float).reshape(-1, 3)
            out[f"t{i}"] = np.asarray(types, dtype=np.int64)
            for j, (et, en) in enumerate(zip(etags, enodes)):
                out[f"e{i}_{j}"] = np.asarray(et, dtype=np.int64)
                out[f"c{i}_{j}"] = np.asarray(en, dtype=np.int64)
    out["entities"] = np.asarray(ents, dtype=np.int64).reshape(-1, 2)
    return out


def _samples(arrays, i: int, lookup) -> np.ndarray:
    """Points on saved entity ``i``: its own nodes, or the centres of its elements."""
    x = arrays[f"x{i}"]
    if len(x):
        return x[:: max(1, len(x) // 16)][:16]
    pts = []
    gmsh_nodes, coords = lookup
    for j in range(len(arrays[f"t{i}"])):
        conn = arrays[f"c{i}_{j}"]
        n = len(arrays[f"e{i}_{j}"])
        c = coords[np.searchsorted(gmsh_nodes, conn)].reshape(n, -1, 3).mean(axis=1)
        pts.append(c)
    return np.concatenate(pts)[:16] if pts else np.zeros((0, 3))


def _restore_mesh(project: Project, arrays) -> str:
    """Put a saved mesh back on the model's entities; returns "" or why it could not."""
    gmsh = project._gmsh
    ents = [tuple(int(v) for v in e) for e in arrays["entities"]]
    all_tags = np.concatenate([arrays[f"n{i}"] for i in range(len(ents))])
    all_xyz = np.concatenate([arrays[f"x{i}"] for i in range(len(ents))])
    order = np.argsort(all_tags)
    lookup = (all_tags[order], all_xyz[order])
    snap = project._current_snapshot()
    target: dict[int, int] = {}
    for dim in range(project.model_dim + 1):
        idx = [i for i, e in enumerate(ents) if e[0] == dim]
        current = [t for _, t in gmsh.model.getEntities(dim)]
        if dim < project.model_dim:
            samples = [_samples(arrays, i, lookup) for i in idx]
            sample_tags = np.concatenate([np.full(len(p), i) for i, p in zip(idx, samples)]) if idx else []
            pts = np.concatenate(samples) if idx else np.zeros((0, 3))
            target.update(_split._vote(pts, np.asarray(sample_tags), snap, dim))
        else:                                    # the solid / plate: by bounding box
            for i in idx:
                lo = arrays[f"x{i}"].min(axis=0) if len(arrays[f"x{i}"]) else None
                if len(current) == 1:
                    target[i] = current[0]
                elif lo is not None:
                    hi = arrays[f"x{i}"].max(axis=0)
                    gaps = []
                    for t in current:
                        b = np.asarray(gmsh.model.getBoundingBox(dim, t))
                        gaps.append(np.abs(b[:3] - lo).sum() + np.abs(b[3:] - hi).sum())
                    target[i] = current[int(np.argmin(gaps))]
        missing = [i for i in idx if i not in target]
        hits = [target[i] for i in idx if i in target]
        if missing or len(set(hits)) != len(hits):
            return "the saved mesh did not fit the geometry: mesh and solve again"
    gmsh.model.mesh.clear()
    for i, (dim, _) in enumerate(ents):
        if len(arrays[f"n{i}"]):
            gmsh.model.mesh.addNodes(dim, target[i], arrays[f"n{i}"], arrays[f"x{i}"].ravel())
    for i, (dim, _) in enumerate(ents):
        for j, et in enumerate(arrays[f"t{i}"]):
            gmsh.model.mesh.addElementsByType(target[i], int(et), arrays[f"e{i}_{j}"], arrays[f"c{i}_{j}"])
    return ""


def _convergence_dict(study) -> dict | None:
    if study is None:
        return None
    try:
        return asdict(study)
    except TypeError:
        return None


def _convergence(d):
    if not d:
        return None
    from ..adaptivity import ConvergenceStep, ConvergenceStudy

    d = dict(d)
    d["steps"] = [ConvergenceStep(**s) for s in d.get("steps", [])]
    return ConvergenceStudy(**d)


# --------------------------------------------------------------------------- save
def save(project: Project, path: str | os.PathLike, *, include_results: bool = False) -> Path:
    """Write ``project`` to a ``.feaproj`` file (the extension is added if missing).

    ``include_results``: also store the current mesh (and that the model was solved), so opening
    the file gives the same mesh and results without meshing and solving by hand.
    """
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
        "material_assignments": [{"name": x.name, "dim": x.dim, "tags": list(x.tags),
                                  "material": _material_dict(x.material),
                                  "centers": [list(c) for c in x.centers],
                                  "boxes": [list(b) for b in x.boxes]}
                                 for x in project.material_assignments],
    }
    with tempfile.TemporaryDirectory(prefix="megn453-fea-save-") as tmp:
        member, kind = _geometry_file(project, Path(tmp))
        data["geometry"] = {"file": member, "kind": kind}
        if kind == "stl":
            data["geometry"]["stl_unit"] = project.stl_unit
        mesh = None
        if include_results and project.mesh is not None and project.mesh_is_current:
            buf = io.BytesIO()
            if project.is_mesh_only:              # the mesh is the stored file: just mesh it again
                data["mesh"] = {"file": None}
            else:
                np.savez_compressed(buf, **_mesh_arrays(project))
                mesh = buf.getvalue()
                data["mesh"] = {"file": "mesh.npz"}
            data["mesh"].update(note=project.mesh_note, repair_note=project.mesh_repair_note,
                                solved=project.result_is_current,
                                convergence=_convergence_dict(project.convergence)
                                if project.result_is_current else None)
        part = Path(tmp) / "out.feaproj"
        with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(data, indent=2))
            z.write(Path(tmp) / member, member)
            if mesh is not None:
                z.writestr("mesh.npz", mesh)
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
            saved_mesh = data.get("mesh") or None
            mesh_bytes = z.read(saved_mesh["file"]) if saved_mesh and saved_mesh.get("file") else None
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
        assignments = []
        for d in data.get("material_assignments", []):
            m = _material(d.get("material"))
            if m is None:
                continue
            assignments.append(MaterialAssignment(d["name"], int(d["dim"]), tuple(int(t) for t in d["tags"]), m,
                                                  tuple(tuple(float(v) for v in c) for c in d.get("centers", [])),
                                                  tuple(tuple(float(v) for v in b) for b in d.get("boxes", []))))
        project.material_assignments, lost = project._refind_assignments(assignments)
        notes.extend(f"{name}: its bodies were not found" for name in lost)
    finally:
        project._restoring = False
    project.project_path = path
    project._changed()
    if saved_mesh:
        notes.extend(_load_results(project, saved_mesh, mesh_bytes))
    project.geometry_note = "; ".join(notes)
    project.reset_history()
    project.mark_saved()


def _load_results(project: Project, saved: dict, mesh_bytes: bytes | None) -> list[str]:
    """Restore the saved mesh and solve again; returns notes about what could not be done."""
    try:
        if mesh_bytes is None:
            project.generate_mesh()               # a .msh model: its mesh is the geometry file
        else:
            with np.load(io.BytesIO(mesh_bytes)) as arrays:
                why = _restore_mesh(project, {k: arrays[k] for k in arrays.files})
            if why:
                project._ensure_preview()
                return [why]
            project._preview = False
            project._sync_groups()
            from ..mesh.gmsh_io import from_gmsh_model

            project.mesh = from_gmsh_model()
            project.mesh_is_current = True
        project.mesh_note = saved.get("note", "") or ""
        project.mesh_repair_note = saved.get("repair_note", "") or ""
    except Exception as exc:                       # an unreadable mesh must not stop the opening
        project.mesh, project.mesh_is_current = None, False
        try:
            project._gmsh.model.mesh.clear()
            project._ensure_preview()
        except Exception:
            pass
        return [f"the saved mesh could not be restored ({exc}): mesh and solve again"]
    if saved.get("solved"):
        try:
            project.solve()
            project.convergence = _convergence(saved.get("convergence"))
        except Exception as exc:
            return [f"solving the saved mesh failed ({exc})"]
    return []
