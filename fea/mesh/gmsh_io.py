"""Reading meshes through Gmsh and converting them to :class:`~fea.mesh.mesh.Mesh`.

Gmsh can read its own ``.msh`` format (2.2 and 4.1, ASCII or binary) and
several other mesh formats, and can mesh geometry files (``.geo``, STEP, IGES,
BREP). :func:`load_mesh` handles all of them; :func:`from_gmsh_model` converts
whatever mesh is in the current Gmsh model (for scripts that build geometry
with the Gmsh API).

Implementation notes (Gmsh 4.15 behaviour):

* Files are loaded with ``gmsh.clear()`` + ``gmsh.merge()``. ``gmsh.open()``
  is never used: after it fails once (missing file, ``.geo`` syntax error)
  every later ``gmsh.open()`` in the same session silently loads nothing.
* Element orientation is computed from node coordinates, never from Gmsh's
  Jacobians (those are measured against the surface normal and stay positive
  for clockwise ``.geo`` surfaces).
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .element_types import get_element_type
from .mesh import ElementBlock, Mesh, PhysicalGroup
from .session import GmshError, gmsh_session

__all__ = [
    "MESH_FILE_EXTENSIONS",
    "GEOMETRY_FILE_EXTENSIONS",
    "UNSUPPORTED_FILE_EXTENSIONS",
    "load_mesh",
    "mesh_geometry",
    "from_gmsh_model",
    "write_msh",
    "open_gui",
]

#: Mesh formats Gmsh can read.
MESH_FILE_EXTENSIONS = (".msh", ".unv", ".bdf", ".nas", ".vtk", ".mesh", ".med", ".stl")
#: Geometry formats Gmsh can read (they must be meshed).
GEOMETRY_FILE_EXTENSIONS = (".geo", ".step", ".stp", ".iges", ".igs", ".brep", ".xao")
#: Formats Gmsh can write but not read.
UNSUPPORTED_FILE_EXTENSIONS = {
    ".inp": "Abaqus .inp",
    ".key": "LS-DYNA .key",
    ".su2": "SU2 .su2",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _log_tail(gmsh, exc: BaseException | None = None, max_lines: int = 5) -> str:
    """Last Gmsh error/warning lines captured by the logger, formatted for a message.

    Lines that merely repeat the exception text are skipped.
    """
    try:
        lines = [str(s) for s in gmsh.logger.get()]
    except Exception:
        return ""
    text = str(exc) if exc is not None else ""
    keep = [
        s
        for s in lines
        if s.startswith(("Error", "Warning")) and not (text and s.split(":", 1)[-1].strip() in text)
    ][-max_lines:]
    if not keep:
        return ""
    return "\n  Gmsh log:\n" + "\n".join(f"    {s}" for s in keep)


def _require_initialized(gmsh, what: str) -> None:
    if not gmsh.isInitialized():
        raise GmshError(
            f"{what} needs an initialized Gmsh API; wrap the call in "
            "'with fea.mesh.gmsh_session() as gmsh: ...'"
        )


def _set_option(gmsh, name: str, value, saved: dict | None = None) -> None:
    """Set a Gmsh option by type, remembering its previous value in ``saved``."""
    is_str = isinstance(value, str)
    if not is_str and not isinstance(value, (bool, int, float, np.integer, np.floating)):
        raise ValueError(f"option {name!r}: value must be a number or a string, got {value!r}")
    try:
        if saved is not None and name not in saved:
            saved[name] = gmsh.option.getString(name) if is_str else gmsh.option.getNumber(name)
        if is_str:
            gmsh.option.setString(name, value)
        else:
            gmsh.option.setNumber(name, float(value))
    except Exception as exc:
        kind = "string" if is_str else "numeric"
        raise GmshError(
            f"cannot set Gmsh option {name!r} = {value!r} (unknown {kind} option?): {exc}"
        ) from None


def _restore_options(gmsh, saved: Mapping) -> None:
    if not gmsh.isInitialized():
        return
    for name, value in saved.items():
        try:
            if isinstance(value, str):
                gmsh.option.setString(name, value)
            else:
                gmsh.option.setNumber(name, value)
        except Exception:
            pass


#: CAD formats whose import goes through OpenCASCADE's unit conversion.
_OCC_UNIT_EXTENSIONS = (".step", ".stp", ".iges", ".igs")
_OCC_UNIT_OPTION = "Geometry.OCCTargetUnit"


def _is_mm_unit(unit: str) -> bool:
    """True if a ``Geometry.OCCTargetUnit`` value means OCC's default (millimetres)."""
    return unit.strip().upper() in ("", "MM")


def _reset_occ_unit(gmsh) -> None:
    """Put OpenCASCADE's process-global STEP/IGES unit back to millimetres.

    Gmsh passes ``Geometry.OCCTargetUnit`` to OpenCASCADE (``xstep.cascade.unit``)
    only when a CAD file is imported or exported, and only when the option is
    not empty. That OCC setting is global to the process and survives
    ``gmsh.finalize()``: after one import with ``"M"``, every later STEP import
    *and export* of the process works in metres, even with the option back at
    ``""`` (a factor-1000 error). Importing with ``"MM"`` resets it. An empty
    file is enough: Gmsh applies the unit before OCC fails to read the file.
    """
    import tempfile

    try:
        current = gmsh.model.getCurrent()
    except Exception:
        current = None
    previous = gmsh.option.getString(_OCC_UNIT_OPTION)
    fd, tmp = tempfile.mkstemp(suffix=".step", prefix="fea_unit_reset_")
    os.close(fd)
    try:
        gmsh.model.add("_fea_occ_unit_reset")
        gmsh.option.setString(_OCC_UNIT_OPTION, "MM")
        try:
            gmsh.model.occ.importShapes(tmp)
        except Exception:
            pass  # expected: the file is empty
        gmsh.model.remove()
        if current is not None:
            try:
                gmsh.model.setCurrent(current)
            except Exception:
                pass
    finally:
        gmsh.option.setString(_OCC_UNIT_OPTION, previous)
        try:
            os.remove(tmp)
        except OSError:
            pass


def _current_orders(gmsh) -> set[int]:
    orders = set()
    for t in gmsh.model.mesh.getElementTypes():
        et = get_element_type(int(t))
        if et.dim >= 1:
            orders.add(et.order)
    return orders


def _tag_lookup(sorted_tags: np.ndarray):
    """Return a vectorized function mapping Gmsh node tags to indices (or -1 if unknown)."""
    n = sorted_tags.size
    if n == 0:
        return lambda t: np.full(np.shape(t), -1, dtype=np.int64)
    max_tag = int(sorted_tags[-1])
    if sorted_tags[0] >= 0 and max_tag <= 4 * n + 1024:
        dense = np.full(max_tag + 1, -1, dtype=np.int64)
        dense[sorted_tags] = np.arange(n, dtype=np.int64)

        def lookup(t: np.ndarray) -> np.ndarray:
            t = np.asarray(t, dtype=np.int64)
            out = np.full(t.shape, -1, dtype=np.int64)
            inside = (t >= 0) & (t <= max_tag)
            out[inside] = dense[t[inside]]
            return out

        return lookup

    def lookup_sorted(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.int64)
        idx = np.searchsorted(sorted_tags, t)
        clipped = np.minimum(idx, n - 1)
        return np.where(sorted_tags[clipped] == t, clipped, -1).astype(np.int64)

    return lookup_sorted


# ---------------------------------------------------------------------------
# conversion of the current Gmsh model
# ---------------------------------------------------------------------------


def from_gmsh_model(
    *,
    fix_orientation: bool = True,
    prune_unused_nodes: bool = True,
    source: str | None = None,
) -> Mesh:
    """Convert the mesh of the current Gmsh model to a :class:`Mesh`.

    Use this after building geometry with ``gmsh.model.occ`` / ``gmsh.model.geo``
    and calling ``gmsh.model.mesh.generate()`` inside :func:`gmsh_session`.
    The Gmsh model is not modified.

    Parameters
    ----------
    fix_orientation : bool, optional
        Reverse inverted elements (see :meth:`Mesh.fix_orientation`).
    prune_unused_nodes : bool, optional
        Drop nodes not used by any element (e.g. geometry-only points).
    source : str, optional
        Stored as ``Mesh.source``.

    Returns
    -------
    Mesh

    Raises
    ------
    GmshError
        If Gmsh is not initialized or the model data is inconsistent.
    """
    import gmsh

    _require_initialized(gmsh, "from_gmsh_model()")

    # --- nodes, sorted by tag
    node_tags, coords, _ = gmsh.model.mesh.getNodes(returnParametricCoord=False)
    node_tags = np.asarray(node_tags, dtype=np.int64)
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    order = np.argsort(node_tags, kind="stable")
    node_tags = node_tags[order]
    coords = coords[order]
    if node_tags.size > 1 and not np.all(np.diff(node_tags) > 0):
        node_tags, first = np.unique(node_tags, return_index=True)
        coords = coords[first]
    lookup = _tag_lookup(node_tags)

    # --- elements, accumulated per type across entities
    acc: dict[int, tuple[list, list, list]] = {}
    for d, t in gmsh.model.getEntities():
        types, etags, ntags = gmsh.model.mesh.getElements(d, t)
        for typ, et, nt in zip(types, etags, ntags):
            typ = int(typ)
            if len(et) == 0:
                continue
            lists = acc.setdefault(typ, ([], [], []))
            lists[0].append(np.asarray(et, dtype=np.int64))
            lists[1].append(np.asarray(nt, dtype=np.int64))
            lists[2].append(np.full(len(et), t, dtype=np.int64))

    blocks = []
    for typ, (etag_list, ntag_list, ent_list) in acc.items():
        etype = get_element_type(typ)
        etags = np.concatenate(etag_list)
        ntags = np.concatenate(ntag_list)
        ents = np.concatenate(ent_list)
        if ntags.size != etags.size * etype.num_nodes:
            raise GmshError(
                f"inconsistent Gmsh data for {etype.name}: {etags.size} elements but "
                f"{ntags.size} node tags"
            )
        conn = lookup(ntags).reshape(-1, etype.num_nodes)
        if conn.size and conn.min() < 0:
            bad = np.unique(ntags[conn.ravel() < 0])[:10]
            raise GmshError(
                f"{etype.name} elements reference node tags that do not exist: "
                + ", ".join(str(int(b)) for b in bad)
            )
        srt = np.argsort(etags, kind="stable")
        blocks.append(ElementBlock(etype, conn[srt], etags[srt], ents[srt]))

    # --- physical groups
    groups = []
    for d, t in gmsh.model.getPhysicalGroups():
        try:
            name = gmsh.model.getPhysicalName(d, t).strip()  # MED pads names with blanks
        except Exception:
            name = ""
        try:
            ents = np.asarray(gmsh.model.getEntitiesForPhysicalGroup(d, t), dtype=np.int64)
        except Exception:
            ents = np.zeros(0, dtype=np.int64)
        try:
            gtags = np.asarray(gmsh.model.mesh.getNodesForPhysicalGroup(d, t)[0], dtype=np.int64)
            idx = lookup(gtags)
            idx = np.sort(idx[idx >= 0])
            if idx.size > 1:
                idx = idx[np.concatenate(([True], idx[1:] != idx[:-1]))]
        except Exception:
            idx = np.zeros(0, dtype=np.int64)
        groups.append(PhysicalGroup(int(d), int(t), name, ents, idx))

    mesh = Mesh(coords, node_tags, blocks, groups, source=source)
    if prune_unused_nodes:
        mesh.prune_unused_nodes()
    if fix_orientation:
        mesh.fix_orientation()
    return mesh


# ---------------------------------------------------------------------------
# file import
# ---------------------------------------------------------------------------


def load_mesh(
    path: str | os.PathLike,
    *,
    dim: int | None = None,
    order: int | None = None,
    mesh_size: float | None = None,
    options: Mapping[str, float | int | str] | None = None,
    generate: bool | None = None,
    fix_orientation: bool = True,
    prune_unused_nodes: bool = True,
    save_msh: str | os.PathLike | None = None,
    verbose: bool = False,
) -> Mesh:
    """Import a mesh through Gmsh (any format Gmsh can read).

    Mesh files (``.msh``, ``.unv``, ``.bdf``, ``.vtk``, ...) are read as they
    are; geometry files (``.geo``, ``.step``, ``.iges``, ``.brep``) are meshed.
    A ``.geo`` file that contains a ``Mesh N;`` command is meshed by Gmsh while
    it is read and is then treated like a mesh file.

    Parameters
    ----------
    path : str or os.PathLike
        File to import.
    dim : int, optional
        Dimension to mesh when generating (default: the model dimension).
    order : int, optional
        Element order; if it differs from the current order,
        ``gmsh.model.mesh.setOrder(order)`` is applied (also to imported
        meshes). For serendipity quad8/hex20 also pass
        ``options={"Mesh.SecondOrderIncomplete": 1}``.
    mesh_size : float, optional
        Maximum element size (``Mesh.MeshSizeMax``); only used when generating.
    options : mapping, optional
        Gmsh options, e.g. ``{"Mesh.Algorithm": 6, "Geometry.OCCTargetUnit": "M"}``.
        Numbers use ``gmsh.option.setNumber``, strings ``setString``. They are
        set before the file is read and again after it (so they take
        precedence over options set inside a ``.geo`` file), and restored to
        their previous values afterwards. For STEP/IGES files an empty
        ``Geometry.OCCTargetUnit`` is passed as ``"MM"`` (OCC's default), and
        OpenCASCADE's process-global unit is reset to mm after a non-mm import,
        so one call cannot change the units of later imports/exports.
    generate : bool or None, optional
        ``None`` (default): generate a mesh only if the file contains none.
        ``True``: always (re-)generate (an existing mesh is cleared first).
        ``False``: never generate; a file without a mesh raises ``ValueError``.
    fix_orientation : bool, optional
        Reverse inverted (clockwise / negative volume) elements. Default True.
    prune_unused_nodes : bool, optional
        Drop nodes not used by any element. Default True.
    save_msh : path, optional
        Also write the Gmsh mesh to this ``.msh`` file (MSH 4.1 ASCII).
    verbose : bool, optional
        Print Gmsh's log to the terminal.

    Returns
    -------
    Mesh

    Raises
    ------
    FileNotFoundError
        ``path`` does not exist.
    ValueError
        Unsupported format, no mesh and ``generate=False``, file contains
        neither mesh nor geometry, or no elements result.
    GmshError
        Gmsh failed (message includes the file and Gmsh's last error lines).

    Notes
    -----
    If a Gmsh session is already active it is reused and its current model
    is cleared (``gmsh.clear()``).
    """
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"mesh/geometry file not found: {p}")
    suffix = p.suffix.lower()
    if suffix in UNSUPPORTED_FILE_EXTENSIONS:
        raise ValueError(
            f"{p}: Gmsh cannot read {UNSUPPORTED_FILE_EXTENSIONS[suffix]} files (it can only write "
            "them). Export the mesh from your pre-processor as .msh, .unv, .bdf/.nas, .vtk, .med "
            "or .mesh, or export the geometry as STEP/IGES and mesh it with Gmsh."
        )
    if order is not None and (int(order) != order or order < 1):
        raise ValueError(f"order must be a positive integer, got {order!r}")
    if dim is not None and dim not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2 or 3, got {dim!r}")
    if mesh_size is not None and not mesh_size > 0:
        raise ValueError(f"mesh_size must be positive, got {mesh_size!r}")

    user_options = dict(options or {})
    if mesh_size is not None:
        user_options["Mesh.MeshSizeMax"] = float(mesh_size)

    with gmsh_session(verbose=verbose) as gmsh:
        saved: dict = {}
        occ_unit_used = ""
        gmsh.logger.start()
        try:
            try:
                for name, value in user_options.items():
                    _set_option(gmsh, name, value, saved)
                if suffix in _OCC_UNIT_EXTENSIONS:
                    # Make the unit explicit so the result never depends on what an
                    # earlier import left in OpenCASCADE's global state ("" == "MM").
                    occ_unit_used = gmsh.option.getString(_OCC_UNIT_OPTION)
                    if _is_mm_unit(occ_unit_used):
                        _set_option(gmsh, _OCC_UNIT_OPTION, "MM", saved)
                gmsh.clear()
                gmsh.merge(str(p))
                after_merge = gmsh.option.getString(_OCC_UNIT_OPTION)
                if not _is_mm_unit(after_merge):  # e.g. set inside a .geo that merges a STEP
                    occ_unit_used = after_merge
                for name, value in user_options.items():
                    _set_option(gmsh, name, value)

                has_mesh = len(gmsh.model.mesh.getElementTypes()) > 0
                do_generate = (not has_mesh) if generate is None else bool(generate)
                if not do_generate and not has_mesh:
                    raise ValueError(
                        f"{p}: the file contains no mesh and generate=False "
                        "(use generate=True or mesh_geometry() to mesh geometry)"
                    )
                if do_generate:
                    if has_mesh:
                        gmsh.model.mesh.clear()
                    if not gmsh.model.getEntities():
                        raise ValueError(f"{p}: file contains neither a mesh nor geometry")
                    gdim = int(dim) if dim is not None else int(gmsh.model.getDimension())
                    gmsh.model.mesh.generate(gdim)
                elif mesh_size is not None:
                    warnings.warn(
                        f"{p.name}: mesh_size is ignored because the file already contains a "
                        "mesh (pass generate=True to re-mesh)",
                        stacklevel=2,
                    )

                if order is not None and _current_orders(gmsh) != {int(order)}:
                    gmsh.model.mesh.setOrder(int(order))

                if save_msh is not None:
                    write_msh(save_msh)

                mesh = from_gmsh_model(
                    fix_orientation=fix_orientation,
                    prune_unused_nodes=prune_unused_nodes,
                    source=str(p),
                )
            except (ValueError, KeyError, FileNotFoundError, TypeError):
                raise
            except GmshError as exc:
                raise GmshError(f"{p}: {exc}{_log_tail(gmsh, exc)}") from exc
            except Exception as exc:  # Gmsh raises plain Exception
                raise GmshError(f"{p}: {exc}{_log_tail(gmsh, exc)}") from exc
        finally:
            _restore_options(gmsh, saved)
            if not _is_mm_unit(occ_unit_used) and gmsh.isInitialized():
                # OCC's unit is process-global (see _reset_occ_unit); undo it unless the
                # caller's own session still asks for that unit.
                try:
                    if _is_mm_unit(gmsh.option.getString(_OCC_UNIT_OPTION)):
                        _reset_occ_unit(gmsh)
                except Exception:
                    pass
            try:
                gmsh.logger.stop()
            except Exception:
                pass

    if not mesh.blocks or sum(len(b) for b in mesh.blocks) == 0:
        raise ValueError(f"{p}: no elements after import/meshing")
    return mesh


def mesh_geometry(path: str | os.PathLike, **kwargs) -> Mesh:
    """Mesh a geometry file (always generates): ``load_mesh(path, generate=True, **kwargs)``."""
    return load_mesh(path, generate=True, **kwargs)


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------


def write_msh(
    path: str | os.PathLike,
    *,
    version: float = 4.1,
    binary: bool = False,
    save_all: bool | None = None,
) -> Path:
    """Write the mesh of the current Gmsh model to a ``.msh`` file.

    Requires an initialized Gmsh session (e.g. inside :func:`gmsh_session`).

    Parameters
    ----------
    path : str or os.PathLike
        Output file; must end in ``.msh``. Parent directories are created.
    version : float, optional
        MSH format version, 4.1 (default) or 2.2.
    binary : bool, optional
        Binary instead of ASCII.
    save_all : bool or None, optional
        ``Mesh.SaveAll``; ``None`` keeps Gmsh's setting (default 0: when
        physical groups exist only elements in physical groups are saved).

    Returns
    -------
    pathlib.Path
        The resolved output path.
    """
    import gmsh

    _require_initialized(gmsh, "write_msh()")
    p = Path(path).expanduser().resolve()
    if p.suffix.lower() != ".msh":
        raise ValueError(f"write_msh() writes .msh files; got {p.name!r}")
    p.parent.mkdir(parents=True, exist_ok=True)
    saved: dict = {}
    try:
        _set_option(gmsh, "Mesh.MshFileVersion", float(version), saved)
        _set_option(gmsh, "Mesh.Binary", int(bool(binary)), saved)
        if save_all is not None:
            _set_option(gmsh, "Mesh.SaveAll", int(bool(save_all)), saved)
        try:
            gmsh.write(str(p))
        except Exception as exc:
            raise GmshError(f"{p}: writing failed: {exc}") from exc
    finally:
        _restore_options(gmsh, saved)
    return p


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

_GUI_CODE = "import sys, gmsh; gmsh.initialize(sys.argv, run=True); gmsh.finalize()"


def open_gui(path: str | os.PathLike | None = None, *, wait: bool = True):
    """Open the Gmsh graphical interface (FLTK) to create or inspect geometry and meshes.

    The GUI runs in a separate Python process using the current interpreter
    (equivalent to the ``gmsh`` script installed with the pip package).

    Parameters
    ----------
    path : str or os.PathLike, optional
        File to open (``.geo``, ``.msh``, ``.step``, ...).
    wait : bool, optional
        True: block until the GUI is closed and return its exit code.
        False: return the :class:`subprocess.Popen` immediately.

    Raises
    ------
    FileNotFoundError
        If ``path`` is given but does not exist.
    """
    cmd = [sys.executable, "-c", _GUI_CODE]
    if path is not None:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"file not found: {p}")
        cmd.append(str(p))
    if wait:
        return subprocess.run(cmd).returncode
    return subprocess.Popen(cmd)
