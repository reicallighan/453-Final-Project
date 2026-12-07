"""Read SolidWorks material libraries (``.sldmat``), to use the same materials as SolidWorks.

A ``.sldmat`` file is XML (UTF-16) with classifications (Steel, Aluminium Alloys, ...) holding
materials; their physical properties are in SI units (Pa, kg/m^3, 1/K)::

    <classification name="Aluminium Alloys">
      <material name="6063-T6">
        <physicalproperties>
          <EX value="69000000000"/> <NUXY value="0.33"/> <SIGYLD value="215000000"/> ...

Nothing from SolidWorks is copied into this program: the libraries that come with SolidWorks
are read from its installation on this PC (SOLIDWORKS Materials, SolidWorks DIN Materials, ...;
custom material libraries are not read). Without SolidWorks the list is empty and only the
built-in materials are offered.

* :func:`read_sldmat` - the materials of one file, as :class:`LibraryMaterial` entries.
* :func:`solidworks_material_files` - the library files installed with SolidWorks.
* :func:`solidworks_materials` - all of them (cached).

Set the environment variable ``FEA_SOLIDWORKS_MATERIALS`` to a list of folders (separated by
``;``) to read those instead, or to an empty string to read none.
"""

from __future__ import annotations

import glob
import math
import os
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .materials import Material

__all__ = ["LibraryMaterial", "read_sldmat", "solidworks_material_files", "solidworks_materials"]

ENV_VAR = "FEA_SOLIDWORKS_MATERIALS"


@dataclass(frozen=True)
class LibraryMaterial:
    """One material of a library: usable (``material``) or not (``problem`` says why)."""

    library: str
    category: str
    name: str
    material: Material | None
    problem: str = ""                        # e.g. "no elastic modulus"
    note: str = ""                           # e.g. "no yield strength: tensile strength used"
    tensile_strength: float | None = None    # MPa, shown only


def _value(props, tag: str) -> float | None:
    """A property value, rounded to 6 significant digits (SolidWorks stores values converted
    from psi with noise: 275000000.856262 Pa is 275 MPa)."""
    el = props.find(tag) if props is not None else None
    if el is None or el.get("value") in (None, ""):
        return None
    try:
        return float(f"{float(el.get('value')):.6g}")
    except ValueError:
        return None


def library_title(stem: str) -> str:
    """'solidworks materials' -> 'SOLIDWORKS Materials' (as SolidWorks shows it)."""
    return " ".join(w.upper() if w.lower() == "solidworks" else (w if w.isupper() else w[:1].upper() + w[1:])
                    for w in stem.split())


def _entry(library: str, category: str, el) -> LibraryMaterial:
    name = el.get("name") or "(unnamed)"
    props = el.find("physicalproperties")
    E, nu = _value(props, "EX"), _value(props, "NUXY")
    sy, st = _value(props, "SIGYLD"), _value(props, "SIGXT")
    rho, alpha = _value(props, "DENS"), _value(props, "ALPX")
    tensile = st / 1e6 if st and math.isfinite(st) and st > 0 else None
    problems = []
    if E is None or not math.isfinite(E) or E <= 0:
        problems.append("no elastic modulus")
    if nu is None:
        problems.append("no Poisson's ratio")
    elif not -1.0 < nu < 0.5:
        problems.append(f"Poisson's ratio {nu:g} (must be below 0.5)")
    note = ""
    strength = sy / 1e6 if sy and math.isfinite(sy) and sy > 0 else None
    if strength is None and tensile:
        strength = tensile                     # brittle materials: SolidWorks gives no yield
        note = "no yield strength: the tensile strength is used for the factor of safety"
    if strength is None:
        problems.append("no yield or tensile strength")
    if problems:
        return LibraryMaterial(library, category, name, None, ", ".join(problems), note, tensile)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mat = Material(name, E=E / 1e6, nu=nu, yield_strength=strength,
                           description=f"{library} / {category}" + (f"; {note}" if note else ""),
                           density=rho if rho and math.isfinite(rho) and rho > 0 else None,
                           alpha=alpha if alpha and 0 < alpha < 1e-3 else None)
    except (ValueError, TypeError) as exc:       # any other bad value: list it greyed, keep the rest
        return LibraryMaterial(library, category, name, None, str(exc), note, tensile)
    return LibraryMaterial(library, category, name, mat, "", note, tensile)


def read_sldmat(path, library: str | None = None) -> list[LibraryMaterial]:
    """Every material in a ``.sldmat`` file, in file order (``library`` defaults to its name)."""
    path = Path(path)
    library = library or library_title(path.stem)
    root = ET.parse(path).getroot()
    out = []
    for cls in root.iter():
        if cls.tag.split("}")[-1] != "classification":
            continue
        category = cls.get("name") or "Other"
        for el in cls:
            if el.tag.split("}")[-1] == "material":
                out.append(_entry(library, category, el))
    return out


# --------------------------------------------------------------------------- where the files are
def _install_folders() -> list[Path]:
    """The ``sldmaterials`` folder of the SolidWorks installation (English first)."""
    roots = [os.environ.get("ProgramW6432", r"C:\Program Files"), os.environ.get("ProgramFiles", "")]
    found = []
    for root in dict.fromkeys(r for r in roots if r):
        for pattern in ("SOLIDWORKS Corp/SOLIDWORKS/lang/english/sldmaterials",
                        "SOLIDWORKS Corp/SOLIDWORKS*/lang/english/sldmaterials",
                        "SOLIDWORKS Corp/SOLIDWORKS*/lang/*/sldmaterials"):
            # newest version first (SOLIDWORKS 2026 before 2024)
            found += sorted((Path(p) for p in glob.glob(str(Path(root) / pattern))), reverse=True)
        if found:
            break
    return found[:1]


def solidworks_material_files() -> list[tuple[str, Path]]:
    """(library name, file) of the material libraries installed with SolidWorks (not custom
    libraries). The same name twice gets its folder added."""
    env = os.environ.get(ENV_VAR)
    folders = [Path(p.strip()) for p in env.split(";") if p.strip()] if env is not None else _install_folders()
    files, seen = [], set()
    for folder in folders:
        if not folder.is_dir():
            continue
        for f in sorted(folder.glob("*.sldmat"), key=lambda p: p.name.lower()):
            key = os.path.normcase(str(f.resolve()))
            if key not in seen:
                seen.add(key)
                files.append(f)
    names = [library_title(f.stem) for f in files]
    return [(n if names.count(n) == 1 else f"{n} ({f.parent.parent.name or f.parent.name})", f)
            for n, f in zip(names, files)]


@lru_cache(maxsize=8)
def _read_cached(path: str, mtime: float, library: str) -> tuple[LibraryMaterial, ...]:
    return tuple(read_sldmat(path, library))


def solidworks_materials() -> list[LibraryMaterial]:
    """Every material of every SolidWorks library (empty without SolidWorks). Files that cannot
    be read are skipped."""
    out: list[LibraryMaterial] = []
    for library, path in solidworks_material_files():
        try:
            out += _read_cached(str(path), path.stat().st_mtime, library)
        except (OSError, ET.ParseError, ValueError):
            continue                               # an unreadable file: the other libraries still show
    return out
