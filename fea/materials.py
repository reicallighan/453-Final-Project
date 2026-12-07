"""Linear-elastic material library.

Units
-----
All moduli and strengths are stored in **MPa (= N/mm^2)**. That is the
consistent unit system for meshes drawn in millimetres with forces in newtons
(the example geometries use mm). Use :meth:`Material.in_units` to get the
values in Pa, kPa, GPa, psi or ksi.

Shear modulus
-------------
For an isotropic linear-elastic material only two constants are independent:
``G = E / (2 (1 + nu))``. The library computes G that way so the solver sees
consistent values; handbook (measured) shear moduli are typically within a few
percent of it. If you pass your own ``G`` that disagrees by more than 2 %, a
warning is issued (the solver will use E and nu).

Values are typical room-temperature properties (MatWeb / ASM handbook data).
Yield strength is the 0.2 % offset tensile yield for the listed condition.
They are suitable for coursework; check a certified source before any real design.

Examples
--------
>>> from fea.materials import get_material, Material
>>> steel = get_material("A36")
>>> steel.E, steel.nu, steel.yield_strength
(200000.0, 0.26, 250.0)
>>> custom = Material("My alloy", E=150e3, nu=0.3, yield_strength=420)
>>> round(custom.G, 1)
57692.3
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

__all__ = [
    "Material",
    "MATERIAL_LIBRARY",
    "MATERIAL_CATEGORIES",
    "STRESS_UNITS",
    "get_material",
    "list_materials",
    "material_table",
]

#: Multiply a value in MPa by this factor to get the named unit.
STRESS_UNITS: dict[str, float] = {
    "Pa": 1e6,
    "kPa": 1e3,
    "MPa": 1.0,
    "GPa": 1e-3,
    "psi": 145.037738,
    "ksi": 0.145037738,
}

_G_TOLERANCE = 0.02  # relative mismatch allowed between a given G and E / (2 (1 + nu))


@dataclass(frozen=True)
class Material:
    """An isotropic, linear-elastic material.

    Parameters
    ----------
    name : str
        Display name, e.g. ``"Aluminum 6061-T6"``.
    E : float
        Young's (elastic) modulus, MPa.
    nu : float
        Poisson's ratio, ``-1 < nu < 0.5``.
    yield_strength : float
        Tensile yield strength (0.2 % offset), MPa.
    G : float, optional
        Shear modulus, MPa. Computed as ``E / (2 (1 + nu))`` when omitted.
    description : str, optional
        Condition / notes, e.g. ``"annealed"``.
    density : float, optional
        Mass density in kg/m^3 (only needed for gravity loads).
    alpha : float, optional
        Coefficient of thermal expansion, 1/K (only needed for a temperature change).
    """

    name: str
    E: float
    nu: float
    yield_strength: float
    G: float | None = None
    description: str = ""
    density: float | None = None
    alpha: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not str(self.name).strip():
            raise ValueError("material name must not be empty")
        for field_name in ("E", "yield_strength"):
            value = getattr(self, field_name)
            if not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{self.name}: {field_name} must be a positive number (MPa), got {value!r}")
        if not isinstance(self.nu, (int, float)) or not -1.0 < self.nu < 0.5:
            raise ValueError(f"{self.name}: Poisson's ratio must satisfy -1 < nu < 0.5, got {self.nu!r}")

        object.__setattr__(self, "E", float(self.E))
        object.__setattr__(self, "nu", float(self.nu))
        object.__setattr__(self, "yield_strength", float(self.yield_strength))
        if self.density is not None:
            if not isinstance(self.density, (int, float)) or not self.density > 0:
                raise ValueError(f"{self.name}: density must be a positive number (kg/m^3), got {self.density!r}")
            object.__setattr__(self, "density", float(self.density))
        if self.alpha is not None:
            if not isinstance(self.alpha, (int, float)) or not 0 < self.alpha < 1e-3:
                raise ValueError(f"{self.name}: thermal expansion must be a positive number in 1/K "
                                 f"(e.g. 1.2e-5 for steel), got {self.alpha!r}")
            object.__setattr__(self, "alpha", float(self.alpha))

        g_isotropic = self.E / (2.0 * (1.0 + self.nu))
        if self.G is None:
            object.__setattr__(self, "G", g_isotropic)
        else:
            if not isinstance(self.G, (int, float)) or not self.G > 0:
                raise ValueError(f"{self.name}: G must be a positive number (MPa), got {self.G!r}")
            object.__setattr__(self, "G", float(self.G))
            mismatch = abs(self.G - g_isotropic) / g_isotropic
            if mismatch > _G_TOLERANCE:
                warnings.warn(
                    f"{self.name}: G = {self.G:g} MPa differs by {mismatch:.1%} from the isotropic value "
                    f"E/(2(1+nu)) = {g_isotropic:g} MPa; the solver uses E and nu.",
                    stacklevel=3,
                )

    @property
    def bulk_modulus(self) -> float:
        """Bulk modulus ``K = E / (3 (1 - 2 nu))``, MPa."""
        return self.E / (3.0 * (1.0 - 2.0 * self.nu))

    @property
    def lame_lambda(self) -> float:
        """First Lamé parameter ``lambda = E nu / ((1 + nu)(1 - 2 nu))``, MPa."""
        return self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

    def weight_density(self, g: float = 9.80665) -> float:
        """Weight per volume rho*g in N/mm^3 (density kg/m^3 * g m/s^2 * 1e-9)."""
        if self.density is None:
            raise ValueError(f"{self.name}: no density given, so gravity cannot be applied")
        return self.density * g * 1e-9

    def in_units(self, unit: str = "MPa") -> dict[str, float]:
        """Return ``E``, ``G`` and ``yield_strength`` converted to ``unit`` (plus ``nu``).

        ``unit`` is one of ``Pa, kPa, MPa, GPa, psi, ksi`` (case-insensitive).
        """
        factor = _unit_factor(unit)
        return {
            "E": self.E * factor,
            "nu": self.nu,
            "G": self.G * factor,
            "yield_strength": self.yield_strength * factor,
        }


def _unit_factor(unit: str) -> float:
    for key, factor in STRESS_UNITS.items():
        if key.lower() == str(unit).strip().lower():
            return factor
    raise ValueError(f"unknown stress unit {unit!r}; use one of {', '.join(STRESS_UNITS)}")


#: Short forms accepted by get_material() for whole words of the query.
_ABBREVIATIONS = {"al": "aluminum", "aluminium": "aluminum", "ss": "stainless", "ti": "titanium",
                  "cu": "copper"}


def _key(text: str) -> str:
    """Normalize a name for lookup: lowercase, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


# Typical room-temperature properties, MPa. G is derived from E and nu. Thermal expansion is the
# mean coefficient near room temperature (20-100 C), 1/K.
_LIBRARY_DATA = [
    # name,                          E (MPa),  nu,    Sy (MPa), condition,           density (kg/m^3), alpha (1/K)
    ("Structural Steel ASTM A36",     200_000, 0.26,  250, "hot rolled plate/shapes", 7850, 11.7e-6),
    ("Steel AISI 1018",               205_000, 0.29,  370, "cold drawn",              7870, 12.0e-6),
    ("Steel AISI 4140",               205_000, 0.29,  417, "annealed",                7850, 12.3e-6),
    ("Stainless Steel 304",           193_000, 0.29,  215, "annealed",                8000, 17.3e-6),
    ("Aluminum 6061-T6",               68_900, 0.33,  276, "T6 temper",               2700, 23.6e-6),
    ("Aluminum 6063-T6",               68_900, 0.33,  214, "T6 temper (extrusions)",  2700, 23.4e-6),
    ("Aluminum 7075-T6",               71_700, 0.33,  503, "T6 temper",               2810, 23.6e-6),
    ("Aluminum 2024-T3",               73_100, 0.33,  345, "T3 temper",               2780, 23.2e-6),
    ("Titanium Ti-6Al-4V",            113_800, 0.342, 880, "Grade 5, annealed",       4430,  8.6e-6),
    ("Copper C11000",                 115_000, 0.31,   69, "annealed",                8890, 17.0e-6),
    ("Brass C26000",                  110_000, 0.375,  75, "cartridge brass, annealed", 8530, 19.9e-6),
]

#: The built-in materials, keyed by display name.
MATERIAL_LIBRARY: dict[str, Material] = {
    name: Material(name, E=E, nu=nu, yield_strength=sy, description=cond, density=rho, alpha=a)
    for name, E, nu, sy, cond, rho, a in _LIBRARY_DATA
}


#: The category of each built-in material, named as in SolidWorks' material library.
MATERIAL_CATEGORIES: dict[str, str] = {
    name: ("Aluminium Alloys" if name.startswith("Aluminum") else
           "Titanium Alloys" if name.startswith("Titanium") else
           "Copper Alloys" if name.startswith(("Copper", "Brass")) else "Steel")
    for name in MATERIAL_LIBRARY
}


def list_materials() -> list[str]:
    """Names of the built-in materials."""
    return list(MATERIAL_LIBRARY)


def get_material(name: str) -> Material:
    """Look up a built-in material by name.

    Matching ignores case, spaces and punctuation. Every word of ``name`` must
    appear in exactly one material's name, and the abbreviations Al, SS, Ti and Cu
    are expanded: ``"6061"``, ``"al 6061-t6"``, ``"A36"``, ``"ss 304"`` and
    ``"ti6al4v"`` all work.

    Raises
    ------
    KeyError
        No material matches (the message lists the available names).
    ValueError
        The fragment matches more than one material.
    """
    if isinstance(name, Material):
        return name
    key = _key(name)
    if not key:
        raise KeyError(f"empty material name; available: {', '.join(MATERIAL_LIBRARY)}")
    exact = [m for n, m in MATERIAL_LIBRARY.items() if _key(n) == key]
    if exact:
        return exact[0]
    words = [_ABBREVIATIONS.get(w, w) for w in re.findall(r"[a-z0-9]+", str(name).lower())]
    partial = [m for n, m in MATERIAL_LIBRARY.items() if all(w in _key(n) for w in words)]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise ValueError(
            f"material name {name!r} is ambiguous; it matches: {', '.join(m.name for m in partial)}"
        )
    raise KeyError(f"unknown material {name!r}; available: {', '.join(MATERIAL_LIBRARY)}")


def material_table(unit: str = "MPa", materials: list[Material] | None = None) -> str:
    """Plain-text table of materials (default: the whole library) in ``unit``."""
    mats = list(MATERIAL_LIBRARY.values()) if materials is None else list(materials)
    factor = _unit_factor(unit)
    unit_label = next(k for k in STRESS_UNITS if STRESS_UNITS[k] == factor)

    def fmt(value_mpa: float) -> str:
        v = value_mpa * factor
        if abs(v) >= 1e9:
            return f"{v:.4g}"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.4g}"

    header = ("Material", f"E ({unit_label})", "nu", f"G ({unit_label})", f"Yield ({unit_label})",
              "Density (kg/m^3)", "Condition")
    rows = [(m.name, fmt(m.E), f"{m.nu:g}", fmt(m.G), fmt(m.yield_strength),
             f"{m.density:,.0f}" if m.density else "-", m.description) for m in mats]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    numeric = {1, 2, 3, 4, 5}

    def line(cells) -> str:
        return "  ".join(c.rjust(w) if i in numeric else c.ljust(w) for i, (c, w) in enumerate(zip(cells, widths))).rstrip()

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([line(header), rule, *(line(r) for r in rows)])
