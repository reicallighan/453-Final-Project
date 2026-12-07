"""Display units for the GUI: SI (mm, N, MPa) or US customary (in, lbf, psi).

The model and the solver always work in mm, N and MPa. Only what the user sees and types
is converted: dialogs read values in the display units and hand mm / N / MPa to the
project; labels, the sidebar, results and reports show values in the display units.

>>> set_system("US")
>>> round(to_display(25.4, "length"), 6)
1.0
>>> fmt(1000.0, "force")
'224.8 lbf'
>>> set_system("SI")
"""

from __future__ import annotations

__all__ = ["SYSTEMS", "QUANTITIES", "system", "set_system", "is_us", "factor", "unit", "to_display",
           "from_display", "fmt", "field_quantity", "LOAD_UNITS", "unit_choices", "to_unit", "from_unit",
           "fmt_unit"]

#: system key -> label shown in menus
SYSTEMS = {"SI": "SI (mm, N, MPa)", "US": "US customary (in, lbf, psi)"}

# quantity -> (SI unit, US unit, US value per SI value)
_TABLE = {
    "length": ("mm", "in", 1.0 / 25.4),
    "area": ("mm²", "in²", 1.0 / 25.4 ** 2),
    "volume": ("mm³", "in³", 1.0 / 25.4 ** 3),
    "force": ("N", "lbf", 1.0 / 4.4482216152605),
    "stress": ("MPa", "psi", 1.0e6 / 6894.757293168),
    "moment": ("N·mm", "lbf·in", 1.0 / (4.4482216152605 * 25.4)),
    "density": ("kg/m³", "lb/in³", 1.0 / 27679.9047102),
    "acceleration": ("m/s²", "ft/s²", 1.0 / 0.3048),
    "energy": ("N·mm", "lbf·in", 1.0 / (4.4482216152605 * 25.4)),
    "temperature_change": ("°C", "°F", 1.8),        # a change: 1 K = 1 °C = 1.8 °F
    "expansion": ("1/°C", "1/°F", 1.0 / 1.8),       # thermal expansion coefficient
    "none": ("", "", 1.0),
}
QUANTITIES = tuple(_TABLE)

_LBF = 4.4482216152605          # N
_PSI = 6894.757293168e-6        # MPa
#: units a load can be typed in: quantity -> {unit: model value (N, MPa, N·mm) per 1 unit}
LOAD_UNITS = {
    "force": {"N": 1.0, "kN": 1e3, "lbf": _LBF, "kip": 1e3 * _LBF},
    "stress": {"MPa": 1.0, "kPa": 1e-3, "Pa": 1e-6, "GPa": 1e3, "bar": 0.1, "psi": _PSI, "ksi": 1e3 * _PSI},
    "moment": {"N·mm": 1.0, "N·m": 1e3, "kN·m": 1e6, "lbf·in": _LBF * 25.4, "lbf·ft": _LBF * 304.8,
               "kip·ft": 1e3 * _LBF * 304.8},
}

_current = "SI"


def system() -> str:
    """The current display system: "SI" or "US"."""
    return _current


def set_system(key: str) -> None:
    global _current
    key = str(key).upper()
    if key not in SYSTEMS:
        raise ValueError(f"unknown unit system {key!r}; use 'SI' or 'US'")
    _current = key


def is_us() -> bool:
    return _current == "US"


def factor(quantity: str) -> float:
    """Display value per model (SI-mm) value."""
    return _TABLE[quantity][2] if is_us() else 1.0


def unit(quantity: str) -> str:
    """Unit label of a quantity in the current system ("mm", "in", "MPa", "psi", ...)."""
    si, us, _ = _TABLE[quantity]
    return us if is_us() else si


def to_display(value, quantity: str):
    """Model value (mm, N, MPa, ...) -> display units. Works on floats and numpy arrays."""
    return value * factor(quantity)


def from_display(value, quantity: str):
    """Display value -> model value (mm, N, MPa, ...)."""
    return value / factor(quantity)


def fmt(value: float, quantity: str, digits: int = 4) -> str:
    """'1000 N' / '224.8 lbf': a model value in display units with its unit."""
    v = to_display(float(value), quantity)
    u = unit(quantity)
    return f"{v:.{digits}g} {u}".rstrip()


def field_quantity(field: str) -> str:
    """Quantity of a result field (see :data:`fea.solver.FIELDS`)."""
    if field.startswith("Displacement"):
        return "length"
    if field == "Factor of safety" or field.startswith("Strain"):
        return "none"
    return "stress"


def unit_choices(quantity: str) -> list[str]:
    """Units a value of this quantity can be typed in; the current system's unit comes first."""
    choices = list(LOAD_UNITS.get(quantity, {}))
    default = unit(quantity)
    if default in choices:
        choices.remove(default)
    return [default] + choices


def _per_unit(quantity: str, name: str | None) -> float:
    """Model value per 1 ``name`` (None or "": the current system's unit)."""
    if not name or name == unit(quantity):
        return 1.0 / factor(quantity)
    try:
        return LOAD_UNITS[quantity][name]
    except KeyError:
        raise ValueError(f"unknown unit {name!r} for {quantity}") from None


def to_unit(value, quantity: str, name: str | None):
    """Model value -> value in the unit ``name`` (None: the current system's unit)."""
    return value / _per_unit(quantity, name)


def from_unit(value, quantity: str, name: str | None):
    """Value in the unit ``name`` -> model value (N, MPa, N·mm)."""
    return value * _per_unit(quantity, name)


def fmt_unit(value: float, quantity: str, name: str | None, digits: int = 4) -> str:
    """Like :func:`fmt`, in the unit ``name`` ('2 kN', '0.5 ksi'); None: the current system's unit."""
    if not name:
        return fmt(value, quantity, digits)
    return f"{to_unit(float(value), quantity, name):.{digits}g} {name}"
