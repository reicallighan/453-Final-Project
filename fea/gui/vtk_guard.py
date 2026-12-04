"""Keep the 3D view working when Windows blocks optional VTK modules.

On PCs with Windows **Smart App Control**, freshly installed VTK library files are
checked when they first load, and some can stay blocked ("An Application Control
policy has blocked this file"). Which files are blocked varies from install to install.

VTK is large and the app uses only a small part of it. :func:`install` tries to load the
optional modules listed below (charts, widgets and filters the app never uses) and
replaces any that fail with a harmless placeholder module, so PyVista can still start.
Modules the app really needs (rendering, picking, the filters it uses) are not on the list:
if one of those is blocked the app reports it clearly.
"""

from __future__ import annotations

import importlib
import sys
import types

#: VTK modules the app can run without (PyVista may touch them, but the app's features
#: do not need them). Order: dependencies first.
OPTIONAL_MODULES = (
    "vtkInteractionWidgets",        # only the small axes marker (made optional in the viewer)
    "vtkViewsCore",
    "vtkViewsContext2D",            # chart interaction style that PyVista creates by default
    "vtkChartsCore",
    "vtkRenderingContextOpenGL2",
    "vtkFiltersHybrid",
    "vtkFiltersImaging",
    "vtkFiltersGeometryPreview",
    "vtkFiltersFlowPaths",
    "vtkFiltersTensor",
    "vtkFiltersParallel",
    "vtkFiltersParallelDIY2",
    "vtkFiltersParallelImaging",
    "vtkAcceleratorsVTKmFilters",
)

#: Names of the modules that were replaced by placeholders in this process.
stubbed: list[str] = []


class _Unavailable:
    """Placeholder for a class from a blocked VTK module: accepts any call and does nothing."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _placeholder(name: str) -> types.ModuleType:
    module = types.ModuleType(f"vtkmodules.{name}")
    module.__dict__["__fea_placeholder__"] = True
    classes: dict[str, type] = {}

    def __getattr__(attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        if attr not in classes:
            classes[attr] = type(attr, (_Unavailable,), {})
        return classes[attr]

    module.__dict__["__getattr__"] = __getattr__
    return module


def install() -> list[str]:
    """Load the optional VTK modules, replacing blocked ones with placeholders.

    Returns the names of the modules that had to be replaced (also kept in :data:`stubbed`).
    Safe to call more than once.
    """
    try:
        import vtkmodules
    except ImportError:          # VTK not installed: the normal import error will explain it
        return stubbed
    for name in OPTIONAL_MODULES:
        full = f"vtkmodules.{name}"
        if full in sys.modules:
            continue
        try:
            importlib.import_module(full)
        except Exception:        # blocked DLL (or a dependency of it): use a placeholder
            sys.modules.pop(full, None)
            placeholder = _placeholder(name)
            sys.modules[full] = placeholder
            setattr(vtkmodules, name, placeholder)
            if name not in stubbed:
                stubbed.append(name)
    if stubbed:
        print("vtk_guard: replaced blocked optional VTK modules: " + ", ".join(stubbed), file=sys.stderr)
    return stubbed
