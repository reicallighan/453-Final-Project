"""MEGN453 finite-element solver.

Stage 1: access to Gmsh and import of Gmsh meshes (:mod:`fea.mesh`).
Stage 2: linear-elastic material library (:mod:`fea.materials`).
Stage 3: supports and loads (:mod:`fea.boundary_conditions`).
Stage 4: linear-elastic static solver (:mod:`fea.solver`, :mod:`fea.constitutive`, :mod:`fea.elements`).
Also: mesh convergence (:mod:`fea.adaptivity`), verification benchmarks (:mod:`fea.verification`)
and the desktop app (:mod:`fea.gui`).

Example
-------
>>> import fea
>>> mesh = fea.load_mesh("examples/geometry/plate_with_hole.geo")  # doctest: +SKIP
>>> print(mesh.summary())  # doctest: +SKIP
"""

from __future__ import annotations

__version__ = "0.3.0"

from .mesh import (
    ElementBlock,
    ElementType,
    GmshError,
    Mesh,
    MeshReport,
    PhysicalGroup,
    element_type_from_name,
    from_gmsh_model,
    get_element_type,
    gmsh_session,
    gmsh_version,
    load_mesh,
    mesh_geometry,
    open_gui,
    write_msh,
)
from .materials import MATERIAL_LIBRARY, Material, get_material, list_materials, material_table
from .boundary_conditions import LoadCase
from .solver import SolverError, StaticResult, solve_static

__all__ = [
    "LoadCase",
    "solve_static",
    "StaticResult",
    "SolverError",
    "MATERIAL_LIBRARY",
    "Material",
    "get_material",
    "list_materials",
    "material_table",
    "__version__",
    "ElementBlock",
    "ElementType",
    "GmshError",
    "Mesh",
    "MeshReport",
    "PhysicalGroup",
    "element_type_from_name",
    "from_gmsh_model",
    "get_element_type",
    "gmsh_session",
    "gmsh_version",
    "load_mesh",
    "mesh_geometry",
    "open_gui",
    "write_msh",
    "plot_mesh",
]


def __getattr__(name: str):
    # Lazy: importing fea must not import matplotlib (or the CLI).
    if name == "plot_mesh":
        from .mesh.plotting import plot_mesh

        return plot_mesh
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
