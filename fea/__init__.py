"""MEGN453 finite-element solver.

Stage 1: access to Gmsh and import of Gmsh meshes (:mod:`fea.mesh`).

Example
-------
>>> import fea
>>> mesh = fea.load_mesh("examples/geometry/plate_with_hole.geo")  # doctest: +SKIP
>>> print(mesh.summary())  # doctest: +SKIP
"""

from __future__ import annotations

__version__ = "0.1.0"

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

__all__ = [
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
