"""Gmsh access and mesh import for the FEA solver.

Public API::

    from fea.mesh import load_mesh, mesh_geometry, from_gmsh_model, write_msh, open_gui
    from fea.mesh import Mesh, ElementBlock, PhysicalGroup, MeshReport
    from fea.mesh import ElementType, get_element_type, element_type_from_name
    from fea.mesh import gmsh_session, GmshError, gmsh_version

``plot_mesh`` (needs matplotlib) is available lazily as ``fea.mesh.plot_mesh``
or via ``from fea.mesh.plotting import plot_mesh``.
"""

from __future__ import annotations

from .element_types import (
    FAMILIES,
    ORIENTATION_CORNERS,
    PREFIXES,
    STANDARD_GMSH_IDS,
    ElementType,
    element_type_from_name,
    get_element_type,
)
from .gmsh_io import (
    GEOMETRY_FILE_EXTENSIONS,
    MESH_FILE_EXTENSIONS,
    from_gmsh_model,
    load_mesh,
    mesh_geometry,
    open_gui,
    write_msh,
)
from .mesh import ElementBlock, Mesh, MeshReport, PhysicalGroup
from .session import GmshError, gmsh_session, gmsh_version

__all__ = [
    "FAMILIES",
    "PREFIXES",
    "STANDARD_GMSH_IDS",
    "ORIENTATION_CORNERS",
    "ElementType",
    "get_element_type",
    "element_type_from_name",
    "ElementBlock",
    "PhysicalGroup",
    "MeshReport",
    "Mesh",
    "MESH_FILE_EXTENSIONS",
    "GEOMETRY_FILE_EXTENSIONS",
    "load_mesh",
    "mesh_geometry",
    "from_gmsh_model",
    "write_msh",
    "open_gui",
    "gmsh_session",
    "GmshError",
    "gmsh_version",
    "plot_mesh",
]


def __getattr__(name: str):
    # Lazy: importing fea.mesh must not import matplotlib.
    if name == "plot_mesh":
        from .plotting import plot_mesh

        return plot_mesh
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
