"""Registry of Gmsh element types.

Element properties (name, dimension, order, node count and reference
coordinates) are read from Gmsh at runtime with
``gmsh.model.mesh.getElementProperties`` rather than hard coded, so the local
node ordering always matches the Gmsh version in use.

Node ordering is the *Gmsh* ordering (see
https://gmsh.info/doc/texinfo/gmsh.html#Node-ordering). It differs from VTK and
Abaqus for some higher-order elements (e.g. tet10 nodes 8/9).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from .session import gmsh_session

__all__ = [
    "FAMILIES",
    "PREFIXES",
    "STANDARD_GMSH_IDS",
    "ORIENTATION_CORNERS",
    "ElementType",
    "get_element_type",
    "element_type_from_name",
]

#: First word of the Gmsh element name -> family name.
FAMILIES: dict[str, str] = {
    "Point": "point",
    "Line": "line",
    "Triangle": "triangle",
    "Quadrilateral": "quadrilateral",
    "Tetrahedron": "tetrahedron",
    "Hexahedron": "hexahedron",
    "Prism": "prism",
    "Pyramid": "pyramid",
}

#: Family -> short prefix used in element type names ("tri6", "hex20", ...).
PREFIXES: dict[str, str] = {
    "point": "point",
    "line": "line",
    "triangle": "tri",
    "quadrilateral": "quad",
    "tetrahedron": "tet",
    "hexahedron": "hex",
    "prism": "wedge",
    "pyramid": "pyramid",
}

#: Short names of the commonly used Gmsh element types -> Gmsh type id.
STANDARD_GMSH_IDS: dict[str, int] = {
    "line2": 1,
    "tri3": 2,
    "quad4": 3,
    "tet4": 4,
    "hex8": 5,
    "wedge6": 6,
    "pyramid5": 7,
    "line3": 8,
    "tri6": 9,
    "quad9": 10,
    "tet10": 11,
    "hex27": 12,
    "wedge18": 13,
    "pyramid14": 14,
    "point1": 15,
    "quad8": 16,
    "hex20": 17,
    "wedge15": 18,
    "pyramid13": 19,
    "tri10": 21,
    "line4": 26,
    "tet20": 29,
    "quad16": 36,
}

#: Local corner indices (a, b, c[, d]) whose edge vectors from ``a`` give a
#: positive signed area/volume on the Gmsh reference element.
ORIENTATION_CORNERS: dict[str, tuple[int, ...]] = {
    "triangle": (0, 1, 2),
    "quadrilateral": (0, 1, 3),
    "tetrahedron": (0, 1, 2, 3),
    "hexahedron": (0, 1, 3, 4),
    "prism": (0, 1, 2, 3),
    "pyramid": (0, 1, 3, 4),
}


@dataclass(frozen=True, eq=False)
class ElementType:
    """Description of one Gmsh element type.

    Attributes
    ----------
    gmsh_id : int
        Gmsh element type id (e.g. 9 for the 6-node triangle).
    gmsh_name : str
        Gmsh's name, e.g. ``"Triangle 6"``.
    name : str
        Short name ``PREFIXES[family] + str(num_nodes)``, e.g. ``"tri6"``.
    family : str
        ``"point"``, ``"line"``, ``"triangle"``, ``"quadrilateral"``,
        ``"tetrahedron"``, ``"hexahedron"``, ``"prism"`` or ``"pyramid"``.
    dim : int
        Topological dimension (0..3).
    order : int
        Polynomial order.
    num_nodes : int
        Number of nodes per element.
    num_corner_nodes : int
        Number of primary (vertex) nodes; they come first in the connectivity.
    local_coords : numpy.ndarray
        ``(num_nodes, max(dim, 1))`` reference coordinates in Gmsh node order
        (read-only).

    Notes
    -----
    Equality and hashing use ``gmsh_id`` only.
    """

    gmsh_id: int
    gmsh_name: str
    name: str
    family: str
    dim: int
    order: int
    num_nodes: int
    num_corner_nodes: int
    local_coords: np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ElementType):
            return NotImplemented
        return self.gmsh_id == other.gmsh_id

    def __hash__(self) -> int:
        return hash(("ElementType", self.gmsh_id))

    def __repr__(self) -> str:
        return (
            f"ElementType({self.name!r}, gmsh_id={self.gmsh_id}, dim={self.dim}, "
            f"order={self.order}, num_nodes={self.num_nodes})"
        )

    @property
    def orientation_corners(self) -> tuple[int, ...]:
        """Corner indices used for the signed measure; ``()`` for points and lines."""
        return ORIENTATION_CORNERS.get(self.family, ())

    @functools.cached_property
    def reverse_permutation(self) -> np.ndarray:
        """Local node permutation that reverses the element orientation.

        For ``dim >= 2`` the reference element is mirrored by swapping local
        coordinates 0 and 1; ``perm[i]`` is the local node located at the
        mirror image of node ``i``. ``connectivity[:, perm]`` describes the
        same physical element with the opposite orientation (e.g. tri3 ->
        ``[0, 2, 1]``, tri6 -> ``[0, 2, 1, 5, 4, 3]``, quad4 -> ``[0, 3, 2, 1]``).
        For lines the mirror is ``xi -> -xi`` (line2 -> ``[1, 0]``); for points
        it is ``[0]``.

        Returns
        -------
        numpy.ndarray
            Read-only ``(num_nodes,)`` int64 array.
        """
        coords = np.asarray(self.local_coords, dtype=np.float64)
        if self.dim == 0:
            perm = np.zeros(1, dtype=np.int64)
        else:
            mirrored = coords.copy()
            if self.dim == 1:
                mirrored[:, 0] = -mirrored[:, 0]
            else:
                mirrored[:, [0, 1]] = mirrored[:, [1, 0]]
            dist = np.linalg.norm(mirrored[:, None, :] - coords[None, :, :], axis=2)
            match = dist <= 1e-9
            if not np.all(match.sum(axis=1) == 1):
                raise RuntimeError(f"cannot build the reversal permutation of {self.name}")
            perm = np.argmax(match, axis=1).astype(np.int64)
            if not np.array_equal(np.sort(perm), np.arange(self.num_nodes)):
                raise RuntimeError(f"reversal map of {self.name} is not a permutation")
        perm.setflags(write=False)
        return perm


def _parse_family(gmsh_name: str) -> str:
    word = gmsh_name.split()[0] if gmsh_name.split() else gmsh_name
    return FAMILIES.get(word, word.lower())


@functools.lru_cache(maxsize=None)
def _build_element_type(gmsh_id: int) -> ElementType:
    with gmsh_session() as gmsh:
        try:
            name, dim, order, num_nodes, local, num_primary = (
                gmsh.model.mesh.getElementProperties(gmsh_id)
            )
        except Exception as exc:  # Gmsh raises plain Exception
            raise ValueError(f"unknown Gmsh element type id {gmsh_id}: {exc}") from None
    dim = int(dim)
    num_nodes = int(num_nodes)
    family = _parse_family(str(name))
    prefix = PREFIXES.get(family, family)
    ncomp = max(dim, 1)
    coords = np.array(local, dtype=np.float64).reshape(num_nodes, ncomp)
    coords.setflags(write=False)
    return ElementType(
        gmsh_id=int(gmsh_id),
        gmsh_name=str(name),
        name=f"{prefix}{num_nodes}",
        family=family,
        dim=dim,
        order=int(order),
        num_nodes=num_nodes,
        num_corner_nodes=int(num_primary),
        local_coords=coords,
    )


def get_element_type(gmsh_id: int) -> ElementType:
    """Return the :class:`ElementType` for a Gmsh element type id (cached).

    Works whether or not Gmsh is already initialized.

    Raises
    ------
    ValueError
        If ``gmsh_id`` is not a valid Gmsh element type id.
    """
    if isinstance(gmsh_id, bool):
        raise ValueError(f"invalid Gmsh element type id {gmsh_id!r}")
    try:
        key = int(gmsh_id)
    except (TypeError, ValueError):
        raise ValueError(f"invalid Gmsh element type id {gmsh_id!r}") from None
    if key != gmsh_id or key <= 0:
        raise ValueError(f"invalid Gmsh element type id {gmsh_id!r}")
    return _build_element_type(key)


def element_type_from_name(name: str) -> ElementType:
    """Look up a standard element type by short name (case-insensitive), e.g. ``"tri6"``.

    Raises
    ------
    KeyError
        If the name is unknown; the message lists the valid names.
    """
    key = str(name).strip().lower()
    if key not in STANDARD_GMSH_IDS:
        raise KeyError(
            f"unknown element type name {name!r}; valid names: "
            + ", ".join(sorted(STANDARD_GMSH_IDS, key=STANDARD_GMSH_IDS.get))
        )
    return get_element_type(STANDARD_GMSH_IDS[key])
