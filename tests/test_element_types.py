"""fea.mesh.element_types - checked against gmsh.model.mesh.getElementProperties."""

from __future__ import annotations

import gmsh
import numpy as np
import pytest

from fea.mesh import element_types as et_mod
from fea.mesh.element_types import (
    FAMILIES,
    ORIENTATION_CORNERS,
    PREFIXES,
    STANDARD_GMSH_IDS,
    ElementType,
    element_type_from_name,
    get_element_type,
)

ALL = sorted(STANDARD_GMSH_IDS.items(), key=lambda kv: kv[1])
DIM2PLUS = [(n, i) for n, i in ALL if n not in ("point1", "line2", "line3", "line4")]

EXPECTED_IDS = {"line2": 1, "tri3": 2, "quad4": 3, "tet4": 4, "hex8": 5, "wedge6": 6,
                "pyramid5": 7, "line3": 8, "tri6": 9, "quad9": 10, "tet10": 11, "hex27": 12,
                "wedge18": 13, "pyramid14": 14, "point1": 15, "quad8": 16, "hex20": 17,
                "wedge15": 18, "pyramid13": 19, "tri10": 21, "line4": 26, "tet20": 29, "quad16": 36}


@pytest.fixture(scope="module")
def gmsh_props():
    """Raw getElementProperties for every standard id (one private gmsh session)."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        out = {}
        for _, gid in ALL:
            name, dim, order, nn, local, nprim = gmsh.model.mesh.getElementProperties(gid)
            out[gid] = dict(name=name, dim=dim, order=order, num_nodes=nn,
                            local=np.asarray(local, dtype=float).reshape(nn, max(dim, 1)),
                            num_primary=nprim)
    finally:
        gmsh.finalize()
    return out


def _measure(coords: np.ndarray, corners: tuple[int, ...]) -> float:
    """Signed measure from the corner edge vectors (2D cross / 3D determinant)."""
    a = coords[corners[0]]
    vecs = [coords[c] - a for c in corners[1:]]
    if len(vecs) == 2:
        u, v = vecs
        return float(u[0] * v[1] - u[1] * v[0])
    return float(np.linalg.det(np.array(vecs)))


def test_constant_tables():
    assert STANDARD_GMSH_IDS == EXPECTED_IDS
    assert FAMILIES == {"Point": "point", "Line": "line", "Triangle": "triangle",
                        "Quadrilateral": "quadrilateral", "Tetrahedron": "tetrahedron",
                        "Hexahedron": "hexahedron", "Prism": "prism", "Pyramid": "pyramid"}
    assert PREFIXES == {"point": "point", "line": "line", "triangle": "tri", "quadrilateral": "quad",
                        "tetrahedron": "tet", "hexahedron": "hex", "prism": "wedge", "pyramid": "pyramid"}
    assert ORIENTATION_CORNERS == {"triangle": (0, 1, 2), "quadrilateral": (0, 1, 3),
                                   "tetrahedron": (0, 1, 2, 3), "hexahedron": (0, 1, 3, 4),
                                   "prism": (0, 1, 2, 3), "pyramid": (0, 1, 3, 4)}


@pytest.mark.parametrize("name,gid", ALL)
def test_properties_match_gmsh(name, gid, gmsh_props):
    ref = gmsh_props[gid]
    et = get_element_type(gid)
    assert isinstance(et, ElementType)
    assert et.gmsh_id == gid
    assert et.gmsh_name == ref["name"]
    assert et.name == name
    assert et.family == FAMILIES[ref["name"].split()[0]]
    assert et.name == PREFIXES[et.family] + str(et.num_nodes)
    assert et.dim == ref["dim"]
    assert et.order == ref["order"]
    assert et.num_nodes == ref["num_nodes"]
    assert et.num_corner_nodes == ref["num_primary"]
    assert et.local_coords.dtype == np.float64
    assert et.local_coords.shape == (ref["num_nodes"], max(ref["dim"], 1))
    np.testing.assert_allclose(et.local_coords, ref["local"], atol=1e-12)


@pytest.mark.parametrize("name,gid", ALL)
def test_lookup_by_name_case_insensitive(name, gid):
    et = element_type_from_name(name)
    assert et.gmsh_id == gid
    assert element_type_from_name(name.upper()) == et
    assert element_type_from_name(name.capitalize()).gmsh_id == gid


def test_unknown_name_raises_keyerror_listing_valid_names():
    with pytest.raises(KeyError) as exc:
        element_type_from_name("tri7")
    msg = str(exc.value)
    assert "tri3" in msg and "hex20" in msg


@pytest.mark.parametrize("bad", [9999, 0, -1, 1000])
def test_unknown_id_raises_valueerror(bad):
    with pytest.raises(ValueError):
        get_element_type(bad)


def test_equality_and_hash_by_gmsh_id():
    a = get_element_type(2)
    b = element_type_from_name("TRI3")
    assert a == b
    assert hash(a) == hash(b)
    assert a != get_element_type(9)
    assert len({a, b, get_element_type(9)}) == 2


def test_get_element_type_is_cached():
    assert get_element_type(11) is get_element_type(11)


def test_local_coords_read_only():
    et = get_element_type(9)
    with pytest.raises((ValueError, TypeError)):
        et.local_coords[0, 0] = 42.0


def test_frozen_dataclass():
    et = get_element_type(2)
    with pytest.raises(Exception):
        et.num_nodes = 7  # type: ignore[misc]


def test_works_without_gmsh_session_and_leaves_it_closed():
    cache_clear = getattr(get_element_type, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    assert not gmsh.isInitialized()
    et = get_element_type(10)
    assert et.name == "quad9"
    assert not gmsh.isInitialized()


def test_works_inside_user_session_without_finalizing_it(gmsh_raw):
    cache_clear = getattr(get_element_type, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    gmsh_raw.model.add("keep_me")
    et = get_element_type(17)
    assert et.name == "hex20"
    assert gmsh.isInitialized()
    assert gmsh.model.getCurrent() == "keep_me"


@pytest.mark.parametrize("name,expected", [
    ("tri3", [0, 2, 1]),
    ("tri6", [0, 2, 1, 5, 4, 3]),
    ("quad4", [0, 3, 2, 1]),
    ("line2", [1, 0]),
    ("line3", [1, 0, 2]),
    ("line4", [1, 0, 3, 2]),
    ("point1", [0]),
    ("tet4", [0, 2, 1, 3]),
    ("quad8", [0, 3, 2, 1, 7, 6, 5, 4]),
    ("quad9", [0, 3, 2, 1, 7, 6, 5, 4, 8]),
])
def test_known_reverse_permutations(name, expected):
    perm = element_type_from_name(name).reverse_permutation
    assert perm.dtype == np.int64
    assert perm.tolist() == expected


@pytest.mark.parametrize("name,gid", ALL)
def test_reverse_permutation_is_involutive_permutation(name, gid):
    et = get_element_type(gid)
    perm = np.asarray(et.reverse_permutation)
    assert perm.shape == (et.num_nodes,)
    assert sorted(perm.tolist()) == list(range(et.num_nodes))
    np.testing.assert_array_equal(perm[perm], np.arange(et.num_nodes))
    # corners map to corners
    assert set(perm[: et.num_corner_nodes].tolist()) == set(range(et.num_corner_nodes))


@pytest.mark.parametrize("name,gid", DIM2PLUS)
def test_reverse_permutation_mirrors_reference_element(name, gid):
    et = get_element_type(gid)
    perm = et.reverse_permutation
    mirrored = et.local_coords.copy()
    mirrored[:, [0, 1]] = mirrored[:, [1, 0]]
    np.testing.assert_allclose(et.local_coords[perm], mirrored, atol=1e-9)


@pytest.mark.parametrize("name,gid", DIM2PLUS)
def test_reverse_permutation_flips_orientation_measure(name, gid):
    et = get_element_type(gid)
    corners = et.orientation_corners
    assert corners == ORIENTATION_CORNERS[et.family]
    ref = et.local_coords
    assert _measure(ref, corners) > 0, "reference element must be positively oriented"
    assert _measure(ref[et.reverse_permutation], corners) < 0
    assert _measure(ref[et.reverse_permutation][et.reverse_permutation], corners) > 0


@pytest.mark.parametrize("name", ["line2", "line3", "line4"])
def test_line_reverse_mirrors_xi(name):
    et = element_type_from_name(name)
    np.testing.assert_allclose(et.local_coords[et.reverse_permutation], -et.local_coords, atol=1e-9)


@pytest.mark.parametrize("name", ["point1", "line2", "line3", "line4"])
def test_low_dim_have_no_orientation_corners(name):
    assert element_type_from_name(name).orientation_corners == ()


def test_point_type():
    et = element_type_from_name("point1")
    assert (et.gmsh_id, et.dim, et.num_nodes, et.family, et.gmsh_name) == (15, 0, 1, "point", "Point")
    assert et.local_coords.shape == (1, 1)


def test_module_exports():
    for n in ("FAMILIES", "PREFIXES", "STANDARD_GMSH_IDS", "ORIENTATION_CORNERS", "ElementType",
              "get_element_type", "element_type_from_name"):
        assert hasattr(et_mod, n), n
