"""Tests for shape functions and quadrature of domain elements (fea.elements)."""

import numpy as np
import pytest

from fea import get_element_type
from fea.elements import quadrature, shape_derivatives, shape_functions, supported

TYPES = {"tri3": 2, "tri6": 9, "tri10": 21, "quad4": 3, "quad8": 16, "quad9": 10, "quad16": 36,
         "tet4": 4, "tet10": 11, "tet20": 29, "hex8": 5, "hex20": 17, "hex27": 12, "wedge6": 6, "wedge18": 13}
VOLUMES = {"triangle": 0.5, "quadrilateral": 4.0, "tetrahedron": 1 / 6, "hexahedron": 8.0, "prism": 1.0}


@pytest.mark.parametrize("name", list(TYPES))
def test_shape_functions(name):
    et = get_element_type(TYPES[name])
    d = et.dim
    local = np.asarray(et.local_coords)[:, :d]
    N, _ = shape_functions(et, local)
    np.testing.assert_allclose(N, np.eye(et.num_nodes), atol=1e-11)        # N_a(x_b) = delta_ab
    pts, w = quadrature(et)
    N, dN = shape_functions(et, pts)
    np.testing.assert_allclose(N.sum(axis=1), 1, atol=1e-12)                 # partition of unity
    np.testing.assert_allclose(np.einsum("qak,aj->qkj", dN, local), np.broadcast_to(np.eye(d), (len(pts), d, d)),
                               atol=1e-10)                                    # reproduces coordinates
    assert w.sum() == pytest.approx(VOLUMES[et.family])


@pytest.mark.parametrize("name", ["tet4", "hex8", "wedge6", "tri6"])
def test_quadrature_exactness(name):
    et = get_element_type(TYPES[name])
    pts, w = quadrature(et, 4)
    if et.family == "tetrahedron":     # int x^2 y z over the unit tet = 2! 1! 1! / 7! = 1/2520
        assert np.sum(w * pts[:, 0] ** 2 * pts[:, 1] * pts[:, 2]) == pytest.approx(1 / 2520)
    elif et.family == "hexahedron":    # int x^2 y^2 z^2 over [-1,1]^3 = (2/3)^3
        assert np.sum(w * np.prod(pts ** 2, axis=1)) == pytest.approx((2 / 3) ** 3)
    elif et.family == "prism":         # int x z^2 = (1/6) * (2/3)
        assert np.sum(w * pts[:, 0] * pts[:, 2] ** 2) == pytest.approx(1 / 9)
    else:                              # int x y over the unit triangle = 1/24
        assert np.sum(w * pts[:, 0] * pts[:, 1]) == pytest.approx(1 / 24)


def test_second_derivatives():
    et = get_element_type(9)   # tri6 reproduces quadratics: sum_a d2N_a/dxi2 * xi_a^2 = 2
    local = np.asarray(et.local_coords)[:, :2]
    d2 = shape_derivatives(et, [[0.2, 0.3]], (2, 0))[0]
    assert d2 @ local[:, 0] ** 2 == pytest.approx(2.0)
    assert d2 @ local[:, 1] ** 2 == pytest.approx(0.0, abs=1e-12)


def test_unsupported():
    assert not supported(get_element_type(7))        # pyramid
    assert not supported(get_element_type(18))       # wedge15
    with pytest.raises(NotImplementedError):
        shape_functions(get_element_type(7), [[0, 0, 0]])
