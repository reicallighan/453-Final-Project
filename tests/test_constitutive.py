"""Tests for Hooke's law (governing equation 4) and the stress measures."""

import numpy as np
import pytest

from fea import constitutive as cl

E, NU = 200e3, 0.3
rng = np.random.default_rng(1)


def test_form_a_matches_written_out_equations():
    eps = rng.normal(size=(50, 6)) * 1e-3
    np.testing.assert_allclose(cl.hooke_stress(eps, E, NU), eps @ cl.stiffness_3d(E, NU).T, rtol=1e-12)


def test_form_b_is_inverse_of_form_a():
    np.testing.assert_allclose(cl.compliance_3d(E, NU) @ cl.stiffness_3d(E, NU), np.eye(6), atol=1e-12)
    eps = rng.normal(size=(20, 6)) * 1e-3
    np.testing.assert_allclose(cl.hooke_strain(cl.hooke_stress(eps, E, NU), E, NU), eps, atol=1e-15)


def test_shear_relations():
    G = E / (2 * (1 + NU))
    s = cl.hooke_stress([0, 0, 0, 1e-3, 2e-3, 3e-3], E, NU)
    np.testing.assert_allclose(s[3:], G * np.array([1e-3, 2e-3, 3e-3]))
    np.testing.assert_allclose(s[:3], 0)


def test_uniaxial_stress():
    sigma = 100.0
    eps = cl.hooke_strain([sigma, 0, 0, 0, 0, 0], E, NU)
    np.testing.assert_allclose(eps, [sigma / E, -NU * sigma / E, -NU * sigma / E, 0, 0, 0])


def test_thermal_strain_free_expansion_is_stress_free():
    alpha, dT = 12e-6, 50.0
    eps = cl.thermal_strain(alpha, dT)
    np.testing.assert_allclose(cl.hooke_stress(eps, E, NU, alpha, dT), 0, atol=1e-10)
    # fully restrained: sig = -E alpha dT / (1 - 2 nu) on every normal component
    np.testing.assert_allclose(cl.hooke_stress(np.zeros(6), E, NU, alpha, dT)[:3], -E * alpha * dT / (1 - 2 * NU))
    np.testing.assert_allclose(cl.hooke_strain(np.zeros(6), E, NU, alpha, dT)[:3], alpha * dT)


def test_plane_stress_and_strain_reductions():
    e2 = np.array([1e-3, -2e-4, 5e-4])
    strain, stress = cl.complete_2d(e2, E, NU, "stress")
    assert stress[2] == 0
    np.testing.assert_allclose(stress[[0, 1, 5]], cl.stiffness_plane_stress(E, NU) @ e2, rtol=1e-12)
    np.testing.assert_allclose(cl.hooke_stress(strain, E, NU)[2], 0, atol=1e-9)
    strain, stress = cl.complete_2d(e2, E, NU, "strain")
    assert strain[2] == 0
    np.testing.assert_allclose(stress[[0, 1, 5]], cl.stiffness_plane_strain(E, NU) @ e2, rtol=1e-12)
    np.testing.assert_allclose(stress[2], NU * (stress[0] + stress[1]), rtol=1e-12)
    with pytest.raises(ValueError):
        cl.complete_2d(e2, E, NU, "shell")


def test_plane_stress_thermal():
    alpha, dT = 10e-6, 20.0
    _, stress = cl.complete_2d(np.zeros(3), E, NU, "stress", alpha, dT)
    np.testing.assert_allclose(stress[[0, 1]], -E * alpha * dT / (1 - NU))


def test_von_mises_tresca_principal():
    np.testing.assert_allclose(cl.von_mises([150, 0, 0, 0, 0, 0]), 150)
    np.testing.assert_allclose(cl.von_mises([0, 0, 0, 0, 0, 40]), np.sqrt(3) * 40)
    np.testing.assert_allclose(cl.von_mises([70, 70, 70, 0, 0, 0]), 0, atol=1e-12)   # hydrostatic
    p = cl.principal_stresses([0, 0, 0, 0, 0, 40])
    np.testing.assert_allclose(p, [40, 0, -40], atol=1e-12)
    np.testing.assert_allclose(cl.tresca([0, 0, 0, 0, 0, 40]), 80)
    s = rng.normal(size=(30, 6)) * 50
    p = cl.principal_stresses(s)
    assert np.all(p[:, 0] >= p[:, 1]) and np.all(p[:, 1] >= p[:, 2])
    np.testing.assert_allclose(p.sum(axis=1), s[:, :3].sum(axis=1), atol=1e-10)     # trace invariant
    vm_p = np.sqrt(0.5 * ((p[:, 0] - p[:, 1]) ** 2 + (p[:, 1] - p[:, 2]) ** 2 + (p[:, 2] - p[:, 0]) ** 2))
    np.testing.assert_allclose(cl.von_mises(s), vm_p, rtol=1e-10)


def test_factor_of_safety():
    fos = cl.factor_of_safety(np.array([[100, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]]), 250)
    assert fos[0] == pytest.approx(2.5) and np.isinf(fos[1])
