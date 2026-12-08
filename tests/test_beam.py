"""Beam results of a solid model (fea.beam): section forces by cutting, checked against hand values."""

import numpy as np
import pytest

from fea.beam import beam_summary, internal_forces, section_resultants
from fea.gui.project import Project
from fea.verification import _at, _material, _rollered_box, _settings


@pytest.fixture
def project():
    p = Project()
    yield p
    p.close()


def _cantilever(p, L=200.0, b=20.0, h=10.0, P=100.0):
    p.new_shape("box", length=L, width=b, height=h)
    p.add_fixture(2, _at(p, 0, 0.0))
    p.add_load("force", 2, _at(p, 0, L), P, (0, 0, -1))
    p.set_material(_material())
    p.generate_mesh(_settings(5.0))
    return p.solve()


def test_cantilever_shear_and_moment_are_exact(project):
    L, P = 200.0, 100.0
    r = _cantilever(project, L=L, P=P)
    s = beam_summary(r)
    assert s.axis == 0 and s.axis_name == "X" and len(s.stations) > 10
    # V = P and M = P (L - s) at every cut (equilibrium of the part beyond the cut)
    np.testing.assert_allclose(s.shear, P, rtol=1e-6)
    np.testing.assert_allclose(s.moment, P * (L - s.stations), rtol=1e-6)
    np.testing.assert_allclose(s.axial, 0.0, atol=1e-6 * P)
    m, at = s.max_moment
    assert m == pytest.approx(P * L, rel=0.01) and at < 5.0            # at the root
    assert s.max_shear[0] == pytest.approx(P, rel=1e-6)
    assert s.bending_stress_field == "Stress XX" and s.axial_strain_field == "Strain XX"
    assert beam_summary(r) is s                                         # cached on the result


def test_internal_forces_without_the_solver_copy(project):
    r = _cantilever(project)
    stored = r.internal_forces.copy()
    r.internal_forces = None                                            # computed again from the stresses
    np.testing.assert_allclose(internal_forces(r), stored, atol=1e-9 * np.abs(stored).max())
    # they are the external forces at every node: loads and reactions (equilibrium)
    np.testing.assert_allclose(stored, r.applied + r.reactions, atol=1e-6 * np.abs(stored).max())


def test_simply_supported_beam_2d(project):
    L, h, W = 200.0, 20.0, 1000.0
    p = project
    p.new_shape("rectangle", width=L, height=h)
    corner = lambda x: [e.tag for e in p.entities(0) if np.allclose(e.centroid[:2], (x, 0.0), atol=1e-6)]
    p.add_fixture(0, corner(0.0), "xy")
    p.add_fixture(0, corner(L), "y")
    p.add_load("force", 1, _at(p, 1, h), W, (0, -1, 0))                 # uniform load on the top edge
    p.set_material(_material())
    p.generate_mesh(_settings(4.0))
    s = beam_summary(p.solve())
    m, at = s.max_moment
    assert m == pytest.approx(W * L / 8, rel=1e-3) and at == pytest.approx(L / 2, abs=4.0)
    assert s.max_shear[0] == pytest.approx(W / 2, rel=0.03)            # end load split at the node
    assert s.shear_stress > 0 and s.shear_strain > 0


def test_axial_bar_stress_and_strains(project):
    p = project
    L, b, h, F = 100.0, 20.0, 10.0, 10_000.0
    p.new_shape("box", length=L, width=b, height=h)
    for axis in range(3):
        p.add_fixture(2, _at(p, axis, 0.0), kind="roller")
    p.add_load("force", 2, _at(p, 0, L), F, (1, 0, 0))
    p.set_material(_material())
    p.generate_mesh(_settings(5.0, 1))
    s = beam_summary(p.solve())
    E, nu, A = p.material.E, p.material.nu, b * h
    np.testing.assert_allclose(s.axial, F, rtol=1e-6)                   # tension along the bar
    assert s.max_shear[0] < 1e-6 * F and s.max_moment[0] < 1e-6 * F * h
    assert s.bending_stress == pytest.approx(F / A, rel=1e-6)
    assert s.axial_strain == pytest.approx(F / (E * A), rel=1e-6)
    assert s.shear_strain == pytest.approx((1 + nu) * F / (E * A), rel=1e-6)   # gamma_max = eps1 - eps3
    assert s.shear_stress < 1e-6 * F / A


def test_thermal_forces_are_not_section_forces(project):
    p = project
    _rollered_box(p)
    p.add_fixture(2, _at(p, 0, 100.0), kind="roller")
    p.set_temperature_change(50.0)
    p.generate_mesh(_settings(10.0, 1))
    r = p.solve()
    m = p.material
    stations, F, M = section_resultants(r)
    # the restrained bar is in compression N = -E alpha dT A: the near side pushes the far side
    # forward (+x) and nothing else. The thermal nodal forces themselves are not section forces.
    np.testing.assert_allclose(F[:, 0], m.E * m.alpha * 50.0 * 40 * 20, rtol=1e-6)
    np.testing.assert_allclose(beam_summary(r).axial, -m.E * m.alpha * 50.0 * 40 * 20, rtol=1e-6)
    assert np.abs(F[:, 1:]).max() < 1e-6 * np.abs(F[:, 0]).max()
    assert np.abs(M).max() < 1e-6 * np.abs(F[:, 0]).max() * 40
