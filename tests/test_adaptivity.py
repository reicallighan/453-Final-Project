"""Tests for the ZZ error estimator and the automatic mesh convergence study."""

import numpy as np
import pytest

from fea.adaptivity import (element_sizes, peak_element_size, refined_sizes, size_field_data,
                            strain_energy, zz_error)
from fea.gui.project import MeshSettings, Project
from fea.materials import get_material


@pytest.fixture
def project():
    p = Project()
    yield p
    p.close()


def plate(project, size=10.0):
    project.new_shape("plate_with_hole", width=200, height=100, radius=10)
    e1 = project.entities(1)
    project.add_fixture(1, [e.tag for e in e1 if abs(e.centroid[0]) < 1e-5], "x")
    project.add_fixture(0, [e.tag for e in project.entities(0) if np.allclose(e.centroid[:2], (0, 0), atol=1e-5)], "y")
    project.add_load("traction", 1, [e.tag for e in e1 if abs(e.centroid[0] - 200) < 1e-5], 100.0, (1, 0, 0))
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=size))


def test_zz_error_is_zero_for_uniform_stress(project):
    project.new_shape("rectangle", width=100, height=20)
    e1 = project.entities(1)
    project.add_fixture(1, [e.tag for e in e1 if abs(e.centroid[0]) < 1e-5], "x")
    project.add_fixture(0, [e.tag for e in project.entities(0) if np.allclose(e.centroid[:2], (0, 0), atol=1e-5)], "y")
    project.add_load("traction", 1, [e.tag for e in e1 if abs(e.centroid[0] - 100) < 1e-5], 50.0, (1, 0, 0))
    project.set_material(get_material("A36"))
    project.generate_mesh(MeshSettings(size=10))
    r = project.solve()
    est = zz_error(r)
    assert est.relative_error < 1e-8                       # exact (patch test) -> no error
    # energy norm squared = 2 x strain energy = sigma^2 / E x volume
    assert est.energy_norm2 == pytest.approx(50.0 ** 2 / 200e3 * 100 * 20, rel=1e-9)
    assert strain_energy(r) == pytest.approx(est.energy_norm2 / 2, rel=1e-9)


def test_error_decreases_with_refinement(project):
    plate(project, 10)
    e_coarse = zz_error(project.solve()).relative_error
    project.generate_mesh(MeshSettings(size=4))
    e_fine = zz_error(project.solve()).relative_error
    assert 0 < e_fine < e_coarse


def test_refined_sizes_refine_where_error_is_high(project):
    plate(project, 10)
    r = project.solve()
    est = zz_error(r)
    h = np.concatenate(element_sizes(r))
    new, predicted = refined_sizes(r, est, 0.5 * est.relative_error, h_min=0.1, h_max=50, max_elements=10 ** 6)
    new = np.concatenate(new)
    assert np.all(new <= h + 1e-12)                        # never coarser
    centroid = np.concatenate([r.mesh.nodes[er.block.corner_connectivity].mean(axis=1) for er in r.elements])
    near = np.linalg.norm(centroid[:, :2] - [100, 50], axis=1) < 15
    assert (new / h)[near].mean() < (new / h)[~near].mean()   # the hole is refined most
    assert predicted > len(h)
    capped, n = refined_sizes(r, est, 1e-4, h_min=0.01, h_max=50, max_elements=2000)
    assert n <= 2100
    data = size_field_data(r, [np.full(len(er.block), 3.0) for er in r.elements])
    assert data[0][0] == "ST" and len(data[0][2]) == data[0][1] * 12      # 9 coords + 3 values per tri
    node = r.peak("von Mises stress")[1]
    assert peak_element_size(r, node) < np.median(h)


def test_adaptive_study_converges_to_stress_concentration(project):
    plate(project, 10)
    st = project.run_convergence(tolerance=0.01, max_iterations=6)
    assert st.converged and "Note" not in st.reason
    n = [s.n_elements for s in st.steps]
    assert all(b > a for a, b in zip(n, n[1:]))            # each step refines
    r = project.result
    hole = np.abs(np.linalg.norm(r.mesh.nodes[:, :2] - [100, 50], axis=1) - 10) < 1e-6
    assert r.nodal_stress[hole, 0].max() == pytest.approx(314, rel=0.02)    # Kt ~2.5 on the net section
    assert project.mesh_note.startswith("adaptive")
    assert "CONVERGED" in st.table()
    assert project.result_is_current


def test_uniform_study_and_limits(project):
    plate(project, 10)
    st = project.run_convergence(adaptive=False, tolerance=0.01, max_iterations=3, criteria=("displacement",))
    assert st.converged and len(st.steps) == 2
    assert st.steps[1].n_elements > 1.8 * st.steps[0].n_elements
    st = project.run_convergence(tolerance=1e-9, max_iterations=2, criteria=("displacement", "energy"))
    assert not st.converged and "reached 2 iterations" in st.reason
    with pytest.raises(ValueError):
        project.run_convergence(criteria=())
    with pytest.raises(ValueError):
        project.run_convergence(max_iterations=1)
    stopped = project.run_convergence(progress=lambda step: False)
    assert stopped.reason == "stopped by the user" and len(stopped.steps) == 1


def test_singularity_is_detected(project):
    project.new_shape("box", length=100, width=10, height=10)
    project.add_fixture(2, [e.tag for e in project.entities(2) if abs(e.centroid[0]) < 1e-5])
    corner = [e.tag for e in project.entities(0) if abs(e.centroid[0] - 100) < 1e-5 and abs(e.centroid[2] - 10) < 1e-5]
    project.add_load("force", 0, corner, 100, (0, 0, -1))
    project.set_material(get_material("1018"))
    project.generate_mesh(MeshSettings(size=4))
    st = project.run_convergence(max_iterations=5, max_elements=20_000)
    assert "singularity" in st.reason and "Point loads" in st.reason
    assert st.steps[-1].max_von_mises > 5 * st.steps[0].max_von_mises      # the peak keeps growing


def test_mesh_only_model_cannot_be_refined(project, tmp_path):
    import gmsh

    project.new_shape("rectangle")
    project.generate_mesh(MeshSettings(size=10))
    path = tmp_path / "m.msh"
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    gmsh.write(str(path))
    project.open(path)
    with pytest.raises(ValueError, match="re-mesh"):
        project.run_convergence()
