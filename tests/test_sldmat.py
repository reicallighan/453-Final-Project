"""SolidWorks material libraries (fea.sldmat) and the SolidWorks-like material library window."""

from pathlib import Path

import pytest

from fea import sldmat
from fea.materials import MATERIAL_CATEGORIES, MATERIAL_LIBRARY, Material

SAMPLE = Path(__file__).resolve().parent / "data" / "sldmat"


@pytest.fixture
def sample_library(monkeypatch):
    monkeypatch.setenv(sldmat.ENV_VAR, str(SAMPLE))
    return sldmat.solidworks_materials()


def test_read_sldmat_converts_to_mpa():
    entries = {e.name: e for e in sldmat.read_sldmat(SAMPLE / "test materials.sldmat")}
    a = entries["Test Alloy A-T6"]
    assert (a.library, a.category) == ("Test Materials", "Aluminium Alloys")
    m = a.material
    assert m.E == 69_000.0 and m.nu == 0.33 and m.yield_strength == 275.0     # rounded: no psi noise
    assert m.density == 2700.0 and m.alpha == 2.4e-5 and a.tensile_strength == 310.0
    assert m.G == pytest.approx(69_000 / 2.66)                                 # from E and nu
    b = entries["Test Alloy B (no modulus)"]
    assert b.material is None and b.problem == "no elastic modulus"
    iron = entries["Test Cast Iron"]
    assert iron.category == "Iron" and iron.material.yield_strength == 150.0   # tensile strength used
    assert "tensile strength is used" in iron.note and iron.material.alpha is None


def test_library_files_and_titles(sample_library, monkeypatch):
    assert sldmat.library_title("solidworks materials") == "SOLIDWORKS Materials"
    assert sldmat.library_title("SolidWorks DIN Materials") == "SOLIDWORKS DIN Materials"
    files = sldmat.solidworks_material_files()
    assert [name for name, _ in files] == ["Test Materials"]
    assert len(sample_library) == 3
    monkeypatch.setenv(sldmat.ENV_VAR, "")
    assert sldmat.solidworks_materials() == []                                 # none read


def test_builtin_categories():
    assert set(MATERIAL_CATEGORIES) == set(MATERIAL_LIBRARY)
    assert MATERIAL_CATEGORIES["Aluminum 6063-T6"] == "Aluminium Alloys"
    assert MATERIAL_CATEGORIES["Brass C26000"] == "Copper Alloys"
    assert MATERIAL_CATEGORIES["Structural Steel ASTM A36"] == "Steel"


# ---------------------------------------------------------------------------- the window
@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def project():
    from fea.gui.project import Project

    p = Project()
    yield p
    p.close()


def _tree(dlg):
    out = {}
    for i in range(dlg.tree.topLevelItemCount()):
        top = dlg.tree.topLevelItem(i)
        out[top.text(0)] = {top.child(j).text(0): [top.child(j).child(k).text(0)
                                                    for k in range(top.child(j).childCount())]
                            for j in range(top.childCount())}
    return out


def test_library_window_like_solidworks(app, project, sample_library):
    from fea.gui.dialogs import MaterialLibraryDialog

    project.new_shape("box")
    dlg = MaterialLibraryDialog(project)
    try:
        tree = _tree(dlg)
        assert list(tree) == [dlg.BUILT_IN, "Test Materials", dlg.CUSTOM]
        assert list(tree[dlg.BUILT_IN]) == ["Steel", "Aluminium Alloys", "Copper Alloys", "Titanium Alloys"]
        assert "Aluminum 6063-T6" in tree[dlg.BUILT_IN]["Aluminium Alloys"]
        assert list(tree["Test Materials"]) == ["Iron", "Aluminium Alloys"]        # SolidWorks' order

        assert dlg.select("Test Alloy A-T6", "Test Materials")
        dlg.units.setCurrentText("MPa")
        values = {dlg.table.item(r, 0).text(): dlg.table.item(r, 1).text() for r in range(dlg.table.rowCount())}
        assert values["Elastic modulus E"] == "69,000" and values["Yield strength"] == "275"
        assert values["Tensile strength"] == "310"
        assert dlg.source.text() == "Test Materials / Aluminium Alloys"
        dlg._assign()
        assert project.material.name == "Test Alloy A-T6" and project.material.yield_strength == 275.0

        assert dlg.select("Test Alloy B (no modulus)")                            # greyed: cannot apply
        assert not dlg.assign_btn.isEnabled() and "no elastic modulus" in dlg.note.text()

        dlg.search.setText("6063")
        visible = [it.text(0) for it in dlg._leaves() if not it.isHidden()]
        assert visible == ["Aluminum 6063-T6"]
        dlg.search.setText("cast iron")
        assert [it.text(0) for it in dlg._leaves() if not it.isHidden()] == ["Test Cast Iron"]
        dlg.search.setText("")
        assert all(not it.isHidden() for it in dlg._leaves())
    finally:
        dlg.deleteLater()

    again = MaterialLibraryDialog(project)                     # opens on the assigned material
    try:
        assert again.entry().name == "Test Alloy A-T6" and "Test Alloy A-T6" in again.current.text()
    finally:
        again.deleteLater()


def test_custom_materials_are_listed(app, project):
    from fea.gui.dialogs import MaterialLibraryDialog

    project.custom_materials.append(Material("My alloy", E=150e3, nu=0.3, yield_strength=420))
    dlg = MaterialLibraryDialog(project)
    try:
        assert list(_tree(dlg)) == [dlg.BUILT_IN, dlg.CUSTOM]                 # no SolidWorks libraries here
        assert dlg.select("My alloy", dlg.CUSTOM)
        assert not dlg.bodies_btn.isEnabled()                                  # no model yet
    finally:
        dlg.deleteLater()
