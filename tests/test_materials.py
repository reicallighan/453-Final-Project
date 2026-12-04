"""Tests for the linear-elastic material library (fea.materials)."""

import warnings

import pytest

from fea.cli import main
from fea.materials import (
    MATERIAL_LIBRARY,
    STRESS_UNITS,
    Material,
    get_material,
    list_materials,
    material_table,
)


@pytest.mark.parametrize("name", list(MATERIAL_LIBRARY))
def test_library_entries_are_physical(name):
    m = MATERIAL_LIBRARY[name]
    assert m.name == name
    assert 40e3 <= m.E <= 250e3          # metals: ~45 GPa (Mg) .. ~210 GPa (steel), in MPa
    assert 0.2 <= m.nu < 0.5
    assert 0 < m.yield_strength < m.E / 100
    assert m.G == pytest.approx(m.E / (2 * (1 + m.nu)), rel=1e-12)


@pytest.mark.parametrize(
    "query, expected_E, expected_nu, expected_sy, expected_G",
    [
        ("Structural Steel ASTM A36", 200_000, 0.26, 250, 79_365.08),
        ("Aluminum 6061-T6", 68_900, 0.33, 276, 25_902.26),
        ("Titanium Ti-6Al-4V", 113_800, 0.342, 880, 42_399.40),
    ],
)
def test_known_values(query, expected_E, expected_nu, expected_sy, expected_G):
    m = get_material(query)
    assert (m.E, m.nu, m.yield_strength) == (expected_E, expected_nu, expected_sy)
    assert m.G == pytest.approx(expected_G, abs=0.01)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("a36", "Structural Steel ASTM A36"),
        ("6061", "Aluminum 6061-T6"),
        ("al 6061-t6", "Aluminum 6061-T6"),
        ("ALUMINUM 7075 T6", "Aluminum 7075-T6"),
        ("ti6al4v", "Titanium Ti-6Al-4V"),
        ("304", "Stainless Steel 304"),
        ("ss 304", "Stainless Steel 304"),
        ("aluminium 2024", "Aluminum 2024-T3"),
        ("steel 1018", "Steel AISI 1018"),
        ("brass", "Brass C26000"),
    ],
)
def test_lookup_is_forgiving(query, expected):
    assert get_material(query).name == expected


def test_lookup_errors():
    with pytest.raises(KeyError, match="available"):
        get_material("unobtainium")
    with pytest.raises(ValueError, match="ambiguous"):
        get_material("aluminum")          # 3 aluminum alloys
    with pytest.raises(KeyError):
        get_material("  ")


def test_get_material_passes_material_through():
    m = Material("x", E=1000, nu=0.3, yield_strength=10)
    assert get_material(m) is m


def test_list_materials():
    names = list_materials()
    assert len(names) == len(MATERIAL_LIBRARY) == 10
    assert "Steel AISI 1018" in names


def test_custom_material_computes_G():
    m = Material("My alloy", E=150e3, nu=0.3, yield_strength=420, description="test")
    assert m.G == pytest.approx(150e3 / 2.6)
    assert m.bulk_modulus == pytest.approx(150e3 / (3 * 0.4))
    assert m.lame_lambda == pytest.approx(150e3 * 0.3 / (1.3 * 0.4))


def test_custom_material_consistent_G_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = Material("steel", E=200e3, nu=0.3, yield_strength=250, G=200e3 / 2.6 * 1.01)
    assert m.G == pytest.approx(200e3 / 2.6 * 1.01)


def test_custom_material_inconsistent_G_warns():
    with pytest.warns(UserWarning, match="isotropic"):
        m = Material("steel", E=200e3, nu=0.3, yield_strength=250, G=80e3)  # handbook G, ~4% off
    assert m.G == 80e3          # user's value is kept


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(E=0, nu=0.3, yield_strength=100),
        dict(E=-1, nu=0.3, yield_strength=100),
        dict(E=1e5, nu=0.5, yield_strength=100),      # incompressible: K infinite
        dict(E=1e5, nu=-1.0, yield_strength=100),
        dict(E=1e5, nu=0.3, yield_strength=0),
        dict(E=1e5, nu=0.3, yield_strength=100, G=-5),
        dict(E="200", nu=0.3, yield_strength=100),
    ],
)
def test_invalid_materials_rejected(kwargs):
    with pytest.raises(ValueError):
        Material("bad", **kwargs)


def test_empty_name_rejected():
    with pytest.raises(ValueError):
        Material(" ", E=1e5, nu=0.3, yield_strength=100)


def test_material_is_immutable():
    m = get_material("A36")
    with pytest.raises(AttributeError):
        m.E = 1.0


def test_unit_conversion():
    m = get_material("A36")
    gpa = m.in_units("GPa")
    assert gpa["E"] == pytest.approx(200.0)
    assert gpa["yield_strength"] == pytest.approx(0.25)
    assert gpa["nu"] == 0.26
    assert m.in_units("pa")["E"] == pytest.approx(200e9)
    assert m.in_units("ksi")["yield_strength"] == pytest.approx(36.26, abs=0.01)  # A36 = 36 ksi
    assert m.in_units("psi")["E"] == pytest.approx(29.0e6, rel=1e-3)               # 29,000 ksi
    with pytest.raises(ValueError, match="unit"):
        m.in_units("furlongs")
    assert set(STRESS_UNITS) == {"Pa", "kPa", "MPa", "GPa", "psi", "ksi"}


def test_material_table():
    text = material_table()
    lines = text.splitlines()
    assert lines[0].startswith("Material") and "E (MPa)" in lines[0] and "Yield (MPa)" in lines[0]
    assert len(lines) == 2 + len(MATERIAL_LIBRARY)
    assert "200,000" in text and "79,365" in text and "e+" not in text
    gpa = material_table("gpa", [get_material("6061")])
    assert "E (GPa)" in gpa and "68.9" in gpa and "0.276" in gpa
    assert len(gpa.splitlines()) == 3


def test_top_level_exports():
    import fea

    assert fea.get_material("A36") is MATERIAL_LIBRARY["Structural Steel ASTM A36"]
    assert fea.Material is Material


def test_cli_materials(capsys):
    assert main(["materials"]) == 0
    out = capsys.readouterr().out
    for name in MATERIAL_LIBRARY:
        assert name in out
    assert main(["materials", "7075", "--units", "ksi"]) == 0
    out = capsys.readouterr().out
    assert "Aluminum 7075-T6" in out and "E (ksi)" in out and "A36" not in out


def test_cli_materials_unknown(capsys):
    assert main(["materials", "unobtainium"]) == 1
    assert "unknown material" in capsys.readouterr().err
