"""Command line interface: fea.cli.main (python -m fea ...). The Gmsh GUI is never launched."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import gmsh
import numpy as np
import pytest

import fea
import fea.cli as cli
import fea.mesh.gmsh_io as gmsh_io
from fea.mesh.gmsh_io import load_mesh, open_gui


class FakePopen:
    """Stand-in for subprocess.Popen that records the command instead of running it."""

    calls: list = []
    returncode_to_report = 0

    def __init__(self, args, *a, **kw):
        self.args = args
        self.kwargs = kw
        self.returncode = None
        self.pid = 12345
        self.stdout = self.stderr = self.stdin = None
        FakePopen.calls.append(list(args) if not isinstance(args, str) else [args])

    def poll(self):
        self.returncode = FakePopen.returncode_to_report
        return self.returncode

    def wait(self, timeout=None):
        return self.poll()

    def communicate(self, input=None, timeout=None):
        self.poll()
        return (None, None)

    def kill(self):
        pass

    terminate = kill

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def no_gui(monkeypatch):
    """Intercept every way the GUI could be started (separate process or in-process FLTK)."""
    FakePopen.calls = []
    FakePopen.returncode_to_report = 0
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    for name in ("Popen",):
        if hasattr(gmsh_io, name):
            monkeypatch.setattr(gmsh_io, name, FakePopen)
    # subprocess.run / subprocess.call use the (patched) module-level subprocess.Popen internally

    def _forbidden(*a, **k):
        raise AssertionError("the in-process Gmsh GUI must never be started by the tests")

    monkeypatch.setattr(gmsh.fltk, "initialize", _forbidden)
    monkeypatch.setattr(gmsh.fltk, "run", _forbidden)
    return FakePopen


# ------------------------------------------------------------------ info
def test_info_prints_summary(cfg, capsys):
    path = cfg.DATA_DIR / "mixed_2d_v22.msh"
    assert cli.main(["info", str(path)]) == 0
    out = capsys.readouterr().out
    for token in ("tri3", "quad4", "line2", "fixed", "load", "domain", "corner"):
        assert token in out
    assert "6" in out


def test_info_report_not_ok_still_returns_zero(cfg, capsys):
    path = cfg.DATA_DIR / "mixed_2d_v22.msh"
    assert cli.main(["info", str(path), "--no-fix-orientation"]) == 0
    assert "tri3" in capsys.readouterr().out


def test_info_on_geo_with_options(square_geo, capsys):
    p = square_geo(lc=0.3)
    assert cli.main(["info", str(p), "--opt", "Mesh.RecombineAll=1", "--size", "0.25"]) == 0
    assert "quad4" in capsys.readouterr().out


def test_info_order(square_geo, capsys):
    assert cli.main(["info", str(square_geo(lc=0.4)), "--order", "2"]) == 0
    assert "tri6" in capsys.readouterr().out


def test_info_dim(square_geo, capsys):
    assert cli.main(["info", str(square_geo(lc=0.4)), "--dim", "1"]) == 0
    out = capsys.readouterr().out
    assert "line2" in out and "tri3" not in out


@pytest.mark.parametrize("cmd", ["info", "plot", "mesh"])
def test_missing_file_returns_1_with_message(cmd, tmp_path, capsys):
    argv = [cmd, str(tmp_path / "missing.msh")]
    if cmd == "mesh":
        argv += ["-o", str(tmp_path / "out.msh")]
    if cmd == "plot":
        argv += ["-o", str(tmp_path / "out.png")]
    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert "missing.msh" in captured.err
    assert "Traceback" not in captured.err
    assert not gmsh.isInitialized()


def test_bad_geo_returns_1(write_geo, cfg, capsys):
    p = write_geo(cfg.BAD_GEO_TEXT, name="bad.geo")
    assert cli.main(["info", str(p)]) == 1
    err = capsys.readouterr().err
    assert err.strip() and "Traceback" not in err


def test_unsupported_format_returns_1(write_geo, capsys):
    p = write_geo("*NODE\n", name="part.inp")
    assert cli.main(["info", str(p)]) == 1
    assert capsys.readouterr().err.strip()


def test_verbose_shows_traceback(tmp_path, capsys):
    assert cli.main(["info", str(tmp_path / "missing.msh"), "--verbose"]) == 1
    captured = capsys.readouterr()
    assert "Traceback" in captured.err + captured.out


def test_info_string_option_value(write_cad, capsys):
    """--opt values that are not numbers are passed as strings (here: STEP unit conversion)."""
    step = write_cad("box.step", kind="box")
    assert cli.main(["info", str(step), "--opt", "Geometry.OCCTargetUnit=M"]) == 0
    assert "tet4" in capsys.readouterr().out


# ------------------------------------------------------------------ mesh
@pytest.mark.parametrize("version", ["4.1", "2.2"])
def test_mesh_writes_loadable_file(version, square_geo, tmp_path, capsys, geom):
    src = square_geo(lc=0.3)
    out = tmp_path / f"out_{version}.msh"
    assert cli.main(["mesh", str(src), "-o", str(out), "--msh-version", version]) == 0
    assert out.is_file()
    assert out.read_text().splitlines()[1].split()[0] == version
    m = load_mesh(out)
    assert m.dim == 2 and m.n_elements > 0
    assert geom.domain_measure(m) == pytest.approx(1.0, rel=1e-12)
    assert "left" in m.group_names()
    assert capsys.readouterr().out.strip()  # prints a summary


def test_mesh_binary_and_order(square_geo, tmp_path):
    out = tmp_path / "bin.msh"
    assert cli.main(["mesh", str(square_geo(lc=0.4)), "-o", str(out), "--binary", "--order", "2"]) == 0
    with open(out, "rb") as fh:
        head = fh.read(40).split(b"\n")
    assert head[1].split()[:2] == [b"4.1", b"1"]
    assert "tri6" in load_mesh(out).element_types


def test_mesh_size_option(square_geo, tmp_path):
    src = square_geo(lc=0.5)
    a, b = tmp_path / "a.msh", tmp_path / "b.msh"
    assert cli.main(["mesh", str(src), "-o", str(a)]) == 0
    assert cli.main(["mesh", str(src), "-o", str(b), "--size", "0.1"]) == 0
    assert load_mesh(b).n_elements > load_mesh(a).n_elements


def test_mesh_output_path_with_spaces(square_geo, tmp_path):
    out = tmp_path / "out dir" / "my mesh.msh"
    out.parent.mkdir()
    assert cli.main(["mesh", str(square_geo(lc=0.4, subdir="in dir")), "-o", str(out)]) == 0
    assert load_mesh(out).n_elements > 0


# ------------------------------------------------------------------ plot
def test_plot_writes_png(cfg, tmp_path):
    out = tmp_path / "mesh.png"
    assert cli.main(["plot", str(cfg.DATA_DIR / "mixed_2d_v22.msh"), "-o", str(out)]) == 0
    assert out.is_file()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_geo_with_labels(square_geo, tmp_path):
    out = tmp_path / "labels.png"
    assert cli.main(["plot", str(square_geo(lc=0.5)), "-o", str(out), "--labels"]) == 0
    assert out.stat().st_size > 1000


def test_plot_without_output_calls_show(cfg, monkeypatch):
    import matplotlib.pyplot as plt

    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(True))
    assert cli.main(["plot", str(cfg.DATA_DIR / "mixed_2d_v22.msh")]) == 0
    assert shown


# ------------------------------------------------------------------ version
def test_version_prints_versions(capsys):
    assert cli.main(["version"]) == 0
    out = capsys.readouterr().out
    assert gmsh.__version__ in out
    assert np.__version__ in out
    assert fea.__version__ in out
    assert "%d.%d" % sys.version_info[:2] in out


# ------------------------------------------------------------------ gui (mocked)
def _gui_cmd(no_gui):
    assert len(no_gui.calls) == 1, no_gui.calls
    return no_gui.calls[0]


def test_gui_command_opens_file(no_gui, square_geo):
    p = square_geo()
    assert cli.main(["gui", str(p)]) == 0
    cmd = _gui_cmd(no_gui)
    assert cmd[0] == sys.executable
    assert cmd[1] == "-c"
    assert "gmsh" in cmd[2] and "initialize" in cmd[2]
    assert Path(cmd[-1]).resolve() == p.resolve()


def test_gui_command_without_file(no_gui):
    assert cli.main(["gui"]) == 0
    cmd = _gui_cmd(no_gui)
    assert cmd[0] == sys.executable and len(cmd) == 3


def test_gui_missing_file_returns_1(no_gui, tmp_path, capsys):
    assert cli.main(["gui", str(tmp_path / "nope.geo")]) == 1
    assert no_gui.calls == []
    assert capsys.readouterr().err.strip()


def test_open_gui_wait_returns_exit_code(no_gui, square_geo):
    no_gui.returncode_to_report = 3
    assert open_gui(square_geo(), wait=True) == 3
    assert len(no_gui.calls) == 1


def test_open_gui_no_wait_returns_process(no_gui, square_geo):
    proc = open_gui(str(square_geo()), wait=False)
    assert isinstance(proc, FakePopen)
    assert proc.args[0] == sys.executable


def test_open_gui_missing_path(no_gui, tmp_path):
    with pytest.raises(FileNotFoundError):
        open_gui(tmp_path / "missing.msh")
    assert no_gui.calls == []


def test_open_gui_path_with_spaces(no_gui, square_geo):
    p = square_geo(name="has spaces.geo", subdir="dir with spaces")
    open_gui(p)
    assert Path(_gui_cmd(no_gui)[-1]).resolve() == p.resolve()


# ------------------------------------------------------------------ python -m fea
@pytest.mark.slow
def test_python_m_fea_version_subprocess(cfg, tmp_path):
    res = subprocess.run([sys.executable, "-m", "fea", "version"], cwd=str(cfg.ROOT),
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert gmsh.__version__ in res.stdout


@pytest.mark.slow
def test_python_m_fea_info_subprocess(cfg):
    res = subprocess.run([sys.executable, "-m", "fea", "info", str(cfg.DATA_DIR / "mixed_2d_v41.msh")],
                         cwd=str(cfg.ROOT), capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    assert "quad4" in res.stdout
