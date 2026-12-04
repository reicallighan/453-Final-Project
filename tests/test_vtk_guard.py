"""The VTK guard keeps the app working when Windows blocks optional VTK modules."""

import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_blocked_optional_modules_get_placeholders():
    # Simulate Smart App Control blocking two optional modules, in a separate process.
    code = textwrap.dedent("""
        import builtins, importlib, sys
        sys.path.insert(0, %r)
        real = importlib.import_module
        BLOCKED = {"vtkmodules.vtkInteractionWidgets", "vtkmodules.vtkViewsContext2D"}
        def fake(name, *a, **k):
            if name in BLOCKED:
                raise ImportError("DLL load failed: An Application Control policy has blocked this file.")
            return real(name, *a, **k)
        importlib.import_module = fake
        from fea.gui import vtk_guard
        stubbed = vtk_guard.install()
        importlib.import_module = real
        assert {"vtkInteractionWidgets", "vtkViewsContext2D"} <= set(stubbed), stubbed
        from vtkmodules.vtkViewsContext2D import vtkContextInteractorStyle
        style = vtkContextInteractorStyle()          # placeholder: accepts any call
        style.SetScene(None)
        import pyvista                               # PyVista still imports and works
        mesh = pyvista.Sphere()
        assert mesh.n_points > 0
        print("OK")
    """ % str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "OK" in out.stdout


def test_install_is_harmless_when_nothing_is_blocked():
    from fea.gui import vtk_guard

    before = list(vtk_guard.stubbed)
    vtk_guard.install()
    assert vtk_guard.stubbed == before            # idempotent
