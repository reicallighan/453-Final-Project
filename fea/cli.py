"""Command-line interface: ``python -m fea <command> ...``.

Commands
--------
info FILE      import a mesh / geometry through Gmsh, print a summary and a quality report
mesh FILE -o   generate (or re-generate) a mesh from geometry and write it to a .msh file
gui [FILE]     open the Gmsh graphical user interface
plot FILE      draw the mesh with matplotlib (window, or PNG with -o)
app [FILE]     start the graphical FEA app (model view, fixtures, loads, materials, mesh)
materials      list the built-in material library (E, nu, G, yield strength)
version        print fea / gmsh / numpy / python versions

Run ``python -m fea <command> -h`` for the options of each command.
"""

from __future__ import annotations

import argparse
import sys
import traceback
import warnings
from collections.abc import Sequence
from pathlib import Path

__all__ = ["main", "build_parser"]

_PROG = "python -m fea"


# --------------------------------------------------------------------------- helpers
def _parse_opt(text: str) -> tuple[str, float | str]:
    """Parse ``NAME=VALUE`` (value -> float if possible, else string)."""
    name, sep, value = text.partition("=")
    name = name.strip()
    if not sep or not name:
        raise argparse.ArgumentTypeError(
            f"expected NAME=VALUE (e.g. Mesh.Algorithm=6), got {text!r}")
    value = value.strip()
    try:
        return name, float(value)
    except ValueError:
        return name, value


def _add_import_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("file", metavar="FILE",
                   help="mesh (.msh, .unv, .bdf, .vtk, .mesh, .med, ...) or geometry "
                        "(.geo, .step, .brep, ...) file")
    p.add_argument("--dim", type=int, choices=(1, 2, 3), default=None,
                   help="dimension to mesh when generating (default: model dimension)")
    p.add_argument("--order", type=int, choices=(1, 2, 3), default=None,
                   help="element order (2 -> tri6/tet10/quad9 ...)")
    p.add_argument("--size", type=float, default=None, metavar="H",
                   help="maximum element size (sets Mesh.MeshSizeMax) when generating")
    p.add_argument("--opt", type=_parse_opt, action="append", default=[], metavar="NAME=VALUE",
                   help="any Gmsh option, e.g. --opt Mesh.Algorithm=6 "
                        "--opt Geometry.OCCTargetUnit=M (repeatable)")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="show Gmsh output and full tracebacks on errors")


def _load_kwargs(args: argparse.Namespace) -> dict:
    return dict(dim=args.dim, order=args.order, mesh_size=args.size,
                options=dict(args.opt) or None, verbose=args.verbose)


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser for ``python -m fea``."""
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="MEGN453 FEA solver -- Gmsh access and mesh import tools.",
        epilog="examples:\n"
               f"  {_PROG} info examples/geometry/plate_with_hole.geo\n"
               f"  {_PROG} mesh examples/geometry/block_3d.geo -o block.msh --order 2\n"
               f"  {_PROG} plot examples/geometry/cantilever_quad.geo -o beam.png\n"
               f"  {_PROG} gui examples/geometry/plate_with_hole.geo\n"
               f"  {_PROG} materials --units GPa",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("info", help="import a mesh and print summary + quality check",
                       description="Import FILE through Gmsh (meshing it first if it only "
                                   "contains geometry) and print mesh.summary() and mesh.check().")
    _add_import_options(p)
    p.add_argument("--no-fix-orientation", dest="fix_orientation", action="store_false",
                   help="keep Gmsh's element orientation (report inverted elements instead)")

    p = sub.add_parser("mesh", help="generate a mesh from geometry and write it",
                       description="Generate (or re-generate) the mesh of FILE and write it "
                                   "to OUT in Gmsh MSH format.")
    _add_import_options(p)
    p.add_argument("-o", "--output", required=True, metavar="OUT", help="output .msh file")
    p.add_argument("--msh-version", type=float, choices=(4.1, 2.2), default=4.1,
                   help="MSH file format version (default 4.1)")
    p.add_argument("--binary", action="store_true", help="write binary MSH")

    p = sub.add_parser("gui", help="open the Gmsh graphical interface",
                       description="Open the Gmsh GUI (optionally with FILE loaded). "
                                   "Blocks until the window is closed.")
    p.add_argument("file", metavar="FILE", nargs="?", default=None)
    p.add_argument("--verbose", "-v", action="store_true", help="full tracebacks on errors")

    p = sub.add_parser("plot", help="plot a mesh with matplotlib",
                       description="Import FILE and draw it (domain elements plus boundary "
                                   "physical groups).")
    _add_import_options(p)
    p.add_argument("-o", "--output", default=None, metavar="OUT.png",
                   help="save the figure (dpi 150) instead of opening a window")
    p.add_argument("--labels", action="store_true", help="annotate node and element tags")

    p = sub.add_parser("app", help="start the FEA graphical interface",
                       description="Open the MEGN453 FEA app: view the model, add fixtures and "
                                   "loads, assign a material and mesh. FILE may be a STEP, IGES, "
                                   "SolidWorks part, STL, .geo or .msh file.")
    p.add_argument("file", metavar="FILE", nargs="?", default=None)
    p.add_argument("--verbose", "-v", action="store_true", help="full tracebacks on errors")

    p = sub.add_parser("materials", help="list the built-in material library",
                       description="Print E, Poisson's ratio, G and yield strength of the "
                                   "built-in materials, or of one material (NAME may be any "
                                   "unique fragment of its name, e.g. 6061).")
    p.add_argument("name", metavar="NAME", nargs="?", default=None,
                   help="show only this material")
    p.add_argument("--units", default="MPa", choices=("Pa", "kPa", "MPa", "GPa", "psi", "ksi"),
                   help="stress unit for the table (default MPa)")
    p.add_argument("--verbose", "-v", action="store_true", help=argparse.SUPPRESS)

    p = sub.add_parser("verify", help="solve benchmark problems and compare with hand calculations",
                       description="Solve the verification benchmarks (axial bar, cantilever, plate "
                                   "with a hole, thick cylinder, thermal stress, enforced displacement, "
                                   "self-weight, bearing load) the way the app does and compare each "
                                   "result with its textbook value. Exit code 1 if any check fails.")
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="print the checks as JSON")
    fmt.add_argument("--markdown", action="store_true", help="print a Markdown table")
    p.add_argument("--verbose", "-v", action="store_true", help="full tracebacks on errors")

    p = sub.add_parser("version", help="print versions")
    p.add_argument("--verbose", "-v", action="store_true", help=argparse.SUPPRESS)
    return parser


# --------------------------------------------------------------------------- commands
def _cmd_info(args: argparse.Namespace) -> int:
    from fea.mesh.gmsh_io import load_mesh

    mesh = load_mesh(args.file, fix_orientation=args.fix_orientation, **_load_kwargs(args))
    print(mesh.summary())
    print()
    print(mesh.check())
    return 0


def _cmd_mesh(args: argparse.Namespace) -> int:
    from fea.mesh.gmsh_io import GEOMETRY_FILE_EXTENSIONS, load_mesh, write_msh
    from fea.mesh.session import gmsh_session

    out = Path(args.output).expanduser()
    if out.suffix.lower() != ".msh":
        raise ValueError(f"output must be a .msh file, got {out.name!r}")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep one Gmsh session open around load_mesh (it re-uses it) so the generated
    # model is still current when we write it with the requested format options.
    with gmsh_session(verbose=args.verbose):
        # Geometry files are always (re-)meshed; mesh files are only re-meshed if they
        # contain no elements, so `mesh in.msh -o out.msh --msh-version 2.2` converts.
        generate = True if Path(args.file).suffix.lower() in GEOMETRY_FILE_EXTENSIONS else None
        mesh = load_mesh(args.file, generate=generate, **_load_kwargs(args))
        written = write_msh(out, version=args.msh_version, binary=args.binary)
    print(mesh.summary())
    print()
    print(f"wrote {written}  (MSH {args.msh_version}{', binary' if args.binary else ''})")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    from fea.mesh.gmsh_io import open_gui

    return int(open_gui(args.file, wait=True) or 0)


def _cmd_plot(args: argparse.Namespace) -> int:
    from fea.mesh.gmsh_io import load_mesh

    mesh = load_mesh(args.file, **_load_kwargs(args))
    if args.output:
        import matplotlib
        matplotlib.use("Agg")       # no window needed when saving
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from exc
    from fea.mesh.plotting import plot_mesh

    ax = plot_mesh(mesh, node_labels=args.labels, element_labels=args.labels)
    if args.output:
        out = Path(args.output).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(out, dpi=150)
        plt.close(ax.figure)
        print(f"wrote {out}")
    else:
        plt.show()
    return 0


def _cmd_app(args: argparse.Namespace) -> int:
    from fea.gui import run

    return int(run(args.file) or 0)


def _cmd_materials(args: argparse.Namespace) -> int:
    from fea.materials import get_material, material_table

    mats = None if args.name is None else [get_material(args.name)]
    print(material_table(args.units, mats))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    import json

    from fea.verification import format_table, markdown_table, run_all

    quiet = args.json or args.markdown
    checks = run_all(None if quiet else lambda i, n, name: print(f"[{i + 1}/{n}] {name.replace('_', ' ')}",
                                                                 file=sys.stderr, flush=True))
    if args.json:
        print(json.dumps([c.as_dict() for c in checks], indent=2, ensure_ascii=False))
    elif args.markdown:
        print(markdown_table(checks))
    else:
        print(format_table(checks))
    return 0 if all(c.passed for c in checks) else 1


def _cmd_version(args: argparse.Namespace) -> int:
    import platform

    import numpy as np

    import fea
    from fea.mesh.session import gmsh_version

    print(f"fea     {getattr(fea, '__version__', 'unknown')}")
    print(f"gmsh    {gmsh_version()}")
    print(f"numpy   {np.__version__}")
    print(f"python  {platform.python_version()}  ({sys.executable})")
    return 0


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """Print warnings as one plain line ('warning: ...') instead of file:line: Category."""
    print(f"warning: {message}", file=sys.stderr if file is None else file)


_COMMANDS = {"info": _cmd_info, "mesh": _cmd_mesh, "gui": _cmd_gui, "plot": _cmd_plot,
             "app": _cmd_app, "materials": _cmd_materials, "verify": _cmd_verify, "version": _cmd_version}


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``python -m fea``. Returns the process exit code.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments without the program name (default: ``sys.argv[1:]``).

    Returns
    -------
    int
        0 on success, 1 on a handled error (one-line message on stderr; full traceback
        with ``--verbose``), 2 on a usage error (argparse).
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command is None:
        parser.print_help()
        return 2
    from fea.mesh.session import GmshError

    verbose = getattr(args, "verbose", False)
    try:
        with warnings.catch_warnings():      # restores warnings.showwarning on exit
            if not verbose:
                warnings.showwarning = _show_warning
            return _COMMANDS[args.command](args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except (FileNotFoundError, GmshError, ValueError, KeyError, ImportError) as exc:
        if verbose:
            traceback.print_exc()
        # KeyError's str() adds quotes around the message; show the plain text
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: {type(exc).__name__}: {msg}", file=sys.stderr)
        return 1

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
