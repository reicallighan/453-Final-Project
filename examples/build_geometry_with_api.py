"""Build geometry with the Gmsh Python API, mesh it, and convert it to a Mesh.

This is the alternative to writing a .geo file: everything is done from Python with
``gmsh.model.occ`` (the OpenCASCADE kernel). The part is an L-shaped bracket
(units: millimetres) with a bolt hole:

        y
    100 +------+               "fixed": top edge of the vertical arm (y = 100)
        |      |
        |  o   |  <- hole, r = 6, at (15, 70)
        |      |
     30 |      +------------+
        |                   |  "load": end of the horizontal arm (x = 100)
      0 +-------------------+--> x
        0     30           100

Run from the project root:

    python examples/build_geometry_with_api.py              # linear triangles
    python examples/build_geometry_with_api.py --order 2    # tri6
    python examples/build_geometry_with_api.py --size 2.5 --plot

Outputs go to examples/output/ (l_bracket.msh, and l_bracket.png with --plot).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:          # run without `pip install -e .`
    sys.path.insert(0, str(ROOT))

from fea.mesh.gmsh_io import from_gmsh_model, load_mesh, write_msh  # noqa: E402
from fea.mesh.session import gmsh_session  # noqa: E402

OUTPUT = HERE / "output"

L, T = 100.0, 30.0          # arm length and arm thickness [mm]
HOLE_X, HOLE_Y, HOLE_R = 15.0, 70.0, 6.0


def build_l_bracket(gmsh, size: float) -> None:
    """Create the bracket geometry and physical groups in the current Gmsh model."""
    occ = gmsh.model.occ
    gmsh.model.add("l_bracket")

    horizontal = occ.addRectangle(0, 0, 0, L, T)
    vertical = occ.addRectangle(0, 0, 0, T, L)
    # Boolean operations return (list of (dim, tag) results, mapping); the inputs are deleted.
    fused, _ = occ.fuse([(2, horizontal)], [(2, vertical)])
    hole = occ.addDisk(HOLE_X, HOLE_Y, 0, HOLE_R, HOLE_R)
    cut, _ = occ.cut(fused, [(2, hole)])
    assert len(cut) == 1, cut
    bracket = cut[0][1]
    occ.synchronize()                    # REQUIRED before using gmsh.model.* on OCC entities

    # Select boundary curves by bounding box. OCC boxes are padded by ~1e-7, so use eps.
    eps = 1e-3
    fixed = gmsh.model.getEntitiesInBoundingBox(-eps, L - eps, -eps, T + eps, L + eps, eps, 1)
    load = gmsh.model.getEntitiesInBoundingBox(L - eps, -eps, -eps, L + eps, T + eps, eps, 1)
    hole_curves = gmsh.model.getEntitiesInBoundingBox(
        HOLE_X - HOLE_R - eps, HOLE_Y - HOLE_R - eps, -eps,
        HOLE_X + HOLE_R + eps, HOLE_Y + HOLE_R + eps, eps, 1)
    assert len(fixed) == 1 and len(load) == 1 and len(hole_curves) == 1, (fixed, load, hole_curves)

    # Physical groups: the domain AND every boundary that gets a BC or load.
    gmsh.model.addPhysicalGroup(2, [bracket], name="bracket")
    gmsh.model.addPhysicalGroup(1, [t for _, t in fixed], name="fixed")
    gmsh.model.addPhysicalGroup(1, [t for _, t in load], name="load")
    gmsh.model.addPhysicalGroup(1, [t for _, t in hole_curves], name="hole")

    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size / 4)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 24)   # refine the hole


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an L-bracket with gmsh.model.occ")
    parser.add_argument("--size", type=float, default=5.0, help="max element size [mm]")
    parser.add_argument("--order", type=int, choices=(1, 2), default=1, help="element order")
    parser.add_argument("--plot", action="store_true", help="save examples/output/l_bracket.png")
    args = parser.parse_args(argv)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    msh_path = OUTPUT / "l_bracket.msh"

    with gmsh_session() as gmsh:          # initializes Gmsh and always finalizes it
        build_l_bracket(gmsh, args.size)
        gmsh.model.mesh.generate(2)
        if args.order == 2:
            gmsh.model.mesh.setOrder(2)    # line3 / tri6
        mesh = from_gmsh_model(source="gmsh.model.occ: l_bracket")
        # Saved with Gmsh defaults (Mesh.SaveAll=0): only elements in physical groups.
        # That is fine here because every boundary we need is a physical group.
        write_msh(msh_path)

    print(mesh.summary())
    print()
    print(mesh.check())
    print(f"\nwrote {msh_path}")

    # Read the file back to show that the physical groups survive the round trip.
    again = load_mesh(msh_path)
    print(f"re-imported: {again!r}")
    for name in ("fixed", "load", "hole"):
        print(f"  {name:6s}: {again.group_nodes(name).size:4d} nodes, "
              f"{sum(len(b) for b in again.group_elements(name)):4d} edges")
    n_edges = {m: sum(len(b) for b in m.blocks_of_dim(1)) for m in (mesh, again)}
    print(f"  boundary edges in memory: {n_edges[mesh]}, in the file: {n_edges[again]} "
          "(Mesh.SaveAll=0 saves only edges that belong to a physical group)")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from fea.mesh.plotting import plot_mesh

        ax = plot_mesh(mesh, title=f"L-bracket ({mesh.n_nodes:,} nodes, "
                                   f"{', '.join(f'{len(b):,} {b.name}' for b in mesh.domain_blocks())})")
        png = OUTPUT / "l_bracket.png"
        ax.figure.savefig(png, dpi=150)
        plt.close(ax.figure)
        print(f"wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
