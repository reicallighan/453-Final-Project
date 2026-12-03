"""Import the example geometries through Gmsh and show how to use the Mesh object.

Run from the project root:

    python examples/import_mesh_demo.py            # print summaries
    python examples/import_mesh_demo.py --plot     # ...and save PNGs to examples/output/
    python examples/import_mesh_demo.py --order 2  # quadratic elements (tri6 / tet10)

Everything printed here is what the solver will use later: node coordinates,
element connectivity (0-based indices into the node array) and the node / element
sets of the physical groups, which is where boundary conditions and loads go.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:          # run without `pip install -e .`
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from fea.mesh.gmsh_io import load_mesh  # noqa: E402

GEOMETRY = HERE / "geometry"
OUTPUT = HERE / "output"


def demo_plate(order: int | None) -> object:
    """2D plate with a hole: get BC node sets and boundary edges."""
    mesh = load_mesh(GEOMETRY / "plate_with_hole.geo", order=order)
    print(mesh.summary())
    print()
    print(mesh.check())

    xy = mesh.coordinates()                  # (N, 2) for a planar 2D mesh
    print(f"\ncoordinates(): shape {xy.shape}")

    # Domain elements (all triangles of the plate)
    tri = mesh.domain_blocks()[0]
    print(f"domain block '{tri.name}': connectivity {tri.connectivity.shape}, "
          f"first element nodes {tri.connectivity[0].tolist()}")

    # Node set of a boundary -> e.g. fix ux = uy = 0 on these nodes
    left = mesh.group_nodes("left")
    print(f"'left' has {left.size} nodes, all at x = {np.unique(xy[left, 0])}")

    # Edge elements of a boundary -> e.g. integrate a traction over these edges
    for block in mesh.group_elements("right"):
        lengths = np.linalg.norm(xy[block.connectivity[:, 1]] - xy[block.connectivity[:, 0]],
                                 axis=1)
        print(f"'right' edges: {len(block)} x {block.name}, total length {lengths.sum():.3f} mm")

    hole = mesh.group_nodes("hole")
    r = np.linalg.norm(xy[hole] - [50.0, 25.0], axis=1)
    print(f"'hole' nodes: {hole.size}, radius min/max {r.min():.4f} / {r.max():.4f} mm")
    return mesh


def demo_cantilever(order: int | None) -> object:
    """Structured quad mesh: a single tip node for a point load."""
    mesh = load_mesh(GEOMETRY / "cantilever_quad.geo", order=order)
    print(mesh.summary())
    print()
    print(mesh.check())
    tip = mesh.group_nodes("tip_top")
    print(f"\n'tip_top' node index {tip.tolist()} (Gmsh tag {mesh.node_tags[tip].tolist()}) "
          f"at {mesh.coordinates()[tip].tolist()}")
    print(f"'fixed' nodes: {mesh.group_nodes('fixed').size}, "
          f"'tip' nodes: {mesh.group_nodes('tip').size}")
    return mesh


def demo_block(order: int | None) -> object:
    """3D block: surface groups give the faces to fix / load."""
    mesh = load_mesh(GEOMETRY / "block_3d.geo", order=order)
    print(mesh.summary())
    print()
    print(mesh.check())
    xyz = mesh.coordinates()                 # (N, 3)
    vol = mesh.domain_blocks()[0]
    print(f"\ndomain block '{vol.name}' ({vol.etype.gmsh_name}): {len(vol)} elements, "
          f"{vol.num_nodes} nodes each")
    volume = np.abs(mesh.signed_measures(vol)).sum()
    exact = 100 * 40 * 20 - np.pi * 6**2 * 20
    print(f"volume of the tets: {volume:.1f} mm^3 vs exact {exact:.1f} mm^3 "
          f"({100 * (volume - exact) / exact:+.2f} %, the hole is faceted)")
    for name in ("fixed", "load"):
        faces = mesh.group_elements(name)
        n_faces = sum(len(b) for b in faces)
        nodes = mesh.group_nodes(name)
        print(f"'{name}': {n_faces} faces ({', '.join(b.name for b in faces)}), "
              f"{nodes.size} nodes at x = {np.unique(xyz[nodes, 0])}")
    return mesh


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot", action="store_true",
                        help=f"save a PNG of each mesh to {OUTPUT}")
    parser.add_argument("--order", type=int, choices=(1, 2), default=None,
                        help="element order (default: as meshed, i.e. 1)")
    args = parser.parse_args(argv)

    meshes = {}
    for name, demo in (("plate_with_hole", demo_plate), ("cantilever_quad", demo_cantilever),
                       ("block_3d", demo_block)):
        print("=" * 78)
        meshes[name] = demo(args.order)
        print()

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from fea.mesh.plotting import plot_mesh

        OUTPUT.mkdir(parents=True, exist_ok=True)
        for name, mesh in meshes.items():
            ax = plot_mesh(mesh)
            out = OUTPUT / f"{name}.png"
            ax.figure.savefig(out, dpi=150)
            plt.close(ax.figure)
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
