"""Supports and loads on the example geometries.

Run from the project root:

    python examples/load_case_demo.py

1. Cantilever (2D, thickness 10 mm): left edge clamped, 500 N down at the tip
   corner, 2 MPa downward shear traction on the tip edge.
2. Plate with a hole: left edge on rollers (x fixed) plus one corner pinned in y,
   20 MPa tension on the right edge, 5 MPa internal pressure in the hole.
3. 3D block: x=0 face clamped, 5 MPa pressure on the x=100 face, and a 1 kN point
   load at a top corner picked by coordinates.

Each prints the load-case summary; the "resultant" column lets you check the
loads by hand (e.g. 2 MPa * 20 mm * 10 mm = 400 N).
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:   # run without `pip install -e .`
    sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from fea import LoadCase, load_mesh  # noqa: E402

GEOMETRY = HERE / "geometry"


def cantilever() -> LoadCase:
    mesh = load_mesh(GEOMETRY / "cantilever_quad.geo")
    lc = LoadCase(mesh, thickness=10.0, name="cantilever")
    lc.fix("fixed")                                   # clamp: ux = uy = 0
    lc.point_load((0.0, -500.0), group="tip_top")     # N
    lc.distributed_load("tip", traction=(0.0, -2.0))  # MPa on edge length * thickness
    return lc


def plate_with_hole() -> LoadCase:
    mesh = load_mesh(GEOMETRY / "plate_with_hole.geo", order=2)
    lc = LoadCase(mesh, thickness=5.0, name="plate with hole")
    lc.fix("left", "x")                               # roller support
    corner = int(np.argmin(np.linalg.norm(mesh.nodes[:, :2], axis=1)))   # node at (0, 0)
    lc.fix([corner], "y")                             # pin it in y to stop rigid motion
    lc.distributed_load("right", traction=(20.0, 0.0))
    lc.distributed_load("hole", pressure=5.0)         # pushes the hole wall outward
    return lc


def block() -> LoadCase:
    mesh = load_mesh(GEOMETRY / "block_3d.geo")
    lc = LoadCase(mesh, name="3D block")
    lc.fix("fixed")
    lc.distributed_load("load", pressure=5.0)         # 5 MPa * 800 mm^2 = 4000 N in -x
    lc.point_load((0.0, 0.0, -1000.0), at=(100.0, 40.0, 20.0))
    return lc


if __name__ == "__main__":
    for make in (cantilever, plate_with_hole, block):
        lc = make()
        print(lc.summary())
        F = lc.load_vector()
        fixed, _ = lc.constrained_dofs()
        print(f"  load vector: {F.size} entries, |F| = {np.linalg.norm(F):.4g} N; "
              f"{fixed.size} constrained / {lc.free_dofs().size} free dofs\n")
