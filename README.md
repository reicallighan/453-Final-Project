# 453-Final-Project

A finite-element (FEA) solver written in Python for the MEGN453 final project.

**Stage 1 (this code): access to [Gmsh](https://gmsh.info) and import of meshes.**
You build the geometry and mesh in Gmsh (GUI, `.geo` script, STEP file or the Gmsh
Python API), and `fea.mesh` turns it into plain NumPy arrays that the solver can use:
node coordinates, element connectivity per element type, and named node / element
sets ("physical groups") for boundary conditions and loads.

```
geometry (.geo / .step / GUI / Python)  ->  Gmsh mesh  ->  fea.mesh.Mesh  ->  (solver: next stages)
```

Contents: [Setup](#setup-windows) · [Accessing Gmsh](#accessing-gmsh) ·
[Workflow](#recommended-workflow) · [Python quick start](#python-quick-start) ·
[Data model](#data-model) · [Node ordering](#node-ordering) · [CLI](#command-line-reference) ·
[Examples](#examples) · [Tests](#running-the-tests) · [Gotchas](#gmsh-gotchas-read-this) ·
[Next steps](#next-steps)

Full reference: [docs/mesh_import.md](docs/mesh_import.md).

---

## Setup (Windows)

Requires Python 3.10 or newer. In a terminal (PowerShell or cmd) at the project folder
(the path contains spaces, so keep the quotes):

```bat
cd "C:\path\to\MEGN453 Final Project FEA Solver"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`pip install -e .[dev]` works too (installs the `fea` package in editable mode plus
pytest and matplotlib). You do **not** have to install the package: every command below
works from the project folder as is.

Check that everything is there:

```bat
python -m fea version
```

```
fea     0.1.0
gmsh    4.15.2
numpy   2.5.5
python  3.15.2  (...\.venv\Scripts\python.exe)
```

If you do not activate the venv, call its interpreter directly:
`.venv\Scripts\python.exe -m fea version`. On macOS/Linux use `source .venv/bin/activate`.

## Accessing Gmsh

The `gmsh` package from PyPI is the complete Gmsh: the Python API, the OpenCASCADE CAD
kernel (STEP/IGES import, booleans) **and the graphical user interface**. Nothing else
needs to be installed.

| What you want | How |
|---|---|
| Open the Gmsh GUI | `python -m fea gui` or `python -m fea gui examples/geometry/plate_with_hole.geo` |
| ...or, with the venv active | `gmsh` / `gmsh part.geo` (the pip package puts `gmsh` on PATH) |
| Use Gmsh from Python | `import gmsh`, or better `from fea.mesh import gmsh_session` (see below) |
| Gmsh documentation | <https://gmsh.info/doc/texinfo/gmsh.html> (the tutorials `t1`...`t21` are the best start) |

`python -m fea gui` blocks until you close the Gmsh window.

## Recommended workflow

1. **Make the geometry** in the Gmsh GUI, in a `.geo` script (see
   [`examples/geometry/`](examples/geometry)), as a STEP/IGES file from CAD
   (SolidWorks, Fusion, Onshape...), or with the Gmsh Python API
   ([`examples/build_geometry_with_api.py`](examples/build_geometry_with_api.py)).
2. **Define Physical Groups** for the domain **and for every boundary where a boundary
   condition or load goes** (an edge you fix, a face you pull on, a point load).
   GUI: *Modules > Geometry > Physical groups > Add > Surface / Curve / Point*, then
   pick the entities and give the group a name. In a `.geo`: `Physical Curve("left") = {4};`.
   Without physical groups the solver has no way to know where the BCs go
   (see [Gotchas](#gmsh-gotchas-read-this)).
3. **Mesh**: GUI *Modules > Mesh > 2D* (or *3D*); set *Mesh > Set order 2* for quadratic
   elements. Or let the importer do it (`--size`, `--order`).
4. **Save the mesh** as `.msh`: GUI *File > Save Mesh*, or
   `python -m fea mesh part.geo -o part.msh`.
5. **Check it**: `python -m fea info part.msh` (and `python -m fea plot part.msh`).
6. **Load it in Python**: `mesh = load_mesh("part.msh")`.

You can skip steps 3-4: `load_mesh("part.geo")` / `load_mesh("part.step")` meshes the
geometry on the fly.

> The Gmsh GUI *appends* what you do (new points, physical groups...) as commands to
> the `.geo` file that is open. That is handy, but keep a copy of hand-written files.

## Python quick start

Run from the project folder (or after `pip install -e .`):

```python
from fea.mesh import load_mesh

mesh = load_mesh("examples/geometry/plate_with_hole.geo")   # meshes the geometry
# mesh = load_mesh("part.msh")                              # or read an existing mesh
# mesh = load_mesh("part.step", mesh_size=2.0, order=2)     # STEP -> tri6/tet10

print(mesh.summary())     # nodes, element blocks, physical groups
print(mesh.check())       # inverted / degenerate elements, unused/duplicate nodes, warnings

xy   = mesh.coordinates()             # (N, 2) for a planar 2D mesh, (N, 3) for 3D
tri  = mesh.domain_blocks()[0]        # ElementBlock with all domain triangles
conn = tri.connectivity               # (n_el, 3) int64, 0-based row indices into xy

left  = mesh.group_nodes("left")      # node indices on the curve "left"  -> fix u = 0 here
edges = mesh.group_elements("right")  # list of ElementBlock (line2) on "right" -> traction
for block in edges:
    print(block.name, block.connectivity.shape)
```

```
Mesh from: ...\examples\geometry\plate_with_hole.geo
  dimension:  2  (planar, x-y)
  nodes:      721
  bbox:       min (0, 0, 0)  max (100, 50, 0)
  element blocks:
    tri3             1322 elements  (dim 2, order 1, 3 nodes, Gmsh type 2)  domain
    line2             120 elements  (dim 1, order 1, 2 nodes, Gmsh type 1)  boundary
    point1              5 elements  (dim 0, order 0, 1 nodes, Gmsh type 15)
  physical groups:
    dim 1  tag 2     'left'                     10 elements       11 nodes
    dim 1  tag 3     'right'                    10 elements       11 nodes
    dim 1  tag 4     'hole'                     50 elements       50 nodes
    dim 2  tag 1     'plate'                  1322 elements      721 nodes
```

Building geometry directly with the Gmsh API:

```python
from fea.mesh import gmsh_session, from_gmsh_model, write_msh

with gmsh_session() as gmsh:            # initializes Gmsh and always finalizes it
    gmsh.model.occ.addRectangle(0, 0, 0, 100, 20)
    gmsh.model.occ.synchronize()        # required after occ.* calls
    gmsh.model.addPhysicalGroup(2, [1], name="beam")
    left = gmsh.model.getEntitiesInBoundingBox(-1e-3, -1e-3, -1e-3, 1e-3, 20.001, 1e-3, 1)
    gmsh.model.addPhysicalGroup(1, [t for _, t in left], name="fixed")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 2.0)
    gmsh.model.mesh.generate(2)
    mesh = from_gmsh_model()            # convert while the session is open
    write_msh("beam.msh")               # optional
```

Plotting (needs matplotlib):

```python
from fea.mesh.plotting import plot_mesh
import matplotlib.pyplot as plt

plot_mesh(mesh)          # domain mesh + boundary groups in color, with legend
plt.show()
```

## Data model

Everything is NumPy. Node indices are **0-based row indices** into `mesh.nodes`
(Gmsh's own node tags are kept in `mesh.node_tags` for reference).

| Object | Attribute | Type / shape | Meaning |
|---|---|---|---|
| `Mesh` | `nodes` | `(N, 3)` float64 | x, y, z of every node (z = 0 for 2D) |
| | `node_tags` | `(N,)` int64, increasing | Gmsh node tag of each row |
| | `blocks` | `list[ElementBlock]` | one block per element type (`tri3`, `quad4`, `line2`, `tet10`...) |
| | `physical_groups` | `list[PhysicalGroup]` | named regions / boundaries |
| | `dim` | int | highest element dimension (2 for a plate, 3 for a solid) |
| | `coordinates(ndim=None)` | `(N, 2)` or `(N, 3)` | nodes, 2 columns for planar 2D meshes |
| | `domain_blocks()` | list | blocks with `dim == mesh.dim` (the elements you integrate over) |
| | `block("tri6")` | `ElementBlock` | block by name or Gmsh type id |
| | `group_nodes("left")` | `(k,)` int64 | sorted node indices of a group (incl. its end/edge nodes) |
| | `group_elements("right")` | `list[ElementBlock]` | the group's elements (e.g. boundary edges) |
| | `check()` / `summary()` | `MeshReport` / str | quality report / text overview |
| | `fix_orientation()` | int | flip inverted elements (done automatically on import) |
| `ElementBlock` | `connectivity` | `(n, nodes_per_el)` int64 | node indices of each element, **Gmsh node order** |
| | `element_tags` | `(n,)` int64 | Gmsh element tags |
| | `entity_tags` | `(n,)` int64 | geometric entity each element belongs to |
| | `etype` | `ElementType` | `name`, `dim`, `order`, `num_nodes`, `local_coords` (reference element) |
| `PhysicalGroup` | `dim`, `tag`, `name` | int, int, str | e.g. `1, 3, "right"` (`label` = name or `"1D:3"`) |
| | `node_indices` | `(k,)` int64 | nodes on the group |
| | `entity_tags` | `(m,)` int64 | Gmsh entities in the group |

Element names: `point1, line2, line3, tri3, tri6, quad4, quad8, quad9, tet4, tet10, hex8,
hex20, hex27, wedge6, pyramid5, ...` (prefix + number of nodes).

On import, by default, **inverted elements are flipped** (`fix_orientation=True`) and
**nodes not used by any element are removed** (`prune_unused_nodes=True`), so every
row of `mesh.nodes` belongs to the mesh and every 2D/3D element has positive area/volume.

## Node ordering

Connectivity uses **Gmsh's local node order**. Corner nodes come first, counter-clockwise
for 2D elements (after import); mid-side nodes follow. Write shape functions against the
reference coordinates in `block.etype.local_coords` instead of copying a textbook table:

```python
from fea.mesh import element_type_from_name
et = element_type_from_name("tri6")
et.local_coords   # [[0,0],[1,0],[0,1],[.5,0],[.5,.5],[0,.5]]  (node 3 is between 0-1, ...)
```

**Careful with tet10 (and hex20/hex27):** Gmsh's ordering differs from VTK / Abaqus / many
textbooks. For tet10, Gmsh nodes 8 and 9 (0-based) are the mid-points of edges 2-3 and 1-3;
VTK and Abaqus have them the other way round. To convert:
`vtk_conn = gmsh_conn[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]`.
Details: [docs/mesh_import.md](docs/mesh_import.md#node-ordering).

## Command-line reference

`python -m fea <command> -h` shows all options.

| Command | What it does |
|---|---|
| `python -m fea info FILE` | import (meshing geometry if needed), print summary + mesh check |
| `python -m fea mesh FILE -o OUT.msh` | generate the mesh and write it (`--msh-version 4.1\|2.2`, `--binary`) |
| `python -m fea plot FILE [-o OUT.png]` | plot the mesh (window, or PNG at 150 dpi); `--labels` shows tags |
| `python -m fea gui [FILE]` | open the Gmsh GUI |
| `python -m fea version` | print fea / gmsh / numpy / python versions |

Options shared by `info`, `mesh` and `plot`:

| Option | Meaning |
|---|---|
| `--dim D` | dimension to mesh (default: dimension of the model) |
| `--order N` | element order: 2 gives tri6 / quad9 / tet10 |
| `--size H` | maximum element size (Gmsh option `Mesh.MeshSizeMax`), in model units |
| `--opt NAME=VALUE` | any Gmsh option, repeatable, e.g. `--opt Mesh.Algorithm=6 --opt Geometry.OCCTargetUnit=M` |
| `--verbose` | show Gmsh's own output and full Python tracebacks |
| `--no-fix-orientation` | (`info` only) keep Gmsh's element orientation and report inverted elements |

Examples:

```bat
python -m fea info examples/geometry/plate_with_hole.geo --size 2 --order 2
python -m fea mesh examples/geometry/block_3d.geo -o block.msh --order 2
python -m fea mesh old.msh -o old_v22.msh --msh-version 2.2      # convert format
python -m fea plot examples/geometry/cantilever_quad.geo -o beam.png
```

Exit code 0 on success, 1 on an error (one-line message, e.g. missing file or Gmsh
syntax error; add `--verbose` for the traceback). `info` exits 0 even if the mesh check
finds problems - read the report.

## Examples

All example geometry is in **millimetres** (Gmsh itself has no units: use consistent
units, e.g. mm + N + MPa).

| File | What | Physical groups |
|---|---|---|
| [`examples/geometry/plate_with_hole.geo`](examples/geometry/plate_with_hole.geo) | 100 x 50 plate, R10 hole, refined near the hole (OpenCASCADE, size field) - 1322 tri3 | `plate`; curves `left`, `right`, `hole` |
| [`examples/geometry/cantilever_quad.geo`](examples/geometry/cantilever_quad.geo) | 200 x 20 beam, structured 40 x 4 quad4 (built-in kernel, transfinite) | `beam`; curves `fixed`, `tip`; point `tip_top` |
| [`examples/geometry/block_3d.geo`](examples/geometry/block_3d.geo) | 100 x 40 x 20 block, r6 through-hole - about 3300 tet4 | `solid`; surfaces `fixed`, `load` |
| [`examples/import_mesh_demo.py`](examples/import_mesh_demo.py) | loads all three, shows node sets / edges / volumes; `--plot` writes PNGs to `examples/output/` | |
| [`examples/build_geometry_with_api.py`](examples/build_geometry_with_api.py) | L-bracket built with `gmsh.model.occ`, physical groups, `--order 2`, writes `examples/output/l_bracket.msh` | `bracket`; curves `fixed`, `load`, `hole` |

```bat
python examples/import_mesh_demo.py --plot
python examples/build_geometry_with_api.py --order 2 --plot
```

## Running the tests

```bat
.venv\Scripts\python.exe -m pytest -q             # everything
.venv\Scripts\python.exe -m pytest -q -m "not slow"   # skip the larger meshing tests
```

Tests never open the Gmsh GUI. Small hand-written meshes used by the tests are in
`tests/data/`.

## Gmsh gotchas (read this)

Short version - details and fixes in [docs/mesh_import.md](docs/mesh_import.md#gmsh-gotchas).

1. **No Physical Groups = no boundary conditions.** The solver finds "where is the fixed
   edge" only through named physical groups. Put the domain *and* every BC/load boundary
   into a physical group.
2. **Saving drops elements that are not in a physical group.** Once a model has any
   physical group, Gmsh's `.msh` output (default `Mesh.SaveAll=0`) contains *only* the
   elements of physical groups. A plate with only `Physical Surface` loses all its
   boundary edges; `info` then warns *"no elements of dimension 1..."*. Fix: add the
   boundary curves/surfaces as physical groups (recommended), or save with
   `Mesh.SaveAll=1`.
3. **Clockwise curve loops make clockwise (negative-area) elements.** The importer flips
   them automatically; turn this off with `fix_orientation=False` /
   `--no-fix-orientation` to see them. Gmsh's own Jacobian values do not reveal this.
4. **STEP files are in millimetres.** Gmsh (OpenCASCADE) converts STEP/IGES to mm. For
   metres use `--opt Geometry.OCCTargetUnit=M` (or `options={"Geometry.OCCTargetUnit": "M"}`).
5. **Node ordering of higher-order elements is Gmsh's**, not VTK's or Abaqus' (tet10 nodes
   8 and 9 are swapped). Use `etype.local_coords`.
6. **Abaqus `.inp` (and LS-DYNA `.key`, SU2) cannot be read by Gmsh** - Gmsh only writes
   them. Readable: `.msh` (2.2 and 4.1), `.unv`, `.bdf`/`.nas`, `.vtk`, `.mesh`, `.med`,
   `.stl`, plus geometry `.geo`, `.step`/`.stp`, `.iges`/`.igs`, `.brep`.
7. **A `.geo` file ending with `Mesh 2;` is already meshed when it is read**, so `--size`
   and other mesh options are ignored by `info`/`plot` (a warning is printed) - use
   `python -m fea mesh` (always re-meshes geometry) or remove the `Mesh` line.
8. **Select entities with a tolerance.** OpenCASCADE bounding boxes are padded by ~1e-7,
   so use `Curve In BoundingBox{x-eps, ...}` / `getEntitiesInBoundingBox` with an `eps`,
   never exact equality.

## Next steps

Stage 1 delivers the mesh. Next stages of the project:

1. **Materials and sections** - assign E, nu (plane stress/strain, thickness) per physical group.
2. **Element routines** - shape functions in Gmsh node order (from `local_coords`),
   Gauss quadrature, element stiffness `k_e` for tri3/tri6/quad4/tet4/tet10.
3. **Assembly** - vectorized global stiffness in `scipy.sparse` (COO -> CSR) from the
   connectivity arrays.
4. **Boundary conditions and loads** - Dirichlet on `group_nodes(...)`, tractions on
   `group_elements(...)`, point loads on point groups.
5. **Solver** - `scipy.sparse.linalg.spsolve` (or an iterative solver for big 3D models).
6. **Post-processing** - stresses/strains, and writing results back into Gmsh views
   (`gmsh.view.addModelData`) to look at them in the Gmsh GUI.
