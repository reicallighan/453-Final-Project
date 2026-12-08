# 453-Final-Project

> **New here? Read [INSTRUCTIONS.md](INSTRUCTIONS.md)**: how to install, start (`FEA App.bat`) and use the FEA app, step by step.

A finite-element (FEA) solver written in Python for the MEGN453 final project.

It is a linear-elastic static solver for 2D (plane stress / plane strain) and 3D parts,
with a desktop app to set up, mesh, solve and look at a model. Geometry and meshes come from
[Gmsh](https://gmsh.info) (STEP, IGES, BREP, STL, `.geo` and `.msh` files, or SolidWorks parts
on Windows). `fea.mesh` turns a Gmsh mesh into plain NumPy arrays: node coordinates,
element connectivity per element type, and named node / element sets ("physical groups")
for fixtures and loads. The solver, the convergence study and the verification benchmarks
work on those arrays.

```
geometry (CAD / .geo / .msh)  ->  Gmsh mesh  ->  fea.mesh.Mesh  ->  LoadCase  ->  solve_static  ->  results
```

Contents: [Setup](#setup-windows) · [**FEA app (GUI)**](#the-fea-app-gui) · [Accessing Gmsh](#accessing-gmsh) ·
[Workflow](#recommended-workflow) · [Python quick start](#python-quick-start) ·
[Data model](#data-model) · [Node ordering](#node-ordering) · [CLI](#command-line-reference) ·
[Materials](#materials) · [Loads & BCs](#boundary-conditions-and-loads) · [Solver](#solver) ·
[Examples](#examples) · [Tests](#running-the-tests) · [Gotchas](#gmsh-gotchas-read-this) ·
[Status](#status)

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
fea     0.3.0
gmsh    4.15.2
numpy   2.5.5
python  3.15.2  (...\.venv\Scripts\python.exe)
```

If you do not activate the venv, call its interpreter directly:
`.venv\Scripts\python.exe -m fea version`. On macOS/Linux use `source .venv/bin/activate`.

## The FEA app (GUI)

```bat
python -m fea app                      &REM empty window
python -m fea app part.step            &REM open a model directly
```

| Toolbar | What it does |
|---|---|
| **Open...** | a saved project (`.feaproj`), STEP / IGES / BREP, SolidWorks `.sldprt`, STL, Gmsh `.geo` or `.msh` |
| **Save** | the whole set-up (part, split lines, fixtures, loads, mesh controls, material, settings, units) in one `.feaproj` file; with *File → Save mesh and results in project files* also the mesh, and opening then solves it again. *File → Open recent* lists the last 8 files |
| **‹ ›** | **Undo / Redo** (Ctrl+Z / Ctrl+Y) of any change to the set-up, also across split lines |
| **New shape...** | rectangle or plate with hole (2D, x-y plane), box or cylinder (3D), or two bonded strips / blocks (two bodies, for two materials) |
| **Select: Faces / Edges / Points** | what a click in the 3D view selects. Ctrl+click adds or removes, and clicking empty space clears |
| **Split line** | divide faces (2D: edges) with a **plane** or a **circle** so a fixture or load can act on part of a face, like a SolidWorks split line. Existing fixtures and loads follow the pieces; deleting or editing a split line rebuilds the geometry from before the first split |
| **Add fixture** | **Fixed** in all directions or only in chosen X/Y/Z directions; **Roller / slider** (no motion through a face of any orientation, flat or curved, free to slide along it); **Pin / hinge** on a round hole (rotates about the hole's axis, optionally no sliding along it); **Enforced displacement** (chosen directions move by a set amount, the others are free) |
| **Add load** | **Force** (N with a direction; **Total** = shared by the selection, **Per item** = each selected point/edge/face gets the full force, like SolidWorks), **Pressure** (MPa, normal to the surface, + pushes in), **Traction** (MPa, with a direction) **Moment** (N·mm about an axis; 2D: ±Z) or **Bearing load** (N, a pin pushing on a round hole: cosine pressure over the half facing the load, scaled to the exact force). A force can also act at **any point on the part**: click it in the view (*Pick on model*) or type x, y, z |
| **Material library** | like SolidWorks' material dialog: libraries > categories > materials with search and a properties panel (MPa / GPa / psi / ksi). Built-in materials, SolidWorks' own libraries read from its installation when SolidWorks is on the PC (`fea/sldmat.py`), and your own custom materials; assign one to the model. *Model → Material of bodies...* gives chosen bodies (volumes; 2D: faces) their own material; bodies that touch are bonded |
| **Mesh** | (*Model → Mesh control...* adds smaller elements on chosen points / edges / faces, growing to the normal size further away.) Element size (automatic = half the part's typical section thickness, so about 2 elements through thin sections) and **quadratic elements by default**. Linear elements (tri3/quad4/tet4) are far too stiff in bending; the Checks panel and Solve warn about them and about too-coarse meshes |
| **Solve** | static analysis, optionally with gravity and a uniform **temperature change ΔT** (uses the material's thermal expansion α); results view, sidebar summary and solver report. Meshing, solving and convergence run in a background thread with a progress window (solves can be cancelled) |
| **Convergence** | automatic mesh convergence study (adaptive or uniform refinement) with table and charts |

The sidebar lists the model, material, fixtures, loads and mesh. Double-click an item to
edit it, press Delete to remove it, and select an item to highlight it in the view. The
**Checks** panel below it says what is still missing (material, fixtures, loads, mesh).
Mouse in the 3D view: left-drag rotates, right-drag zooms, middle-drag pans, **R** resets
the view.

After solving, the **Results view** panel picks the field and its colours: **SolidWorks**
(blue → green → red, the default) or **Single hue** (colour-blind safe). **Min / max labels**
mark where the shown field is largest and smallest, with values and coordinates in the corner.
**Graph...** plots any field along X, Y or Z (e.g. a beam's deflection curve), with CSV export.
**Animate** swings the part between its undeformed and deformed shape.
**Section** cuts a 3D part with an X / Y / Z plane to show the results inside; **Probe** reads
the result where you click (nearest node; also von Mises, displacement and factor of safety);
**Save: Picture... / Report... / Data...** export the view (PNG / JPG), an analysis report (PDF or
HTML: model, loads, mesh, peaks with locations, reactions per support, equilibrium checks) and
every result at every node (CSV table or ParaView `.vtu`). The colour bar marks the yield
strength of each material (von Mises, Tresca) and factor of safety = 1 when they are reached.
**Math...** writes out the solve with the model's own numbers: D, one element's B and kₑ, K, F,
the reduced K u = F, u, strains, stresses and reactions.
**View → Units** shows and takes every value in SI (mm, N, MPa) or US (in, lbf, psi).
**Help → Verification benchmarks** solves problems with known answers and compares them with
hand calculations ([docs/VERIFICATION.md](docs/VERIFICATION.md)).

How it works: fixtures and loads are attached to the geometry's faces, edges and
points. Split lines (`fea/gui/split_lines.py`) imprint the plane / circle on the selected
OpenCASCADE faces with `occ.fragment`: the cut curves are found on a copy of the faces, then
fragmented into the solid, so the faces split but the solid does not. Entity numbers change
when the geometry changes, so fixtures and loads are moved by geometry: points on each new face
are matched against the old surface triangulation (and the other way round, for merges). When you mesh, the app turns each one into a Gmsh physical group, so the mesh
carries the node and element sets. `Project.build_load_case()` (in `fea/gui/project.py`)
turns them into a `LoadCase` for the solver.

Notes:

- **SolidWorks parts (`.sldprt`)** are a closed format. The app asks the installed
  SolidWorks to export them to STEP in the background (about 10–60 s the first time; the
  result is cached and the original file is opened read-only). On a PC without SolidWorks, use
  *File > Save As > STEP AP214* in SolidWorks and open the `.step` file.
- **STL** files are triangle meshes, not CAD, and store no units: the app asks for the unit
  (mm, cm, m, in, showing the resulting size) and scales the part to mm. It splits them into
  faces at sharp edges (40°) so you can still pick faces, then re-meshes the inside.
- **`.msh` files with only the domain elements** (e.g. just the tetrahedra of a volume
  physical group): `fea/gui/mesh_boundary.py` finds the boundary faces / edges of the mesh,
  groups them into faces at 40° creases and adds them as discrete entities, keeping
  quadratic elements, so fixtures and loads can be put on them.
- **Units:** STEP / IGES / SolidWorks parts are read in millimetres. Everything else (except
  STL, see above) is taken as millimetres too, with forces in N and pressures in MPa. The model and solver always
  work in mm, N and MPa; `fea/gui/units.py` converts what the GUI shows and reads when US
  units (in, lbf, psi) are chosen.
- **Project files** (`fea/gui/project_file.py`): a zip with `project.json` and the part
  (an OpenCASCADE BREP of the geometry before any split line, or the original STL / `.geo` /
  `.msh`). Gmsh renumbers faces when it reads a file, so each fixture, load and mesh control
  also stores a point on each of its entities and is re-attached by position on opening.
  With *Save mesh and results*, `mesh.npz` holds the mesh per entity; on opening each piece
  goes back on the entity its nodes lie on, and the model is solved again.
- **Settings kept between runs** (recent files, unit system, the save-results option) use
  `QSettings` (`fea/gui/app_settings.py`); set `FEA_APP_SETTINGS` to an `.ini` path to keep
  them in a file instead (the tests do).
- **Undo / redo** keeps snapshots of the set-up (`Project.undo()` / `redo()`). Split lines
  change the face numbers, so undoing across one rebuilds that geometry and re-attaches the
  items by position, like opening a project.
- **Mesh controls** become Gmsh `Distance` + `Threshold` size fields (combined with `Min`, and
  with the adaptive size field during a convergence study).
- 2D models (x-y plane) have a thickness and a plane stress / strain setting: double-click
  the *Thickness* line in the sidebar.
- The GUI needs `PySide6`, `pyvista`, `pyvistaqt` (and `pywin32` for `.sldprt`), all in
  `requirements.txt`. If Windows **Smart App Control** is on, the first start can take a
  minute while Windows checks the new VTK files. A few VTK modules this app doesn't use
  are blocked by it on this PC.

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
| `python -m fea app [FILE]` | start the graphical FEA app |
| `python -m fea materials [NAME] [--units GPa]` | list the material library (E, nu, G, yield strength) |
| `python -m fea verify [--json \| --markdown]` | solve the verification benchmarks and compare with hand calculations (exit 1 if any fails) |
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

## Materials

`fea.materials` holds isotropic, linear-elastic materials. **Units are MPa (N/mm²)**,
which matches meshes in mm with forces in N.

```python
from fea.materials import Material, get_material, material_table

steel = get_material("A36")              # any unique fragment: "6061", "al 6061-t6", "ss 304"
steel.E, steel.nu, steel.G, steel.yield_strength   # (200000.0, 0.26, 79365.07..., 250.0)
steel.in_units("GPa")                    # {'E': 200.0, 'nu': 0.26, 'G': 79.37, 'yield_strength': 0.25}

my_alloy = Material("My alloy", E=150e3, nu=0.30, yield_strength=420)   # user-defined; G computed
print(material_table("ksi"))             # whole library as a table
```

Built-in library (`python -m fea materials`), typical room-temperature values:

| Material | E (MPa) | nu | G (MPa) | Yield (MPa) | Density (kg/m³) | α (10⁻⁶/K) | Condition |
|---|---:|---:|---:|---:|---:|---:|---|
| Structural Steel ASTM A36 | 200,000 | 0.26 | 79,365 | 250 | 7,850 | 11.7 | hot rolled |
| Steel AISI 1018 | 205,000 | 0.29 | 79,457 | 370 | 7,870 | 12.0 | cold drawn |
| Steel AISI 4140 | 205,000 | 0.29 | 79,457 | 417 | 7,850 | 12.3 | annealed |
| Stainless Steel 304 | 193,000 | 0.29 | 74,806 | 215 | 8,000 | 17.3 | annealed |
| Aluminum 6061-T6 | 68,900 | 0.33 | 25,902 | 276 | 2,700 | 23.6 | T6 |
| Aluminum 6063-T6 | 68,900 | 0.33 | 25,902 | 214 | 2,700 | 23.4 | T6 (extrusions) |
| Aluminum 7075-T6 | 71,700 | 0.33 | 26,955 | 503 | 2,810 | 23.6 | T6 |
| Aluminum 2024-T3 | 73,100 | 0.33 | 27,481 | 345 | 2,780 | 23.2 | T3 |
| Titanium Ti-6Al-4V | 113,800 | 0.342 | 42,399 | 880 | 4,430 | 8.6 | Grade 5, annealed |
| Copper C11000 | 115,000 | 0.31 | 43,893 | 69 | 8,890 | 17.0 | annealed |
| Brass C26000 | 110,000 | 0.375 | 40,000 | 75 | 8,530 | 19.9 | annealed |

G is computed as E / (2(1 + nu)), the relation an isotropic solver needs. Handbook
(measured) G values are within a few percent of it. If you pass your own `G` that
differs by more than 2 %, you get a warning, and the solver uses E and nu. Yield strength is the
0.2 % offset tensile yield. Values come from MatWeb / ASM handbook data and are fine for
coursework; check a certified source for real design.

## Boundary conditions and loads

`fea.boundary_conditions.LoadCase` collects supports and loads for one mesh and turns them
into the global load vector and the list of constrained degrees of freedom (dof index =
`node * ndim + component`, with x, y, z = 0, 1, 2).

```python
from fea import LoadCase, load_mesh

mesh = load_mesh("examples/geometry/cantilever_quad.geo")   # groups: beam, fixed, tip, tip_top
lc = LoadCase(mesh, thickness=10.0)              # thickness only matters in 2D (mm)

lc.fix("fixed")                                  # clamp a physical group: ux = uy (= uz) = 0
lc.point_load((0, -500), group="tip_top")        # N, at a Physical Point ...
lc.point_load((0, -500), at=(200, 20))           # ... or at the node nearest to (x, y[, z])
lc.distributed_load("tip", traction=(0, -2.0))   # MPa, any direction
print(lc.summary())                              # supports, loads and their resultants
F = lc.load_vector()                             # global force vector

# other options
# lc.fix("left", "x")                            # only some components (x/y/z)
# lc.roller("slope")                             # no motion along the face normal, any orientation
# lc.hinge("hole")                               # pin: radial (+ axial) fixed, rotates about the
#                                                # hole axis (fitted to the mesh, or axis=, center=)
# lc.constrain_direction("edge", (1, 1, 0))      # u . d = 0 for any direction d
# lc.moment("tip", (0, 0, 5e4))                  # N mm; 2D: a scalar about z
# lc.displacement("tip", uy=-0.5)                # prescribed non-zero displacement (mm)
# lc.distributed_load("hole", pressure=5.0)      # MPa, normal; + pushes into the body
# lc.distributed_load("tip", total_force=(0, -400))              # N, spread uniformly
# lc.distributed_load("right", pressure=lambda x: 0.01 * x[:, 1])  # varying with position

# solve_static does the rest; by hand, with a stiffness matrix K:
# K_ff, F_f = lc.reduce(K)
# u = lc.expand(scipy.sparse.linalg.spsolve(K_ff, F_f))
# R = lc.reactions(K, u)                         # support reactions (n_nodes, ndim)
```

- Supports and distributed loads are applied to **physical groups**: Physical Curves in 2D
  and Physical Surfaces in 3D for distributed loads, groups of any dimension for supports.
  A point load needs a group with exactly one node (a Physical Point) or coordinates.
- Distributed loads become *consistent* nodal forces: Gauss integration of N·t over the
  boundary edges/faces. This works for first- and second-order elements, and the total
  matches the applied load exactly. For a uniform load the end nodes of a line2 edge get ½ each,
  and a line3 edge gets 1/6 – 2/3 – 1/6.
- In 2D a traction or pressure acts on `edge length × thickness`. With the default
  `thickness=1` it is a line load in N/mm.
- Pressure uses the outward normal of the element next to each edge or face, so
  pressure inside a hole correctly pushes outward.
- Conflicting supports (same dof fixed to two different values) raise an error.
- Rollers, hinges and `constrain_direction` constrain a node along directions that need not
  be x, y or z. Each such node gets its own orthonormal frame (first axes = the constrained
  directions, from an SVD), so `reduce` works with `K̃ = TᵀKT` and the constraints become
  ordinary fixed dofs; `expand` rotates back (`u = T ũ`). Reactions are `K u − F` at every
  supported node.
- A hinge fits the hole's axis to the face normals (SVD), refines axis and centre by least
  squares, and refuses selections that are not round or cover less than 90° of a circle.
- `moment` spreads `M` over the selection as nodal forces `f = w (I⁻¹M) × r` about the
  weighted centroid (`w` = tributary area): zero net force and exactly the moment `M`.

See [`examples/load_case_demo.py`](examples/load_case_demo.py).

## Solver

In the app, press **Solve** (F5). In Python:

```python
from fea import LoadCase, load_mesh, solve_static, get_material

mesh = load_mesh("examples/geometry/cantilever_quad.geo")
lc = LoadCase(mesh, thickness=10.0)
lc.fix("fixed")
lc.point_load((0, -500), group="tip_top")
result = solve_static(lc, get_material("A36"), plane="stress")   # 2D: "stress" or "strain"
# optional: gravity=(0, -9.81) [m/s^2], body_force=(X, Y) [N/mm^3], alpha=..., delta_T=...,
#           materials={body tag: Material} for bodies made of another material
print(result.summary())               # peaks, reactions, equilibrium and compatibility checks
result.displacement                    # (n_nodes, ndim) mm
result.nodal_stress                    # (n_nodes, 6) [sxx, syy, szz, tyz, txz, txy] MPa
result.von_mises, result.factor_of_safety, result.principal, result.tresca
result.field("Stress XX")              # any of fea.solver.FIELDS

from fea.export import export_csv, export_vtu    # results per node: CSV / ParaView
from fea.explain import explain_html            # "show the math" as an HTML page
```

### The governing equations and where they are used

| # | Equation | Where | How it is checked |
|---|---|---|---|
| 1 | **Equilibrium** ∂σxx/∂x + ∂τyx/∂y + ∂τzx/∂z + X = 0 (y, z alike) | Weak form (virtual work) **element by element**: kₑ = ∫BᵀDB dV, fₑ = ∫Nᵀ[X,Y,Z] dV + tractions, assembled into K u = F (`solver.solve_static`) | At every free node (K u − F = 0), for every element (its nodal forces and moments balance), globally (reactions + loads = 0) and point-wise inside each element (strong form: not exactly 0 in FEM; it shrinks as the mesh is refined) |
| 2 | **Strain–displacement** εxx = ∂ux/∂x, …, εxy = ½(∂uy/∂x + ∂ux/∂y) | The B matrix: strain = B uₑ (`solver._B`) | Patch tests: uniform strain is reproduced exactly |
| 3 | **Saint-Venant compatibility** (all six) | Satisfied automatically, since all strains come from one continuous displacement field | `result.compatibility()` evaluates all six equations at every element centre (2D: the in-plane one) |
| 4 | **Hooke's law + thermal strain**, Form A (σ from ε) and Form B (ε from σ) | Form A gives D and the stresses, written out term by term in `constitutive.hooke_stress`; Form B is `hooke_strain` | Form B applied to the Form A stresses returns the strains (round trip ≈ 1e-16). Thermal: ΔT = 0 by default |

Added on request (Mechanics of Materials): **plane stress / plane strain** (2D, from Form A/B
with σzz = 0 or εzz = 0), **von Mises stress and factor of safety** (yield strength / σvm),
**principal stresses and Tresca** (σ1 − σ3), and **gravity** ρg as the body force X, Y, Z
(density from the material library), and a uniform **temperature change** ΔT (thermal expansion α from the material library).

Verified against exact solutions (tests in `tests/test_solver.py`):
- **Patch tests:** uniform tension is exact to round-off on every element type (tri3/6/10, quad4/8/9, tet4/10, hex8/20/27, wedge6).
- **Cantilever:** tip deflection within 0.2 % of Timoshenko beam theory.
- **Beam results** (`tests/test_beam.py`): shear force V = P and bending moment M = P(L − x) at
  every cut of a cantilever, M = wL²/8 at mid-span of a simply supported beam, and N = F,
  σ = F/A, ε = F/EA, γmax = (1 + ν)ε for a bar in tension; thermal forces are not section forces.
- **Hanging bar:** under gravity, the tip deflection matches ρgL²/2E and the reactions equal the weight.
- **Thick-walled cylinder:** under internal pressure, the radial displacement matches the Lamé solution.

End to end through the app's model layer (geometry → Gmsh mesh → solve), `python -m fea verify` runs nine benchmarks (one with two materials) against hand calculations; see [docs/VERIFICATION.md](docs/VERIFICATION.md).

### Automatic mesh convergence

In the app, click **Convergence** (F6). In Python, use `Project.run_convergence(...)` in `fea/gui/project.py`.

The study solves, estimates the error, refines the mesh and solves again, until the chosen
results change by less than the tolerance (default 2 %) between two meshes. The results
window shows a table and charts of max displacement, strain energy, max von Mises and
estimated error against the number of unknowns.

- **Error estimate:** Zienkiewicz–Zhu (`fea/adaptivity.py`). It compares each element's stress
  with the smoothed nodal stress, in the energy norm.
- **Adaptive refinement** (default) shrinks elements only where the error is high, cutting it
  by about 40 % per step, and never coarsens. Gmsh re-meshes from a background size field.
  **Uniform** refinement shrinks every element by 0.7.
- **Stops** at convergence, after the maximum number of iterations, at the element limit, or
  when you press *Stop*.
- **Stress singularities** (sharp inside corners, point loads, fixed edges) are detected: a peak
  stress that keeps growing in the smallest elements is left out of the test, and the report
  explains why. Real stress concentrations, e.g. at a hole, converge normally. On a plate with
  a hole the study converges to the textbook peak (Kt ≈ 2.5 on the net section) in 3 meshes.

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

## Status

All stages of the project are done:

1. **Mesh import** from Gmsh (`fea.mesh`), including CAD, STL and `.msh` files.
2. **Materials** (`fea.materials`): a library of steels, aluminium, titanium, copper and brass,
   plus custom materials, with thermal expansion.
3. **Fixtures and loads** (`fea.boundary_conditions.LoadCase`): fixed, rollers, pins,
   enforced displacements, forces, pressures, moments, bearing loads, gravity and a
   temperature change.
4. **Element routines and solver** (`fea.elements`, `fea.constitutive`, `fea.solver`):
   2D and 3D elements (the app uses linear or quadratic ones), plane stress / plane strain.
5. **Post-processing**: stresses, strains, von Mises, principal stresses, factor of safety,
   reactions, probes, sections, pictures and PDF / HTML reports.
6. **Convergence study** with a Zienkiewicz–Zhu error estimate (`fea.adaptivity`).
7. **Verification** against hand calculations (`python -m fea verify`,
   [docs/VERIFICATION.md](docs/VERIFICATION.md)).

What it does not do (see [INSTRUCTIONS.md § Limits](INSTRUCTIONS.md#7-limits)): large
deflections, nonlinear materials, contact, dynamics, more than one material per model, or a
temperature that varies through the part.
