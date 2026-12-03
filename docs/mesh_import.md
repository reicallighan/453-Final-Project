# Mesh import reference (`fea.mesh`)

This is the detailed reference for stage 1 of the MEGN453 FEA solver: getting a mesh out
of Gmsh and into NumPy arrays. Start with the [README](../README.md) for setup and a quick
start; come here when you need the exact behaviour.

- [1. Pipeline overview](#1-pipeline-overview)
- [2. Importing: `load_mesh` and friends](#2-importing-load_mesh-and-friends)
- [3. Data model](#3-data-model)
- [4. Physical groups: how BCs find their nodes](#4-physical-groups-how-bcs-find-their-nodes)
- [5. Element types and node ordering](#node-ordering)
- [6. Orientation and mesh checks](#6-orientation-and-mesh-checks)
- [7. File formats](#7-file-formats)
- [8. Working in the Gmsh GUI](#8-working-in-the-gmsh-gui)
- [9. Gmsh gotchas](#gmsh-gotchas)
- [10. Using the Gmsh Python API directly](#10-using-the-gmsh-python-api-directly)

---

## 1. Pipeline overview

```
 .geo / .step / .iges / .brep ──┐
                                ├─► Gmsh (merge, generate if needed, set order) ─► fea.mesh.Mesh
 .msh / .unv / .bdf / .vtk ... ─┘                                                    │
                                                                                     ├─ nodes        (N,3) float64
 gmsh.model.occ / geo (Python) ──► gmsh.model.mesh.generate() ─► from_gmsh_model() ──┤─ blocks       per element type
                                                                                     └─ physical_groups  named node/element sets
```

Gmsh does all file reading and meshing. `fea.mesh` only converts the Gmsh model into
arrays, sorts nodes by tag, makes connectivity 0-based, fixes element orientation, drops
unused nodes and checks the result.

## 2. Importing: `load_mesh` and friends

```python
from fea.mesh import load_mesh, mesh_geometry, from_gmsh_model, write_msh, open_gui
```

### `load_mesh(path, *, dim=None, order=None, mesh_size=None, options=None, generate=None, fix_orientation=True, prune_unused_nodes=True, save_msh=None, verbose=False) -> Mesh`

What happens, in order:

1. The path is resolved. A missing file raises `FileNotFoundError` (before Gmsh is
   touched). Abaqus `.inp`, LS-DYNA `.key` and `.su2` raise `ValueError`: Gmsh can write
   these formats but cannot read them.
2. A Gmsh session is opened (or the current one reused), `options` are applied
   (numbers via `gmsh.option.setNumber`, strings via `setString`; an unknown option name
   raises `GmshError`), `mesh_size` sets `Mesh.MeshSizeMax`, and the file is merged into
   an empty model.
3. **Meshing decision.** `generate=None` (default): mesh only if the file contains no
   elements (a geometry file, or a `.geo` without a `Mesh` command). `generate=True`: always
   (re-)mesh, discarding any mesh in the file. `generate=False`: never mesh; a file without
   elements is then a `ValueError`. The mesh dimension is `dim` or the model's dimension.
   If `mesh_size` is given but no meshing happens, a warning says it was ignored.
4. `order` (if different from the current order) calls `gmsh.model.mesh.setOrder(order)`:
   2 gives line3 / tri6 / quad9 / tet10 / hex27. For quad8/hex20 ("serendipity") also pass
   `options={"Mesh.SecondOrderIncomplete": 1}`.
5. `save_msh="file.msh"` writes the Gmsh mesh (MSH 4.1 ASCII) - handy to keep the mesh
   that was generated from a `.geo`/STEP file.
6. The Gmsh model is converted with `from_gmsh_model` (see below) and returned.

Any Gmsh failure becomes a `GmshError` whose message contains the file name, Gmsh's
exception text and the last Gmsh error/warning lines, e.g.

```
GmshError: ...\bad.geo: '...\bad.geo', line 2: syntax error (foo)
```

`mesh_geometry(path, **kw)` is `load_mesh(path, generate=True, **kw)`.

### `from_gmsh_model(*, fix_orientation=True, prune_unused_nodes=True, source=None) -> Mesh`

Converts the **current** model of an open Gmsh session (use it after you built and meshed
geometry yourself, see [section 10](#10-using-the-gmsh-python-api-directly)). It reads all
nodes, all elements of all entities (one `ElementBlock` per element type) and all
physical groups. It does not change the Gmsh model.

### `write_msh(path, *, version=4.1, binary=False, save_all=None) -> Path`

Writes the current Gmsh model's mesh. `version` 4.1 (default, recommended) or 2.2 (for old
tools). `save_all=None` keeps Gmsh's default (`Mesh.SaveAll=0`, see
[gotcha 2](#g2)); `True` saves every element. Options are restored afterwards.

### `open_gui(path=None, *, wait=True)`

Starts the Gmsh GUI in a separate process with the current Python interpreter. `wait=True`
blocks until the window is closed and returns the exit code; `wait=False` returns the
`subprocess.Popen`.

### `gmsh_session(*, verbose=False, num_threads=None, read_config=False)`

Context manager yielding the `gmsh` module, initialized. It is **re-entrant**: if Gmsh is
already initialized it is reused and left open on exit; otherwise it is initialized and
always finalized on exit, even after an exception. `verbose=True` shows Gmsh's console
output (`General.Terminal`); user config files (`gmshrc`) are ignored unless
`read_config=True`, so results do not depend on someone's personal Gmsh settings.

## 3. Data model

### `Mesh`

| Member | Type | Notes |
|---|---|---|
| `nodes` | `(N, 3)` float64 | coordinates; z = 0 for 2D meshes |
| `node_tags` | `(N,)` int64 | Gmsh node tags, strictly increasing (row *i* has tag `node_tags[i]`) |
| `blocks` | `list[ElementBlock]` | one per element type, sorted by (dim, Gmsh type id) |
| `physical_groups` | `list[PhysicalGroup]` | sorted by (dim, tag) |
| `source` | `str \| None` | file the mesh came from |
| `dim` | int | highest element dimension (0 if no elements) |
| `n_nodes`, `n_elements` | int | `n_elements` counts domain elements only (dim == `mesh.dim`) |
| `element_types` | `list[str]` | block names, e.g. `['point1', 'line2', 'tri3']` |
| `bounding_box` | `(min xyz, max xyz)` | |
| `is_planar` | bool | all z equal (within 1e-12 x size) |
| `coordinates(ndim=None)` | `(N, ndim)` | default 2 columns for planar meshes with dim <= 2, else 3 |
| `node_indices(tags)` | int64 array | Gmsh node tags -> row indices (`KeyError` lists missing tags) |
| `blocks_of_dim(d)`, `domain_blocks()` | list | blocks of a dimension / of `mesh.dim` |
| `block(key)` | `ElementBlock` | by name (`"tri6"`) or Gmsh id (`9`) |
| `group(key, dim=None)` | `PhysicalGroup` | by name (exact, then case-insensitive) or tag |
| `group_names()` | list[str] | group labels in (dim, tag) order |
| `group_nodes(key, dim=None)` | int64 array | sorted node indices of the group |
| `group_elements(key, dim=None)` | `list[ElementBlock]` | the group's elements (blocks subset to the group's entities) |
| `signed_measures(block)` | float array | signed area (2D, planar) or volume (3D) from corner nodes |
| `fix_orientation()` | int | flip negative elements in place; returns how many |
| `prune_unused_nodes()` | int | remove nodes not used by any element; returns how many |
| `check()` | `MeshReport` | see [section 6](#6-orientation-and-mesh-checks) |
| `summary()` | str | multi-line overview |

`group(...)`: if a name exists in more than one dimension (e.g. a surface and a curve both
called `"top"`), it raises `ValueError` asking you to pass `dim=`. Unknown names raise
`KeyError` listing the available groups.

### `ElementBlock`

All elements of **one** element type, gathered from all geometric entities.

| Member | Type | Notes |
|---|---|---|
| `etype` | `ElementType` | see below |
| `connectivity` | `(n, num_nodes)` int64 | **0-based row indices into `mesh.nodes`**, Gmsh local node order |
| `element_tags` | `(n,)` int64 | Gmsh element tags |
| `entity_tags` | `(n,)` int64 | Gmsh geometric entity (curve/surface/volume) of each element |
| `name`, `dim`, `order`, `num_nodes` | | shortcuts to `etype` |
| `corner_connectivity` | `(n, num_corner_nodes)` | first-order (corner) nodes only |
| `len(block)` | int | number of elements |
| `subset(mask_or_indices)` | `ElementBlock` | a copy with the selected elements |

Getting coordinates of all elements at once (no Python loops):

```python
X = mesh.nodes[block.connectivity]      # (n_elements, nodes_per_element, 3)
```

### `ElementType`

| Member | Example (tri6) |
|---|---|
| `gmsh_id` | 9 |
| `gmsh_name` | `"Triangle 6"` |
| `name` | `"tri6"` |
| `family` | `"triangle"` |
| `dim`, `order` | 2, 2 |
| `num_nodes`, `num_corner_nodes` | 6, 3 |
| `local_coords` | `(6, 2)` reference coordinates, read-only |
| `reverse_permutation` | `[0, 2, 1, 5, 4, 3]`: `conn[:, perm]` is the same element with opposite orientation |

`get_element_type(gmsh_id)` and `element_type_from_name("tet10")` return these objects.

### `PhysicalGroup`

| Member | Notes |
|---|---|
| `dim`, `tag` | Gmsh physical group dimension and tag |
| `name` | `""` if the group has no name in Gmsh |
| `label` | `name`, or `"1D:3"` for unnamed groups |
| `entity_tags` | geometric entities in the group |
| `node_indices` | sorted row indices of **all** nodes on those entities, including the end points of curves and the edges of surfaces |

### `MeshReport` (`mesh.check()`)

| Field | Meaning |
|---|---|
| `n_nodes`, `n_elements` | counts (per block name) |
| `inverted` | per block: elements with negative area/volume (2D only if the mesh is planar) |
| `degenerate` | per block: zero-size elements or elements with a repeated node |
| `unused_nodes` | nodes not referenced by any element |
| `duplicate_nodes` | coincident node pairs (distance <= 1e-10 x size): usually an unconnected seam |
| `warnings` | readable hints (see below) |
| `ok` | True if there are no inverted / degenerate elements and no unused / duplicate nodes |

Warnings you may see:

- *no elements of dimension 1 (or 2) ... put boundary curves/surfaces in Physical groups
  (Mesh.SaveAll=0 drops unassigned elements when saving)* - see [gotcha 2](#g2).
- *no physical groups defined* - see [gotcha 1](#g1).
- *physical group 'x' has no elements* - the group exists but its elements were not saved
  or it is empty.
- *2D mesh is not in an x-y plane; element orientation not checked* - a shell or a 2D part
  drawn in another plane.

## 4. Physical groups: how BCs find their nodes

Physical groups are the link between "the left edge is clamped" and actual degrees of
freedom. A typical use with 2 DOFs per node (dof = 2 * node_index + component):

```python
import numpy as np
from fea.mesh import load_mesh

mesh = load_mesh("examples/geometry/plate_with_hole.geo")
xy = mesh.coordinates()                       # (N, 2)

# Dirichlet: u_x = u_y = 0 on every node of the curve group "left"
fixed = mesh.group_nodes("left")
fixed_dofs = np.concatenate([2 * fixed, 2 * fixed + 1])

# Neumann: uniform traction t = (10, 0) N/mm on the edges of "right" (line2 elements)
F = np.zeros(2 * mesh.n_nodes)
t = np.array([10.0, 0.0])
for block in mesh.group_elements("right"):    # one block per element type (line2 here)
    a, b = block.connectivity[:, 0], block.connectivity[:, 1]
    length = np.linalg.norm(xy[b] - xy[a], axis=1)
    for node in (a, b):                       # linear edge: half of t*L to each end node
        for comp in (0, 1):
            np.add.at(F, 2 * node + comp, 0.5 * t[comp] * length)
print(F.sum())                                # 500.0 = 10 N/mm * 50 mm
```

Things to know:

- `group_nodes` includes the **end points** of curves (and the boundary curves of
  surfaces). The corner node at (0, 0) belongs to `left` *and* to a `bottom` group if
  you define one - fine for Dirichlet BCs, but do not add point loads twice.
- `group_elements` returns the group's elements of the **group's own dimension**: edges
  for a curve group, faces for a surface group, cells for the domain group. For
  quadratic meshes these are `line3` / `tri6` blocks - integrate with the matching edge
  shape functions.
- A point group (`Physical Point("tip_top")`) gives exactly one node: a natural place for a
  concentrated load.
- A mesh can have several domain groups (e.g. two materials): `group_elements("steel")`
  gives just those cells.
- Group names are looked up exactly first, then case-insensitively. Use unique names
  across dimensions, or pass `dim=`.

<a id="node-ordering"></a>
## 5. Element types and node ordering

Connectivity keeps **Gmsh's local node order**. Reference coordinates (from
`etype.local_coords`; always use those in code rather than copying this table):

| Element | Gmsh id | Nodes (reference coordinates, in order) |
|---|---|---|
| line2 | 1 | (-1), (1) |
| line3 | 8 | (-1), (1), (0) - **end nodes first, mid node last** |
| tri3 | 2 | (0,0), (1,0), (0,1) |
| tri6 | 9 | tri3 + (.5,0), (.5,.5), (0,.5) - mid-sides of edges 0-1, 1-2, 2-0 |
| quad4 | 3 | (-1,-1), (1,-1), (1,1), (-1,1) |
| quad8 | 16 | quad4 + (0,-1), (1,0), (0,1), (-1,0) |
| quad9 | 10 | quad8 + (0,0) |
| tet4 | 4 | (0,0,0), (1,0,0), (0,1,0), (0,0,1) |
| tet10 | 11 | tet4 + (.5,0,0), (.5,.5,0), (0,.5,0), (0,0,.5), **(0,.5,.5), (.5,0,.5)** - edges 0-1, 1-2, 2-0, 0-3, **2-3, 1-3** |
| hex8 | 5 | (-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1), then the same at z = +1 |
| hex20 | 17 | hex8 + mid-edges 0-1, 0-3, 0-4, 1-2, 1-5, 2-3, 2-6, 3-7, 4-5, 4-7, 5-6, 6-7 |
| wedge6 (prism) | 6 | (0,0,-1), (1,0,-1), (0,1,-1), (0,0,1), (1,0,1), (0,1,1) |
| pyramid5 | 7 | (-1,-1,0), (1,-1,0), (1,1,0), (-1,1,0), (0,0,1) |
| point1 | 15 | a single node |

**Other programs order some of these differently.** The corner nodes agree; the
mid-side nodes of 3D elements do not:

| Element | Gmsh -> VTK / Abaqus (`other = gmsh_conn[:, perm]`) |
|---|---|
| tet10 | `perm = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]` (Gmsh nodes 8 and 9 swapped) |
| hex20 | `perm = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12, 14, 15]` (VTK order) |
| tri6, quad8, quad9, tet4, hex8 | identical |

So if you take shape functions from a textbook or from Abaqus' manual, either reorder the
connectivity once after import, or (better) write the shape functions so that node *i*
sits at `etype.local_coords[i]`, and test them: N_i(local_coords[j]) must be 1 if i == j else 0.

## 6. Orientation and mesh checks

`signed_measures` uses the element's corner nodes: in 2D the signed area from x and y
(positive = counter-clockwise), in 3D the signed volume (positive = right-handed node
order). With the default `fix_orientation=True`, `load_mesh`/`from_gmsh_model` flip every
negative element by reordering its nodes with `etype.reverse_permutation` (mid-side nodes
are permuted consistently). Elements in a non-planar 2D mesh (shells) are left alone.

Why this is needed: a `.geo` surface whose curve loop is clockwise gives clockwise
triangles (negative area in x-y), but Gmsh's own Jacobian determinants are measured
against the surface normal and are **positive anyway**, so Gmsh will not warn you. With
`--no-fix-orientation`:

```
python -m fea info cw.geo --no-fix-orientation
...
Mesh check: PROBLEMS FOUND
  inverted:          tri3: 42
  warnings:
    - 42 inverted element(s); call Mesh.fix_orientation()
```

Without the fix, a stiffness matrix computed from these elements would have the wrong sign
of det(J) - integrals with `abs(det J)` survive, anything else (e.g. orientation-dependent
loads) is wrong.

## 7. File formats

| Read by Gmsh | Extension | Notes |
|---|---|---|
| Gmsh MSH 4.1 | `.msh` | **recommended**; keeps the full geometric entity structure |
| Gmsh MSH 2.2 | `.msh` | older format; physical groups and names survive, entity structure is rebuilt from element tags only |
| I-deas universal | `.unv` | |
| Nastran bulk data | `.bdf`, `.nas` | |
| VTK legacy | `.vtk` | |
| Medit | `.mesh` | |
| MED (Salome) | `.med` | |
| STL | `.stl` | surface triangles only |
| Gmsh script | `.geo` | meshed on import unless it contains a `Mesh` command |
| STEP / IGES / BREP / XAO | `.step` `.stp` `.iges` `.igs` `.brep` `.xao` | CAD geometry, always meshed on import; STEP/IGES come in **mm** |

**Not readable:** Abaqus `.inp`, LS-DYNA `.key`, SU2 `.su2` (Gmsh can only write them).
Export from your pre-processor as one of the formats above, or export the CAD geometry as
STEP and mesh it with Gmsh.

Binary MSH (`--binary`) reads back identically and is smaller for big 3D meshes.

## 8. Working in the Gmsh GUI

Open it with `python -m fea gui` (or `python -m fea gui part.geo`, or `gmsh` with the venv
active). A typical session for a 2D part:

1. *File > New* (choose a `.geo` name) or *File > Open* an existing `.geo` / STEP file.
2. Build geometry: *Modules > Geometry > Elementary entities > Add > Rectangle / Disk / Point /
   Line ...*; *Boolean > Difference* to cut holes (OpenCASCADE kernel).
3. **Physical groups**: *Modules > Geometry > Physical groups > Add > Surface*, type a
   name (e.g. `plate`) in the small dialog, click the surface, press `e` to end the
   selection. Repeat with
   *Add > Curve* for every edge that gets a BC or load (`left`, `right`, ...), and
   *Add > Point* for point loads.
4. Mesh: *Modules > Mesh > 2D* (*3D* for solids); *Refine by splitting* or
   *Tools > Options > Mesh > General > Element size factor / Max element size* to change
   the size; *Set order 2* for quadratic elements.
5. *File > Save Mesh* writes `<name>.msh` next to the `.geo`.
6. In a terminal: `python -m fea info <name>.msh`.

Everything you do in the GUI is **appended as script commands to the open `.geo` file**,
so the `.geo` reproduces your model (and `load_mesh("<name>.geo")` re-meshes it).
*Tools > Visibility* lists entities and their tags; *Tools > Statistics* shows element
counts and quality.

## Gmsh gotchas

<a id="g1"></a>
**1. Physical Groups are required for boundary conditions.**
The mesh alone does not know which edge is "fixed". Put the domain *and every boundary
with a BC or load* into a named physical group; the solver gets them with
`mesh.group_nodes("left")` / `mesh.group_elements("right")`. A model without physical groups
still imports (all elements are there) but `check()` warns *no physical groups defined*.

<a id="g2"></a>
**2. Saving drops elements that are not in a physical group (`Mesh.SaveAll=0`).**
As soon as a model has **any** physical group, Gmsh writes **only** elements that belong to
physical groups (and only their nodes) to the `.msh` file. Example: a rectangle with just
`Physical Surface("plate")` reopens with triangles only - all boundary edges are gone, and
the importer warns *no elements of dimension 1*. Node sets of groups survive, but edge
elements for traction loads do not. Fixes, best first:
- add `Physical Curve(...)` (2D) / `Physical Surface(...)` (3D) for every loaded boundary;
- or save with `Mesh.SaveAll=1`, which keeps everything (GUI: *File > Export*, choose the
  `.msh` format and tick *Save all elements* in the options dialog; Python:
  `write_msh(path, save_all=True)`; command line: `--opt Mesh.SaveAll=1`).
Meshes generated in memory (`load_mesh("x.geo")`, `from_gmsh_model()`) always contain all
elements; the loss only happens when writing a file.

**3. Clockwise curve loops give clockwise elements.**
See [section 6](#6-orientation-and-mesh-checks). Draw curve loops counter-clockwise if you
can; the importer fixes it otherwise. OpenCASCADE shapes (`Rectangle`, `Disk`) are
counter-clockwise already. Tetrahedra from Gmsh come out positive.

**4. STEP/IGES are in millimetres.**
Gmsh's OpenCASCADE reader converts CAD units to mm, and `gmsh.write("x.step")` labels the file
in mm. If you want metres: `--opt Geometry.OCCTargetUnit=M` on the command line or
`load_mesh("part.step", options={"Geometry.OCCTargetUnit": "M"})`. Pick one unit system and
make the material data match (mm + N + MPa, or m + N + Pa). A STEP file has no mesh: it is
always meshed on import (use `mesh_size=` / `--size`).
Careful if you use the Gmsh API yourself: OpenCASCADE keeps the unit in a process-wide
setting that survives `gmsh.finalize()`. After one STEP import with `"M"`, later imports
*and* `gmsh.write("x.step")` in the same Python process keep working in metres even with the
option back at `""`. `load_mesh` handles this for you (it always sets the unit explicitly and
puts OCC back to mm afterwards); in your own scripts set `Geometry.OCCTargetUnit` explicitly
(`"MM"` or `"M"`) before every STEP/IGES import or export.

**5. Higher-order node ordering is Gmsh's.** tet10 nodes 8/9 and hex20 mid-edge nodes are
ordered differently from VTK/Abaqus - see [section 5](#node-ordering).

**6. Abaqus `.inp` cannot be read.** Neither can `.key` or `.su2` - see [section 7](#7-file-formats).

**7. A `.geo` with `Mesh 2;` (or `Mesh 3;`) is meshed while it is read.**
The importer then treats it like a mesh file: `--size`/`mesh_size` are ignored with a
warning. Use `python -m fea mesh` / `load_mesh(..., generate=True)` to re-mesh, or remove the
`Mesh` line (the example `.geo` files have none).

**8. Selecting entities by coordinates needs a tolerance.**
OpenCASCADE bounding boxes are padded by about 1e-7, so `x == 0` style comparisons fail. In
`.geo`: `Curve In BoundingBox{-eps, -eps, -eps, eps, W+eps, eps}` with e.g. `eps = 1e-3`; in
Python: `gmsh.model.getEntitiesInBoundingBox(xmin, ymin, zmin, xmax, ymax, zmax, dim)` with the
same padding. Then check the result (the example scripts assert the expected count).

**9. MSH 2.2 vs 4.1.** Prefer 4.1 (default everywhere here). MSH 2.2 loses the geometric
entity structure (all elements look like they come from one entity per group); physical
groups and names survive, which is what the solver needs.

**10. Gmsh needs `synchronize()` after `occ.*` / `geo.*` calls** before
`addPhysicalGroup`, `getEntities` or meshing - otherwise the model looks empty.

**11. Gmsh has no units and no materials.** Lengths are whatever you typed. All examples are
in mm.

## 10. Using the Gmsh Python API directly

Always use `gmsh_session()` instead of bare `gmsh.initialize()` / `gmsh.finalize()`: it
cleans up after errors, keeps the console quiet and ignores personal Gmsh config files.

```python
from fea.mesh import gmsh_session, from_gmsh_model, write_msh

with gmsh_session(verbose=False) as gmsh:
    occ = gmsh.model.occ
    plate = occ.addRectangle(0, 0, 0, 100, 50)
    hole = occ.addDisk(50, 25, 0, 10, 10)
    (surf,), _ = occ.cut([(2, plate)], [(2, hole)])
    occ.synchronize()

    eps = 1e-3
    left = gmsh.model.getEntitiesInBoundingBox(-eps, -eps, -eps, eps, 50 + eps, eps, 1)
    gmsh.model.addPhysicalGroup(2, [surf[1]], name="plate")
    gmsh.model.addPhysicalGroup(1, [t for _, t in left], name="left")

    gmsh.option.setNumber("Mesh.MeshSizeMax", 3.0)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)          # optional: tri6
    mesh = from_gmsh_model(source="plate (API)")
    write_msh("plate.msh")               # optional, MSH 4.1
```

A complete, runnable version (L-bracket) is `examples/build_geometry_with_api.py`.

If you call `gmsh.open()` yourself: after any failed `gmsh.open()` (missing file, syntax
error) Gmsh 4.15 silently loads **nothing** on later `gmsh.open()` calls in the same session
(the log says *"I'm busy! Ask me that later..."*). `load_mesh` avoids this by using
`gmsh.clear()` + `gmsh.merge()`; do the same, or finalize and re-initialize Gmsh.
