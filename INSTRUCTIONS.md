# MEGN453 FEA App: Team Instructions

How to install the app, set up a model, and run and read an analysis. It covers 2D and 3D
linear-elastic static analysis, from geometry to stress results.

**Contents:** [1. Install](#1-install-once) · [2. Start](#2-start-the-app) ·
[3. Run an analysis](#3-run-an-analysis-step-by-step) · [4. Read results](#4-read-the-results-correctly) ·
[5. Units](#5-units) · [6. Troubleshooting](#6-troubleshooting) · [7. Limits](#7-limits) ·
[8. For developers](#8-for-developers)

---

## 1. Install (once)

You need:

- **Windows 10 or 11.**
- **Python 3.10 or newer** from <https://www.python.org/downloads/>. In the installer,
  tick **"Add python.exe to PATH"**.
- **Internet** the first time you start the app (it downloads about 400 MB of packages).
- **SolidWorks** only if you want to open `.sldprt` files directly (see §3.1).

Get the code. Pick one way:

- **GitHub Desktop:** *File → Clone repository → reicallighan/453-Final-Project*.
- **Command line:**
  ```bat
  git clone https://github.com/reicallighan/453-Final-Project.git
  ```
- **No git:** on GitHub, use *Code → Download ZIP* and unzip it.

> Until the work is merged into `main`, switch to the branch **`feature/gmsh-mesh-import`**
> (GitHub Desktop: *Current branch*; command line: `git checkout feature/gmsh-mesh-import`).

## 2. Start the app

Double-click **`FEA App.bat`** in the project folder.

- **First start:** a black window sets everything up. This takes a few minutes, and then the
  app opens. If Windows *Smart App Control* is on, the very first start can take an extra
  minute while Windows checks the new files.
- **After that:** the app opens directly.
- **Shortcut:** drag a model file (`.step`, `.sldprt`, `.stl`...) or a saved project
  (`.feaproj`) onto `FEA App.bat` to open it straight away.
- **Desktop shortcut:** right-click `FEA App.bat` → *Show more options → Send to → Desktop*.

## 3. Run an analysis, step by step

![Main window: model tree on the left, 3D view on the right](docs/images/1_model_fixtures_loads.png)

The **toolbar** runs left to right in the order you use it. The **sidebar** lists everything
in the model; double-click an item to edit it, or press **Delete** to remove it. The **Checks**
box shows what is still missing (yellow ⚠) before you can solve.

- **Undo / Redo** (the ‹ › arrows, **Ctrl+Z** / **Ctrl+Y**) take back any change to split
  lines, fixtures, loads, mesh controls, material and settings. Hover over the arrow to see what
  it will undo. Meshing and solving are not undone; mesh and solve again afterwards.
- **Save** (**Ctrl+S**) keeps the whole set-up in one `.feaproj` file (see §3.11).
  **File → Open recent** lists the last 8 files you opened or saved.

### 3.1 Get a model

- **Open...** accepts:
  - **FEA project** (`.feaproj`): a model you saved earlier, with everything you set up.
  - **STEP / IGES** (`.step`, `.stp`, `.iges`): the best choice for CAD parts.
  - **SolidWorks part** (`.sldprt`): works only on a PC with SolidWorks installed. The app asks
    SolidWorks to convert the part in the background (10–60 s), and your file is not changed.
    Without SolidWorks: in SolidWorks use *File → Save As → STEP AP214*.
  - **STL** (`.stl`): works, but STL files store no units, so the app asks what unit the part
    was exported in (mm, cm, m or inches). Each choice shows the size the part would have, so
    pick the one that looks right. Flat sides may be split into several faces. In an STL, holes and fillets are made of flat facets: fine for
    displacements, but the peak stress at a hole or fillet comes out too high and keeps rising
    as the mesh is refined. **For stresses at holes and fillets, open the `.sldprt` or a STEP
    file instead.**
  - **Gmsh files** (`.geo`, `.msh`). A `.msh` file that holds only the solid's elements (no
    faces or edges) works too: the app finds its outside and splits it into faces at sharp
    edges, so you can still pick faces for fixtures and loads.
- **New shape...** makes a rectangle or plate with hole (2D), or a box or cylinder (3D), with
  your dimensions. It's good for quick checks against hand calculations. *Two bonded strips*
  (2D) and *Two bonded blocks* (3D) are parts made of two pieces, for trying two materials.

### 3.2 Select where things go

Choose **Select: Faces / Edges / Points** in the toolbar, then **click** in the 3D view.
The selection turns yellow.

- **Ctrl+click** adds or removes items from the selection.
- **Clicking empty space** clears the selection.
- Mouse: **left-drag** rotates, **right-drag** zooms, **middle-drag** pans, and **R** resets the view.

2D models put fixtures and loads on **edges**. 3D models use **faces** (or points).

### 3.3 Split lines: put a fixture or load on part of a face (optional)

![Split lines: a plane split and a round patch carrying a pressure](docs/images/8_split_lines.png)

A fixture or load covers a whole face. To use only part of a face (half of the top, or a round
pad where a load sits), split the face first, as with a split line in SolidWorks. Select the
face, click **Split line** (Ctrl+K) and choose a type:

- **Plane:** cuts the selected faces where a plane crosses them. Pick the normal (**X**, **Y**,
  **Z** or a custom vector) and a point the plane goes through. For an X plane only the point's
  x matters, so "X = 50" cuts at x = 50 mm.
- **Circle:** cuts a round patch (centre and radius) out of the selected face, e.g. the
  footprint of a load pad, washer or bolt head. The circle sits square to the face at its centre.

Press **Pick on model** and click the part to set the point or centre. In 2D models, split lines
divide the selected **edges** instead (the plane becomes a line across the x-y plane).

- The part stays one solid, and the new faces appear in the lists and in the view.
- Fixtures and loads already on a face that you split stay on all of its pieces.
- **Split lines** in the sidebar lists them. Double-click one to change it, or press **Delete**
  to remove it; the pieces join up again, and a fixture or load on one piece then covers the
  whole face.
- Changing a split line clears the mesh: mesh again before solving.
- Split lines work on STEP / IGES, SolidWorks parts and *New shape* models. They do not work on
  STL files (open the part as STEP or `.sldprt`) or `.msh` files.

### 3.4 Add fixtures (supports)

![Add fixture dialog](docs/images/7_fixture_dialog.png)

Select the face, edge or point, then click **Add fixture** and pick a **Type**:

| Type | Select | What it does |
|---|---|---|
| **Fixed (all directions)** | faces, edges or points | Clamped: the selection cannot move at all. |
| **Fixed in selected directions** | faces, edges or points | Tick X, Y and/or Z; only those directions are held (e.g. fix only Y). |
| **Roller / slider** | faces (2D: edges) | No motion *through* the face; it can slide along it. Works on faces at any angle and on curved faces, not just faces lined up with X, Y or Z. |
| **Pin / hinge** | the inside face(s) of a **round hole** (2D: the hole's edge) | The hole cannot move sideways, so the part can only **rotate about the hole's axis**. Tick *Also stop sliding along the hole axis* to stop it sliding along the pin too. |
| **Enforced displacement** | faces, edges or points | The ticked directions **move by the amount you type** (0 holds them in place); unticked directions are free. Use it to pull, push or bend a part by a known amount. The reaction force at this support (sidebar → Results, report) is the force needed. |

> ⚠ A pin alone lets the part spin around it. Add a second support (e.g. a roller at the
> other end), or the solve reports "not held well enough".

The dialog stays open while you click in the view; its list ticks whatever you select.
Fixtures are drawn in the view: blue cones (fixed), balls (roller), a pin through the hole
(hinge), blue arrows along the motion (enforced displacement).

### 3.5 Add loads

![Add load dialog](docs/images/2_add_load_dialog.png)

Click **Add load** and pick one of these:

| Type | Default unit | Notes |
|---|---|---|
| **Force** | N | Pick a direction (±X/±Y/±Z or a custom vector). **Total** shares the force over everything selected; **Per item** gives *each* selected face, edge or point the full force, the same as SolidWorks' "Per item". |
| **Pressure** | MPa | Acts perpendicular to the surface. Positive pushes **into** the part. |
| **Traction** | MPa | Force per area in a direction you choose. |
| **Moment** | N·mm | Twists the selected faces (2D: edges) or points about an axis you choose (right-hand rule: thumb along the axis, fingers show the turn). In 2D it is about Z: **+Z** is counter-clockwise, **−Z** clockwise. The app spreads it over the selection as forces that add up to the moment and no net force. |
| **Bearing load** | N | A pin or bolt pushing on a **round hole**: select the inside face(s) of the hole (2D: its edge) and the direction of the force (across the hole). Like SolidWorks' bearing load, the force is spread over the half of the hole facing the load as a cosine-shaped pressure: largest in line with the force, zero at the sides and on the back half. |

**Units of a load.** The list next to **Magnitude** sets the unit you type the load in:
N, kN, lbf or kip for forces and bearing loads; MPa, kPa, Pa, GPa, bar, psi or ksi for
pressures and tractions; N·mm, N·m, kN·m, lbf·in, lbf·ft or kip·ft for moments. Changing the
unit converts the number, so the load stays the same (2500 N becomes 2.5 kN); then type the
value you want. The sidebar, reports and the project file show the load in the unit you chose,
even after switching between SI and US units. It starts in the unit of the SI / US setting.

**A force at any point of the part:** in the load dialog set **Apply to → A point anywhere
on the part**, press **Pick on model** and click the spot in the 3D view (or type x, y, z in
mm). The force acts at the mesh node nearest to that point.

> ⚠ When you compare with SolidWorks, check its *Total* vs *Per item* setting. That alone can
> make a factor-of-2 difference.

Red arrows show loads; a moment shows as arrows circling its axis.

### 3.6 Assign a material

![Material library](docs/images/3_material_library.png)

Open **Material library**. It works like SolidWorks' material dialog: libraries and their
categories (Steel, Iron, Aluminium Alloys, ...) on the left, with a **Search** box, and the
selected material's properties on the right. Pick a material and click **Apply** (or
double-click it). You can switch the stress units (MPa, GPa, psi, ksi).

- **Built-in materials:** common steels, aluminium, copper and titanium alloys with typical
  handbook values. They are there on every PC.
- **SOLIDWORKS Materials, SOLIDWORKS DIN Materials, ...:** on a PC with SolidWorks installed, the
  app reads SolidWorks' own material libraries, so you can pick exactly the material your
  SolidWorks study uses (for example *6063-T6* or *6061-T6 (SS)*) with the same values.
  SolidWorks' custom material libraries are not read. Greyed materials cannot be used (the
  tooltip says why, e.g. no elastic modulus). For a material that has no yield strength in
  SolidWorks (cast iron, for example), the tensile strength is used for the factor of safety.
- **Custom materials (this project):** **New custom material...** adds your own (E, ν, yield,
  density if you want gravity, and thermal expansion α if you want a temperature change).

The project file keeps the material's values, so a teammate without SolidWorks can still open
a project that uses a SolidWorks material.

**Comparing with SolidWorks?** Check that both use the same material: library values differ
(SolidWorks' *6063-T6* has a yield strength of 215 MPa, the built-in *Aluminum 6061-T6* 276 MPa),
and the factor of safety changes with them.

**Several materials (parts made of bonded pieces).** A STEP file with several solids, or *New
shape → Two bonded blocks*, has several **bodies**. Bodies that touch are bonded: they share
the nodes on the faces between them, as if glued. To give some bodies another material, use
*Model → Material of bodies...* (Ctrl+Shift+M), or pick a row in the material library and
click **Assign to bodies...**. Choose the material, then click a face of each body in the
3D view (Ctrl+click for several), or tick the bodies in the list. Bodies you leave out keep
the model's main material. The assignments are listed under **Material** in the sidebar
(double-click to edit, Delete to remove) and are saved in the project. Gravity and ΔT need the
density and α of every material used. Each body is checked against **its own** yield strength.
Stress jumps where two materials meet, so it is not averaged across the bond: the colour plot
shows the higher of the two sides there, and the factor of safety is the lower of the two
(each side's own stress against its own yield strength). If you open a STEP file whose solids
overlap, each overlap becomes a body of its own (the Checks panel says so), and solids that
touch nothing else are separate pieces that need their own fixtures.

**2D models only:** double-click *Thickness ...* in the sidebar to set the plate thickness and
plane stress or plane strain.

### 3.7 Mesh

Click **Mesh**. The defaults are good: **quadratic** elements and an automatic size of about
half the part's thinnest section.

- **Smaller size:** more accurate, but slower.
- **Avoid "Linear" elements.** They are far too stiff in bending: deflections can come out 3–5×
  too small. The app warns you if you use them.

**Mesh control (finer elements in one place).** *Model → Mesh control...* (Ctrl+Shift+G): pick
points, edges or faces and an element size. The elements there get that size and grow
smoothly to the normal size further away, like a SolidWorks mesh control. Use it at holes,
fillets and wherever the stress changes quickly, instead of making the whole mesh fine. Mesh
controls are listed under **Mesh** in the sidebar (double-click to edit, Delete to remove);
mesh again after changing them.

### 3.8 Solve

Click **Solve** (F5). In the dialog you can turn on:

- **Gravity** (self-weight). Needs the material's density.
- **Temperature change ΔT** of the whole part. It needs the material's thermal expansion α:
  every library material has it, and custom materials can have one. A part that is free to
  grow only gets bigger; supports that stop it growing cause thermal stress (a fully
  restrained steel bar heated by 50 °C reaches about −117 MPa).

The part needs a material, at least one fixture, and something that loads it: a load,
gravity, a temperature change or an enforced displacement. Gravity and ΔT are listed under
**Loads** in the sidebar.

Meshing, solving and convergence studies run in the background: a small window shows the
elapsed time, and the 3D view keeps redrawing. **Cancel** stops waiting for a solve; a
convergence study **Stop**s after the mesh it is working on and keeps the finest result.

### 3.9 Look at the results

![Results view](docs/images/4_results_von_mises.png)

- **Results view** panel (bottom left):
  - **Show** chooses the result: displacement (total or X/Y/Z), von Mises stress, factor
    of safety, principal stresses, Tresca, and any stress or strain component.
  - **Colors:** *SolidWorks* (default) runs blue (low) → green → red (high), like SolidWorks;
    for factor of safety, red means low safety. *Single hue* is a light-to-dark scale (two
    colours meeting at grey for results with + and − values, such as stress X). It stays
    readable for colour-blind readers and in black-and-white prints.
  - **Yield strength on the legend:** for von Mises and Tresca stress, a black line across
    the colour bar, labelled *Yield*, marks the material's yield strength. It only appears
    when the stress goes past yield somewhere, and a red note below the bar then gives the
    largest stress (*Max 282 MPa exceeds the yield strength 250 MPa*). Below yield, the note
    gives the factor of safety instead. With several materials there is a line per yield
    strength (*Yield 100*, *Yield 250*), and the note compares each material's own peak stress with
    its own yield.
  - **Factor of safety = 1 on the legend:** when showing the factor of safety, a line marks
    1 on the colour bar if some of the part is below it (yielding), and the note gives the
    lowest value.
  - **Min / max labels** marks where the shown result is largest and smallest on the part.
    The box at the top left gives both values and their x, y, z positions (undeformed, in mm).
  - **Deformed shape** draws the part bent, magnified by the "x" factor (exaggerated so you can
    see it). The thin outline is the undeformed part. **Animate** swings the part between its
    undeformed and deformed shape (press **Stop** to end); it works in section view too.
  - **Graph...** plots a result along the part (see below).
  - **Section** (3D) cuts the part with a plane to show the result *inside*. Choose X, Y or Z,
    drag the slider to move the cut, and tick **Flip** to keep the other half.
  - **Probe**: press it, then click the part to read the result there. Each click adds a
    label (P1, P2, ...) with the value at the nearest node; the list below gives its x, y, z
    and also von Mises stress, displacement and factor of safety (right-click → *Copy all*).
    **Clear** removes them. Probes stay when you change **Show**.
  - **Save: Picture...** saves the view as PNG / JPG; **Report...** saves a report (PDF or
    web page) with the model, material, supports, loads, mesh, a picture of the view, peak
    results with their locations, reactions per support and the equilibrium checks.
    **Data...** saves every result at every node: a **CSV** table (node, x, y, z,
    displacements, stresses, strains, factor of safety) for Excel, MATLAB or Python, or a
    **ParaView `.vtu`** file (the mesh with every result, plus the material and body of each
    element). Values are in the units shown (SI or US). All three are also in the **File**
    menu (*Export results...*, Ctrl+E).
  - **Math...** (also *Help → Show the math...*) writes out the solve with this model's own
    numbers: the material matrix D, one element's nodes, Gauss points, B matrix and stiffness
    kₑ = Σ BᵀDB det J w, the assembled K and load vector F, the supports and the reduced
    system K u = F, the displacements, that element's strains and stresses, and the reactions
    with the equilibrium check. Pick any element at the top. Whole matrices are printed up to
    40 rows, so mesh a 2D rectangle coarsely with linear elements to see every number of K.
    **Save HTML...** keeps the page for a report.
  ![Section view with two probes](docs/images/9_section_probe.png)
- **Sidebar → Results** lists max displacement, max von Mises, min factor of safety,
  reactions and the equilibrium check, and the **beam results**: max bending moment, max
  shear force, max bending stress, max transverse shear stress, max axial strain and max shear
  strain. The model is treated as a beam along its longest side (X for a box 100 long): it is
  cut across that side at every node position and the forces beyond each cut are added up,
  as in a hand calculation, so V and M are exact by equilibrium (a cantilever gives V = P and
  M = P·(L − x) at every cut). Bending stress is the normal stress along the beam (σxx for an
  X beam), transverse shear stress the shear stress on a cross-section (√(τxy² + τxz²)),
  axial strain εxx, and shear strain the largest engineering shear strain γmax = ε1 − ε3.
  Hover over a line to see where the maximum is; double-click the stress or strain lines to
  colour the model by that component. The largest stresses are often at a support or a point
  load (a stress concentration), not where beam theory puts them.
- **Solver report...** gives the full numbers: peaks, reactions, and all equilibrium and
  compatibility checks of the governing equations.
- **Model view** returns to editing. Changing anything marks the results "out of date";
  solve again.

**Displacement graph (Graph...)**

![Displacement graph](docs/images/6_graph.png)

The graph cuts the part into slices along X, Y or Z and plots one value per slice. It opens on
the largest displacement component along the part's longest direction, which for a beam is
its deflection curve. Change **Show** for any other result, and **Per slice** for the
largest magnitude, average, maximum or minimum in each slice. For von Mises and Tresca
stress, a dashed red line shows the yield strength, and the legend says whether it is exceeded
(one line per material, in its own colour and dash, if the part has several).
(When the yield strength is far above the curve, only the legend shows it.) **Export CSV...** saves the
numbers for Excel or a report; the toolbar zooms and saves the picture.

### 3.10 Mesh convergence (recommended before trusting a result)

![Convergence results](docs/images/5_convergence.png)

Click **Convergence** (F6) and then **Run**. The app re-meshes finer where the error is
highest, solves again, and repeats until the results change by less than 2 %. It then shows
the table and graphs above, and the model shows the finest mesh's result.

### 3.11 Save and open your work

**File → Save** (Ctrl+S) writes one `.feaproj` file with the part, split lines, fixtures, loads,
mesh controls, material (also your custom materials), mesh settings, gravity and units. Open it
again with **Open...**, or drag it onto `FEA App.bat`. The file contains a copy of the part,
so it still opens if the original STEP / STL file is moved; send it to a teammate as it is.

By default the mesh and results are **not** saved (they can be large and are quick to make
again): after opening, click **Mesh** and **Solve**. To keep them, tick **File → Save mesh and
results in project files** (the app remembers this). Opening such a file puts the exact mesh
back, including a mesh refined by a convergence study, and solves it again, so the same results
appear at once. The title bar shows `*` when there are unsaved changes, and the app asks before
closing or opening another model.

## 4. Read the results correctly

- **Trust displacement and stresses *away from* sharp corners, point loads and fixed edges.**
  The peak stress right at a fully fixed face corner or under a point load is a *stress
  singularity*. It keeps rising as the mesh gets finer, in every FEA program. The convergence
  study detects this and tells you. Report the stress a little away from those spots, or in
  the middle of a span.
- **Holes and fillets are real stress concentrations; they converge.** The convergence study
  refines around them, and their peak stress settles (e.g. a plate with a hole settles at the
  textbook value, Kt ≈ 2.5 on the net section). This holds for STEP / SolidWorks geometry with
  truly round holes; see the STL note in §3.1.
- **Comparing with SolidWorks:** use the same force type (Total / Per item), material and
  fixtures. Displacements should then agree to within about 1 %. On our test beam they matched
  to 4 digits: 5.735 mm in both. Peak stresses at the fixed end will not match, for the reason
  above.
- **Factor of safety** = yield strength ÷ von Mises stress (each body's own yield strength).
  Below 1 means yielding; the sidebar marks it, and the colour bar marks 1.

## 5. Units

**View → Units** switches between SI and US customary units. Every dialog, the sidebar, the
results, probes, graphs and reports then use the chosen units, and the project file
remembers them. (The model is always solved in SI; only what you see and type changes.)
Loads can also be typed in other units (kN, kip, ksi, N·m, ...); see §3.5.

| Quantity | SI (default) | US customary |
|---|---|---|
| Length, displacement | mm | in |
| Force | N | lbf |
| Moment | N·mm | lbf·in |
| Stress, pressure, E, G | MPa (= N/mm²) | psi |
| Density | kg/m³ | lb/in³ |
| Gravity | m/s² | ft/s² |
| Temperature change ΔT | °C (= K) | °F |
| Thermal expansion α | 1/°C | 1/°F |

STEP, IGES and SolidWorks parts are read in mm automatically (shown in inches when you pick
US units). For STL files the app asks for the unit when you open them. The app also remembers
your unit choice for the next start.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| "Could not find Python" | Install Python 3.10+ from python.org with **Add to PATH** ticked, then start again. |
| First start is very slow or seems stuck | Normal: the packages are downloading, then setup runs a quick installation check while Windows Smart App Control approves the new files. Give it a few minutes. |
| "Windows Smart App Control is still checking..." or "An Application Control policy has blocked this file" | Windows has not finished approving the new 3D-library files yet (only right after installing). Wait a minute and start again. If it never goes away, Smart App Control is permanently blocking a file: send `app.log` to the team. Turning Smart App Control off fixes it, but Windows only lets you turn it back on by reinstalling, so ask before doing that. |
| App doesn't open / closes at once | Open `%LOCALAPPDATA%\megn453-fea\app.log` and send it to the team. |
| `.sldprt` won't open | It needs SolidWorks on this PC. Otherwise export STEP from SolidWorks and open that. |
| "Not held well enough" when solving | The part can still slide or spin. Add fixtures, e.g. fix one face fully. A pin / hinge alone always leaves the rotation about the pin free; rollers alone can leave sliding free. |
| "needs a round hole" when adding a pin / hinge | Select the inside face(s) of a round hole, not a flat face. CAD programs often split a hole into two half faces: select both. |
| Results look far too stiff | You are probably on **Linear** elements. Mesh with **Quadratic**. |
| Results differ from SolidWorks by 2× | Check SolidWorks' **Total vs Per item** force setting. |
| Huge peak stress at a corner | A stress singularity (see §4). Read the stress away from the corner. |
| Solve is slow | The automatic mesh keeps 3D parts to about 25k elements (a solve takes 1–3 min). Finer meshes and convergence studies near their 40k-element limit can take 10+ min per solve. Use a larger element size or fewer iterations. |
| Long run stopped making progress | Windows went to sleep and paused it. For long convergence studies keep the PC plugged in and turn sleep off. |
| "element ... is inverted or degenerate" | Curved elements folded at a hole or fillet. The app now repairs these automatically after meshing (the Checks panel says so). If it still appears, mesh with a slightly different element size. |
| High stress at a hole in an STL model that keeps rising | Expected: the STL hole is made of flat facets. Use the `.sldprt` or a STEP file for stresses at holes. |
| An STL part is far too big or too small (25×, 1000×) | It was opened with the wrong unit. Open it again and pick the unit whose size looks right. |
| "has no thermal expansion coefficient" | The material has no α. Pick a library material or make a custom material with *Enter thermal expansion*. |
| Not sure the solver is right | **Help → Verification benchmarks** solves problems with known answers (beam, plate with hole, thick cylinder, thermal stress, ...) and compares them with hand calculations. See [docs/VERIFICATION.md](docs/VERIFICATION.md). |

## 7. Limits

- **Linear static only:** small deflections, linear-elastic material, no contact, no dynamics.
- **Bodies are bonded:** a part of several bodies is glued where they touch (no sliding, gaps
  or contact). Every material is isotropic and linear elastic.
- **Temperature:** one uniform temperature change for the whole part (no heat flow, no
  temperature that varies through the part).
- **Project files keep the set-up;** the mesh and results only when *Save mesh and results* is
  ticked. A `.msh` model is meshed again from its file instead.
- **Undo** covers the model set-up only, not meshing or solving.
- **A pin / hinge is ideal:** the hole keeps its round shape against a rigid pin and the part
  turns freely. Real pins have clearance and contact; the stress right at the hole edge is an
  estimate.

## 8. For developers

- **Code map:**
  - `fea/mesh/`: Gmsh import
  - `fea/materials.py`: material library
  - `fea/boundary_conditions.py`: fixtures and loads
  - `fea/solver.py`: the solver, built on the governing equations
  - `fea/constitutive.py`: Hooke's law
  - `fea/elements.py`: shape functions
  - `fea/adaptivity.py`: convergence study
  - `fea/gui/`: the app
  - The full technical reference is [README.md](README.md).
- **Run the tests** (about 30 s):
  ```bat
  .venv\Scripts\python.exe -m pytest -q
  ```
- **Script an analysis without the app:** see the *Solver* section of the README.
