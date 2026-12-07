# Verification benchmarks

Each benchmark is built, meshed and solved the same way the app handles a model
([fea/verification.py](../fea/verification.py) uses the app's model layer: geometry, fixtures, loads,
Gmsh mesh, solver). The result is then compared with a hand calculation.

Run them yourself:

```
python -m fea verify              # table, exit code 1 if a check fails
python -m fea verify --markdown   # this table
python -m fea verify --json
```

In the app, use **Help > Verification benchmarks...**. They run in a separate process, so the open
model is not changed. The test suite runs them too ([tests/test_verification.py](../tests/test_verification.py)).

## Results

Material: ASTM A36 steel (E = 200 000 MPa, ν = 0.26, ρ = 7850 kg/m³, α = 11.7·10⁻⁶ /K), except
the two-material case.
Quadratic elements unless noted. fea 0.3.0, Gmsh 4.15.2.

| Case | Quantity | Expected | FEA | Unit | Error % | Limit % | Reference |
|---|---|---:|---:|---|---:|---:|---|
| Axial bar | end displacement | 0.025 | 0.025 | mm | 1.54e-12 | 1e-06 | δ = FL/(EA), σ = F/A |
| Axial bar | axial stress σx | 50 | 50 | MPa | 1.48e-12 | 1e-06 | δ = FL/(EA), σ = F/A |
| Cantilever, end load | tip deflection | 0.801512 | 0.796966 | mm | 0.567 | 2 | δ = PL³/(3EI) + PL/(κGA), κ = 5/6 |
| Cantilever, end load | bending stress σx at mid-span (top) | 30 | 30.0194 | MPa | 0.0647 | 2 | σ = Mc/I, M = P L/2 |
| Plate with a hole, tension (2D) | peak σx at the hole | 73.8667 | 74.9644 | MPa | 1.49 | 3 | Heywood: Kt = 2 + (1 − d/W)³ on the net section |
| Thick cylinder, inside pressure (2D) | hoop stress σθ at the bore | 16.6667 | 16.6096 | MPa | 0.343 | 1 | Lamé, plane strain |
| Thick cylinder, inside pressure (2D) | radial displacement at the bore | 0.0009408 | 0.000940748 | mm | 0.00552 | 1 | Lamé, plane strain |
| Restrained bar heated by ΔT = 50 K | axial stress σx | -117 | -117 | MPa | 0 | 1e-06 | σ = −EαΔT |
| Enforced displacement 0.1 mm | force to pull the bar | 160000 | 160000 | N | 3.46e-13 | 1e-06 | F = EAδ/L |
| Self-weight | total vertical reaction | 6.15858 | 6.15858 | N | 1.44e-14 | 1e-06 | R = ρgV |
| Bearing load on a hole (2D) | total reaction in x | -2000 | -2000 | N | 1.75e-12 | 1e-06 | ΣR = −F |
| Two materials in series | displacement at the bond | 0.00714286 | 0.00714286 | mm | 4.49e-13 | 1e-06 | δ = FL₁/(E₁A) + FL₂/(E₂A) |
| Two materials in series | end displacement | 0.00964286 | 0.00964286 | mm | 4.86e-13 | 1e-06 | δ = FL₁/(E₁A) + FL₂/(E₂A) |

## The cases

**Axial bar** (box 100 × 20 × 10 mm, linear tetrahedra). Rollers on the three planes x = 0, y = 0
and z = 0 leave the bar free to contract sideways, and 10 kN pulls on the end face. The stress
is uniform, so any mesh must give the exact answer.

**Cantilever with an end load** (box 200 × 20 × 10 mm, element size 4 mm). Fixed at x = 0, with
100 N downward on the end face. Expected tip deflection: Euler–Bernoulli plus shear deflection
(Timoshenko, κ = 5/6). The mean vertical displacement of the end face is 0.6 % below it. A
clamped 3D end also stops the Poisson contraction at the root, which beam theory ignores. The
bending stress is read on the top surface at mid-span, away from the root, where the clamp
causes a stress singularity.

**Plate with a hole in tension** (2D plane stress, 400 × 50 mm, hole d = 20 mm, so d/W = 0.4).
1000 N pulls on the right edge; the left edge is held in x, plus one corner in y. A 0.4 mm mesh
control is on the hole edge. Expected: Heywood's fit for a finite-width plate,
Kt = 2 + (1 − d/W)³ = 2.216 on the net section. That fit is itself accurate to about 1–2 %.

**Thick cylinder under internal pressure** (2D plane strain, quarter ring a = 10 mm,
b = 20 mm, rollers on both cut edges, 10 MPa on the bore). Lamé's solution:
σθ(a) = p (a² + b²)/(b² − a²) and
u(a) = (1 + ν) p a² / (E (b² − a²)) · ((1 − 2ν) a + b²/a).

**Restrained bar heated by ΔT** (the axial bar with a roller on the far end too). It cannot grow
in x but can grow sideways, so σx = −EαΔT everywhere.

**Enforced displacement**. The axial bar's end face is moved 0.1 mm in x. The reaction there is
the force needed: F = EAδ/L.

**Self-weight**. Gravity on a 100 × 40 × 20 mm block fixed at its base. The total reaction
equals the weight ρgV.

**Bearing load on a hole**. A 2000 N pin load on the hole of the 2D plate, fixed on the far edge.
The cosine pressure is scaled so the nodal forces add up to exactly the load.

**Two materials in series** (New shape > Two bonded blocks: 50 + 50 mm long, 40 × 20 mm,
linear tetrahedra). The first block is a material with E = 70 GPa and the second, assigned with
Model > Material of bodies, has E = 200 GPa. Both have ν = 0. Rollers as for the axial bar, and
8 kN pulls on the end. The blocks act like two springs in series:
δ = FL₁/(E₁A) + FL₂/(E₂A). With ν = 0 neither block contracts sideways, so the bond between them
adds no stress and the answer is exact. Real materials with different ν/E would pull on each other
sideways at the bond, and the end displacement differs from the 1D formula by a fraction of a
percent.
