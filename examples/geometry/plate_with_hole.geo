// plate_with_hole.geo -- rectangular plate with a central circular hole (2D).
//
// UNITS: millimetres. Gmsh itself is unit-less; every length below is in mm, so
// use consistent units for material data later (e.g. E in MPa = N/mm^2 -> forces in N).
//
// Classic stress-concentration benchmark (Kt ~ 2.2-2.4 for R/W = 0.2 in tension).
//
// Physical groups (these are what the FEA code uses to apply BCs/loads):
//   Physical Surface "plate"  - the 2D domain
//   Physical Curve   "left"   - edge x = 0     (e.g. fixed / symmetry)
//   Physical Curve   "right"  - edge x = L     (e.g. traction load)
//   Physical Curve   "hole"   - hole boundary (e.g. to read out stresses)
//
// Usage:
//   python -m fea info examples/geometry/plate_with_hole.geo
//   python -m fea plot examples/geometry/plate_with_hole.geo -o plate.png
//   gmsh examples/geometry/plate_with_hole.geo     (opens it in the Gmsh GUI)
//
// There is intentionally NO "Mesh 2;" command at the end: the Python importer
// meshes the geometry itself (so options like --order 2 or --size 2 apply).

SetFactory("OpenCASCADE");

L  = 100;   // plate length in x  [mm]
W  = 50;    // plate width  in y  [mm]
R  = 10;    // hole radius        [mm]
lc = 5;     // target element size far from the hole [mm]

Rectangle(1) = {0, 0, 0, L, W};
Disk(2)      = {L/2, W/2, 0, R};
BooleanDifference(3) = { Surface{1}; Delete; }{ Surface{2}; Delete; };

// Select boundary curves geometrically. OpenCASCADE bounding boxes are padded
// by ~1e-7, so always use a small tolerance instead of exact coordinates.
eps = 1e-3;
left()  = Curve In BoundingBox{-eps,    -eps,      -eps, eps,       W + eps,   eps};
right() = Curve In BoundingBox{L - eps, -eps,      -eps, L + eps,   W + eps,   eps};
hole()  = Curve In BoundingBox{L/2 - R - eps, W/2 - R - eps, -eps,
                               L/2 + R + eps, W/2 + R + eps,  eps};

Physical Surface("plate") = {3};
Physical Curve("left")    = left();
Physical Curve("right")   = right();
Physical Curve("hole")    = hole();

// Mesh size: lc/4 on the hole, growing linearly to lc at 3R from the hole edge.
Field[1] = Distance;
Field[1].CurvesList = {hole()};
Field[1].Sampling = 200;

Field[2] = Threshold;
Field[2].InField  = 1;
Field[2].SizeMin  = lc / 4;
Field[2].SizeMax  = lc;
Field[2].DistMin  = 0;
Field[2].DistMax  = 3 * R;

Background Field = 2;

// Let the field alone control the size (recommended by the Gmsh manual when
// using a background field). Mesh.MeshSizeMax is deliberately NOT set here so
// that `--size H` on the command line can still cap the size.
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
