// block_3d.geo -- 3D rectangular block with a cylindrical through-hole (tetrahedra).
//
// UNITS: millimetres (Gmsh is unit-less; keep material data consistent, e.g. MPa + N).
//
// Block 100 x 40 x 20 mm, hole radius 6 mm through the thickness (z) at (50, 20).
//
// Physical groups:
//   Physical Volume  "solid" - the 3D domain
//   Physical Surface "fixed" - face x = 0    (e.g. clamped)
//   Physical Surface "load"  - face x = 100  (e.g. traction)
//
// Usage:
//   python -m fea info examples/geometry/block_3d.geo
//   python -m fea info examples/geometry/block_3d.geo --order 2     (tet10)

SetFactory("OpenCASCADE");

Lx = 100;   // [mm]
Ly = 40;    // [mm]
Lz = 20;    // [mm]
r  = 6;     // hole radius [mm]
lc = 6;     // target element size [mm]

Box(1) = {0, 0, 0, Lx, Ly, Lz};
// Make the cutting cylinder a little longer than the block so the boolean
// never has to deal with exactly coincident faces.
Cylinder(2) = {Lx/2, Ly/2, -1, 0, 0, Lz + 2, r};
BooleanDifference(3) = { Volume{1}; Delete; }{ Volume{2}; Delete; };

// Faces selected by bounding box with a tolerance (OCC boxes are padded ~1e-7).
eps = 1e-3;
fixed() = Surface In BoundingBox{-eps,     -eps, -eps, eps,      Ly + eps, Lz + eps};
load()  = Surface In BoundingBox{Lx - eps, -eps, -eps, Lx + eps, Ly + eps, Lz + eps};

Physical Volume("solid")  = {3};
Physical Surface("fixed") = fixed();
Physical Surface("load")  = load();

// Element size: assign lc to every geometry point. (Mesh.MeshSizeMax is not set
// here so that `--size H` on the command line can still refine the mesh.)
MeshSize{ PointsOf{ Volume{3}; } } = lc;
// Refine around the hole: at least 12 elements per full circle on curved edges
// (otherwise the r = 6 hole would be a hexagon with lc = 6).
Mesh.MeshSizeFromCurvature = 12;
