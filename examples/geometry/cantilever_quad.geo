// cantilever_quad.geo -- 2D cantilever beam meshed with structured quadrilaterals.
//
// UNITS: millimetres (Gmsh is unit-less; keep material data consistent, e.g. MPa + N).
//
// Built-in ("geo") kernel, written out point by point so you can see how a .geo
// file is put together: points -> lines -> curve loop -> plane surface.
//
//   points P1..P4, lines L1..L4 (arrows show line direction):
//
//      (0,H) P4 <------ L3 ------ P3 (L,H)   <- Physical Point "tip_top"
//            |                    ^
//    "fixed" L4                   L2  "tip"
//            v                    |
//      (0,0) P1 ------- L1 -----> P2 (L,0)
//
// The curve loop runs COUNTER-CLOCKWISE (1 -> 2 -> 3 -> 4) so the elements come
// out counter-clockwise in x-y (positive area). A clockwise loop also meshes fine,
// but gives clockwise elements; the importer fixes that automatically.
//
// Physical groups:
//   Physical Surface "beam"    - the domain (40 x 4 = 160 quad4 elements)
//   Physical Curve   "fixed"   - x = 0  (clamped end)
//   Physical Curve   "tip"     - x = L  (free end, e.g. distributed shear load)
//   Physical Point   "tip_top" - (L, H) (e.g. point load / deflection read-out)

L  = 200;   // length [mm]
H  = 20;    // height [mm]
nx = 40;    // elements along the length
ny = 4;     // elements through the height

Point(1) = {0, 0, 0};
Point(2) = {L, 0, 0};
Point(3) = {L, H, 0};
Point(4) = {0, H, 0};

Line(1) = {1, 2};   // bottom, x: 0 -> L
Line(2) = {2, 3};   // right,  y: 0 -> H
Line(3) = {3, 4};   // top,    x: L -> 0
Line(4) = {4, 1};   // left,   y: H -> 0

Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

// Structured mesh: "Transfinite Curve" takes the number of NODES (= elements + 1).
Transfinite Curve{1, 3} = nx + 1;
Transfinite Curve{2, 4} = ny + 1;
Transfinite Surface{1};
Recombine Surface{1};          // combine triangles pairwise into quadrilaterals

Physical Surface("beam")    = {1};
Physical Curve("fixed")     = {4};
Physical Curve("tip")       = {2};
Physical Point("tip_top")   = {3};
