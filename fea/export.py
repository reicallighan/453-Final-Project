"""Export a static result: a CSV table (one row per node) or a ParaView ``.vtu`` file.

Neither needs VTK: the ``.vtu`` file is written as plain XML text, so the export also works
where the 3D view cannot start.

* :func:`export_csv` - node number, x, y, z and every result field (displacement, von Mises,
  factor of safety, principal and Tresca stress, stress and strain components). Open it in
  Excel, MATLAB or pandas.
* :func:`export_vtu` - the mesh with the same fields as point data, plus the material and body of
  each element as cell data. Open it in ParaView (File > Open). Elements are drawn through their
  corner nodes; mid-side nodes of quadratic elements are points with their own results.

Values are in the solver's units (mm, N, MPa) unless a ``convert`` function is given:
``convert(values, unit) -> (values, unit)`` with unit "mm", "MPa" or "" (the GUI uses it to
write the SI or US units it shows).

>>> from fea.export import export_csv, export_vtu   # doctest: +SKIP
>>> export_csv(result, "results.csv")               # doctest: +SKIP
>>> export_vtu(result, "results.vtu")               # doctest: +SKIP
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable
from xml.sax.saxutils import quoteattr

import numpy as np

__all__ = ["export_csv", "export_vtu", "nodal_table", "VTK_CELL_TYPES"]

#: element family -> (VTK cell type, corner-node order from Gmsh to VTK or None)
VTK_CELL_TYPES = {
    "triangle": (5, None),
    "quadrangle": (9, None),
    "tetrahedron": (10, None),
    "hexahedron": (12, None),
    "prism": (13, [0, 2, 1, 3, 5, 4]),     # Gmsh lists the prism base the other way round
    "pyramid": (14, None),
}

Convert = Callable[[np.ndarray, str], "tuple[np.ndarray, str]"]


def _identity(values: np.ndarray, unit: str) -> tuple[np.ndarray, str]:
    return values, unit


def _used_nodes(result) -> np.ndarray:
    """Indices of the nodes that belong to the solid (2D: area) elements."""
    used = np.zeros(result.mesh.n_nodes, dtype=bool)
    for b in result.mesh.domain_blocks():
        used[b.connectivity.ravel()] = True
    return np.flatnonzero(used)


def nodal_table(result, convert: Convert | None = None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(column names with units, node numbers, values (n, columns)) of every result field."""
    convert = convert or _identity
    nodes = _used_nodes(result)
    mesh = result.mesh
    xyz, lu = convert(np.asarray(mesh.nodes[nodes], dtype=float), "mm")
    names = [f"{a} ({lu})" if lu else a for a in ("x", "y", "z")]
    cols = [xyz[:, 0], xyz[:, 1], xyz[:, 2]]
    for field in result.available_fields():
        v, u = convert(np.asarray(result.field(field), dtype=float)[nodes], result.field_unit(field))
        names.append(f"{field} ({u})" if u else field)
        cols.append(v)
    tags = np.asarray(getattr(mesh, "node_tags", np.arange(1, mesh.n_nodes + 1)))[nodes]
    return names, tags, np.column_stack(cols)


def export_csv(result, path, convert: Convert | None = None) -> Path:
    """Write one row per node: node number, x, y, z and every result field."""
    path = Path(path)
    names, tags, values = nodal_table(result, convert)
    # utf-8 with a BOM: Excel then reads the σ / ² in the column names correctly
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        f.write(",".join(['node'] + [f'"{n}"' if "," in n else n for n in names]) + "\n")
        for tag, row in zip(tags, values):
            f.write(f"{int(tag)}," + ",".join(_num(x) for x in row) + "\n")
    return path


def _num(x: float) -> str:
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"       # e.g. factor of safety where nothing is stressed
    if np.isnan(x):
        return ""
    return f"{x:.9g}"


def export_vtu(result, path, convert: Convert | None = None) -> Path:
    """Write the mesh and the results as a VTK XML unstructured grid (ParaView ``.vtu``)."""
    convert = convert or _identity
    path = Path(path)
    mesh = result.mesh
    points, lu = convert(np.asarray(mesh.nodes, dtype=float), "mm")
    conn, offsets, types, mat_ids, bodies = [], [], [], [], []
    n = 0
    for er in result.elements:
        b = er.block
        vtk_type, order = VTK_CELL_TYPES.get(b.etype.family, (None, None))
        if vtk_type is None:
            continue
        c = b.corner_connectivity
        if order is not None:
            c = c[:, order]
        conn.append(c.ravel())
        n_corner = c.shape[1]
        offsets.append(n + n_corner * np.arange(1, len(c) + 1))
        n += n_corner * len(c)
        types.append(np.full(len(c), vtk_type))
        mat_ids.append(er.material_indices())
        bodies.append(b.entity_tags)
    if not conn:
        raise ValueError("the mesh has no elements to export")
    conn, offsets = np.concatenate(conn), np.concatenate(offsets)
    types, mat_ids, bodies = np.concatenate(types), np.concatenate(mat_ids), np.concatenate(bodies)

    point_data = []
    u, _ = convert(np.asarray(result.displacement, dtype=float), "mm")
    disp = np.zeros((mesh.n_nodes, 3))
    disp[:, : u.shape[1]] = u
    point_data.append((f"Displacement ({lu})" if lu else "Displacement", 3, disp))
    for field in result.available_fields():
        if field.startswith("Displacement ") and field != "Displacement magnitude":
            continue                                       # in the displacement vector
        v, unit = convert(np.asarray(result.field(field), dtype=float), result.field_unit(field))
        # VTK's ascii reader takes neither "inf" nor "nan": inf (factor of safety where nothing
        # is stressed) becomes +-1e30; NaN (the solver gives none) becomes 0, not -1e30
        v = np.where(np.isinf(v), np.sign(v) * 1e30, np.nan_to_num(v, nan=0.0))
        point_data.append((f"{field} ({unit})" if unit else field, 1, v))

    names = [m.name for m in result.materials]
    out = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
        "  <UnstructuredGrid>",
        "    <FieldData>",
        f'      <Array type="String" Name="Materials" NumberOfTuples="1" format="ascii">'
        f"{_string_bytes('; '.join(f'{i}: {nm}' for i, nm in enumerate(names)))}</Array>",
        "    </FieldData>",
        f'    <Piece NumberOfPoints="{mesh.n_nodes}" NumberOfCells="{len(types)}">',
        "      <Points>",
        '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
        _rows(points),
        "        </DataArray>",
        "      </Points>",
        "      <Cells>",
        '        <DataArray type="Int64" Name="connectivity" format="ascii">',
        _ints(conn),
        "        </DataArray>",
        '        <DataArray type="Int64" Name="offsets" format="ascii">',
        _ints(offsets),
        "        </DataArray>",
        '        <DataArray type="UInt8" Name="types" format="ascii">',
        _ints(types),
        "        </DataArray>",
        "      </Cells>",
        '      <PointData Vectors="' + point_data[0][0] + '">',
    ]
    for name, ncomp, values in point_data:
        out.append(f'        <DataArray type="Float64" Name={quoteattr(name)} NumberOfComponents="{ncomp}" '
                   'format="ascii">')
        out.append(_rows(values.reshape(len(values), -1)))
        out.append("        </DataArray>")
    out += [
        "      </PointData>",
        "      <CellData>",
        '        <DataArray type="Int32" Name="Material" format="ascii">',
        _ints(mat_ids),
        "        </DataArray>",
        '        <DataArray type="Int32" Name="Body" format="ascii">',
        _ints(bodies),
        "        </DataArray>",
        "      </CellData>",
        "    </Piece>",
        "  </UnstructuredGrid>",
        "</VTKFile>",
    ]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _rows(a: np.ndarray) -> str:
    return "\n".join(" ".join(f"{x:.9g}" for x in row) for row in np.atleast_2d(a))


def _ints(a: np.ndarray) -> str:
    a = np.asarray(a, dtype=np.int64).ravel()
    return "\n".join(" ".join(str(int(x)) for x in a[i:i + 20]) for i in range(0, len(a), 20))


def _string_bytes(text: str) -> str:
    """VTK ascii string array: the bytes as numbers, ending with 0."""
    return " ".join(str(b) for b in text.encode("utf-8")) + " 0"
