"""Analysis report (HTML) of a solved project: model, supports, loads, mesh, results, checks.

No Qt here: :func:`build_html` returns the page as text. The GUI saves it as an ``.html``
file (with the 3D view embedded as a picture) or prints it to PDF with Qt.
"""

from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path

import numpy as np

from . import units

__all__ = ["build_html", "image_data_uri"]

_CSS = """
body { font-family: 'Segoe UI', Arial, sans-serif; color: #30343b; font-size: 10pt; margin: 24px; }
h1 { font-size: 17pt; margin: 0 0 2px 0; }
h2 { font-size: 12.5pt; margin: 18px 0 6px 0; border-bottom: 1px solid #d6dae0; padding-bottom: 2px; }
p.sub { color: #6b7078; margin: 0 0 10px 0; }
table { border-collapse: collapse; margin: 4px 0 6px 0; }
th, td { border: 1px solid #d6dae0; padding: 3px 8px; text-align: left; vertical-align: top; }
th { background: #f0f2f5; font-weight: 600; }
td.num { text-align: right; }
.ok { color: #0a7a1e; font-weight: 600; }
.warn { color: #b3261e; font-weight: 600; }
img.view { max-width: 100%; border: 1px solid #d6dae0; }
"""


def _e(text) -> str:
    return html.escape(str(text))


def _table(header: list[str] | None, rows: list[list], numeric: set[int] = frozenset()) -> str:
    out = ["<table>"]
    if header:
        out.append("<tr>" + "".join(f"<th>{_e(h)}</th>" for h in header) + "</tr>")
    for r in rows:
        out.append("<tr>" + "".join(
            f"<td class='num'>{_e(c)}</td>" if i in numeric else f"<td>{_e(c)}</td>" for i, c in enumerate(r)) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def _xyz(coords) -> str:
    return "(" + ", ".join(f"{units.to_display(c, 'length'):.4g}" for c in coords) + ")"


def image_data_uri(path: str | Path) -> str:
    """A PNG / JPG file as a ``data:`` URI (to embed a picture in a standalone HTML file)."""
    p = Path(path)
    kind = "jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "png"
    return f"data:image/{kind};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def build_html(project, *, image: str | None = None, image_caption: str = "") -> str:
    """The report page. ``image``: ``src`` of a picture of the 3D view (file name or data URI)."""
    p = project
    r = p.result if p.result_is_current else None
    L = units.unit("length")
    parts = [f"<html><head><meta charset='utf-8'><title>FEA report - {_e(p.name)}</title>"
             f"<style>{_CSS}</style></head><body>",
             f"<h1>FEA report: {_e(p.name)}</h1>",
             f"<p class='sub'>MEGN453 FEA &middot; {datetime.now():%Y-%m-%d %H:%M} &middot; units "
             f"{_e(units.SYSTEMS[units.system()])}</p>"]

    # ---- model
    lo, hi = p.bounding_box()
    dims = " × ".join(f"{units.to_display(v, 'length'):.4g}" for v in (hi - lo)[: p.model_dim]) + f" {L}"
    rows = [["Model", p.name], ["Source", str(p.source_path or "built-in shape")],
            ["Type", f"{p.model_dim}D" + (f", plane {p.plane}, thickness {units.fmt(p.thickness, 'length', 5)}"
                                         if p.model_dim == 2 else "")],
            ["Size (bounding box)", dims]]
    parts += ["<h2>Model</h2>", _table(None, rows)]

    # ---- material
    parts.append("<h2>Material</h2>")
    m = p.material
    if p.material_assignments:
        # several materials: one row each, with the bodies it is on
        assigned = p.materials_by_body()
        rows = []
        for mat in p.used_materials():
            on = [b.tag for b in p.bodies() if assigned.get(b.tag, m) == mat]     # (equal, not the same object)
            rows.append([mat.name, ", ".join(map(str, on)) or "-", units.fmt(mat.E, "stress", 5), f"{mat.nu:g}",
                         units.fmt(mat.yield_strength, "stress", 5),
                         units.fmt(mat.density, "density", 4) if mat.density else "-",
                         f"{units.to_display(mat.alpha, 'expansion'):.4g}" if mat.alpha else "-"])
        pieces = p.body_pieces()
        parts.append(f"<p>{len(p.bodies())} bodies, bonded where they touch.</p>" if len(pieces) == 1 else
                     f"<p class='warn'>{len(p.bodies())} bodies in {len(pieces)} separate pieces (not "
                     "connected to each other).</p>")
        parts.append(_table(["Material", "Bodies", "E", "ν", "Yield strength", "Density",
                             f"α ({units.unit('expansion')})"], rows))
    elif m is None:
        parts.append("<p class='warn'>No material assigned.</p>")
    else:
        rows = [["Name", m.name + (f" ({m.description})" if m.description else "")],
                ["Elastic modulus E", units.fmt(m.E, "stress", 6)], ["Poisson's ratio ν", f"{m.nu:g}"],
                ["Shear modulus G", units.fmt(m.G, "stress", 6)],
                ["Yield strength", units.fmt(m.yield_strength, "stress", 6)],
                ["Density", units.fmt(m.density, "density", 5) if m.density else "-"],
                ["Thermal expansion α", f"{units.to_display(m.alpha, 'expansion'):.4g} {units.unit('expansion')}"
                 if m.alpha else "-"]]
        parts.append(_table(["Property", "Value"], rows))

    # ---- supports, loads, split lines
    parts.append("<h2>Supports and loads</h2>")
    rows = [[f.name, "Fixture", f.describe(p.ndim)] for f in p.fixtures]
    rows += [[ld.name, "Load", ld.describe()] for ld in p.loads]
    if p.gravity_on:
        g = p.gravity_vector()
        rows.append(["Gravity", "Body force", f"{units.fmt(p.gravity_magnitude, 'acceleration', 5)} along "
                                              f"({', '.join(f'{v / p.gravity_magnitude:.3g}' for v in g)})"])
    if p.delta_T:
        used = p.used_materials()
        a = used[0].alpha if len(used) == 1 else None
        rows.append(["Temperature change", "Thermal", f"ΔT = {units.fmt(p.delta_T, 'temperature_change', 5)}"
                     + (f", α = {units.to_display(a, 'expansion'):.4g} {units.unit('expansion')}" if a else "")])
    rows += [[s.name, "Split line", s.describe()] for s in p.split_lines]
    parts.append(_table(["Name", "Kind", "Definition"], rows) if rows else "<p>None.</p>")

    # ---- mesh
    parts.append("<h2>Mesh</h2>")
    s = p.mesh_settings
    size = units.fmt(s.size, "length", 4) if s.size else f"automatic ({units.fmt(p.default_mesh_size(), 'length', 4)})"
    rows = [["Element size", size], ["Element order", "quadratic" if s.order == 2 else "linear"]]
    if p.mesh is not None:
        rows.append(["Elements", ", ".join(f"{len(b):,} {b.name}" for b in p.mesh.domain_blocks())])
        rows.append(["Nodes", f"{p.mesh.n_nodes:,}"])
    if p.mesh_note:
        rows.append(["Refinement", p.mesh_note])
    if p.mesh_repair_note:
        rows.append(["Repair", p.mesh_repair_note])
    for c in p.mesh_controls:
        rows.append([c.name, c.describe()])
    parts.append(_table(None, rows))

    # ---- results
    parts.append("<h2>Results</h2>")
    if r is None:
        parts.append("<p class='warn'>The model is not solved (or changed since the last solve).</p>")
    else:
        if image:
            parts.append(f"<p><img class='view' src='{_e(image)}' width='600'></p>")
            if image_caption:
                parts.append(f"<p class='sub'>{_e(image_caption)}</p>")
        rows = []
        for field, label in (("Displacement magnitude", "Max displacement"),
                             ("von Mises stress", "Max von Mises stress"),
                             ("Max principal stress (σ1)", "Max principal stress σ1"),
                             ("Min principal stress (σ3)", "Min principal stress σ3"),
                             ("Factor of safety", "Min factor of safety")):
            v = np.asarray(r.field(field), dtype=float)
            node = int(np.argmin(v)) if field.startswith(("Factor", "Min")) else int(np.argmax(v))
            q = units.field_quantity(field)
            value = f"{v[node]:.4g}" if q == "none" else units.fmt(v[node], q, 5)
            rows.append([label, value, _xyz(r.mesh.nodes[node, : r.ndim])])
        parts.append(_table(["Quantity", "Value", f"At ({L})"], rows, {1}))
        fos = float(np.min(r.factor_of_safety))
        parts.append(f"<p class='{'ok' if fos >= 1 else 'warn'}'>"
                     + (f"The part does not yield: minimum factor of safety {fos:.3g} (von Mises)."
                        if fos >= 1 else f"The part yields: minimum factor of safety {fos:.3g} &lt; 1.") + "</p>")

        # reactions per support
        F = units.unit("force")
        sums = []
        for i, f in enumerate(p.fixtures):
            try:
                sums.append((f.name, r.reactions[r.mesh.group_nodes(f"fea_fixture_{i}")].sum(axis=0)))
            except Exception:
                continue
        sums.append(("Total reactions", r.reactions.sum(axis=0)))
        sums.append(("Total applied loads", r.applied.sum(axis=0)))
        big = max(float(np.abs(v).max()) for _, v in sums) or 1.0

        def force(x):          # round-off (1e-11 N next to 1000 N) shows as 0
            return f"{units.to_display(x, 'force'):.5g}" if abs(x) > 1e-9 * big else "0"
        rows = [[name] + [force(x) for x in v] for name, v in sums]
        axes = "XYZ"[: r.ndim]
        parts += [f"<h2>Reaction forces ({_e(F)})</h2>",
                  _table(["Support"] + [f"F{a}" for a in axes], rows, set(range(1, r.ndim + 1)))]

        c = r.checks
        rows = [["Global equilibrium |ΣR + ΣF| / |F|", f"{c['global']:.2e}"],
                ["Nodal equilibrium max |Ku − F| / |F|", f"{c['nodal']:.2e}"],
                ["Element force balance", f"{c['element_force']:.2e}"],
                ["Element moment balance", f"{c['element_moment']:.2e}"],
                ["Hooke's law round trip", f"{c['hooke']:.2e}"]]
        ok = c["global"] < 1e-8 and c["nodal"] < 1e-8
        parts += ["<h2>Solution checks</h2>", _table(["Check", "Residual"], rows, {1}),
                  f"<p class='{'ok' if ok else 'warn'}'>"
                  + ("Equilibrium is satisfied." if ok else "Equilibrium residuals are large: check the model.")
                  + "</p>"]

        st = p.convergence
        if st is not None:
            rows = [[s_.iteration, f"{s_.n_elements:,}", f"{s_.dofs:,}",
                     f"{units.to_display(s_.max_displacement, 'length'):.5g}",
                     f"{units.to_display(s_.max_von_mises, 'stress'):.5g}", f"{s_.error_percent:.2f}"]
                    for s_ in st.steps]
            parts += ["<h2>Mesh convergence</h2>",
                      f"<p class='{'ok' if st.converged else 'warn'}'>"
                      f"{'Converged' if st.converged else 'Not converged'}: {_e(st.reason)}</p>",
                      _table(["Mesh", "Elements", "Unknowns", f"Max |u| ({L})",
                              f"Max von Mises ({units.unit('stress')})", "Est. error (%)"], rows,
                             {1, 2, 3, 4, 5})]

    warnings_ = [text for level, text in p.issues() if level != "ok"]
    if warnings_:
        parts += ["<h2>Notes</h2>", "<ul>" + "".join(f"<li>{_e(w)}</li>" for w in warnings_) + "</ul>"]
    parts.append("<p class='sub'>Linear-elastic static analysis (small displacements). Stresses are "
                 "averaged at the nodes; peaks at sharp inside corners, point loads and fixed edges are "
                 "singularities that grow with mesh refinement.</p>")
    parts.append("</body></html>")
    return "\n".join(parts)
