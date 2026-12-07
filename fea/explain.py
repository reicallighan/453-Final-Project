"""Show the math: the steps of a static solve with the numbers of one model.

For a solved :class:`~fea.solver.StaticResult` this builds a step-by-step HTML page:

1. the material law (governing equation 4, Hooke's law Form A) as the matrix D;
2. for one element: its nodes, Gauss points, the strain-displacement matrix B (equation 2)
   and its stiffness k_e = sum B^T D B det(J) w t;
3. assembly into the global stiffness matrix K and the load vector F;
4. the supports and the reduced system K_ff u_f = F_f;
5. the displacements u;
6. that element's strains (equation 2) and stresses (equation 4) at its Gauss points;
7. reactions and the equilibrium checks (equation 1).

Whole matrices are printed only while they are small enough to read (``max_size`` rows);
mesh a 2D rectangle coarsely with linear elements to see every number of K.

>>> from fea.explain import explain_html, element_matrices   # doctest: +SKIP
>>> html = explain_html(result, block=0, element=0)          # doctest: +SKIP
"""

from __future__ import annotations

import html as _html

import numpy as np

from . import constitutive as cl
from .solver import _B, _jacobian, _rule

__all__ = ["element_matrices", "material_matrix", "explain_html", "element_count", "MAX_SIZE"]

#: largest matrix (rows) printed in full
MAX_SIZE = 40
_COMP = "xyz"


def element_count(result) -> list[tuple[str, int]]:
    """(element type name, number of elements) per block, to choose an element."""
    return [(er.block.name, len(er.block)) for er in result.elements]


def material_matrix(result, index: int = 0) -> np.ndarray:
    """D of material ``index`` as the solver uses it (3x3 in 2D, 6x6 in 3D)."""
    m = result.materials[index]
    if result.ndim == 3:
        return cl.stiffness_3d(m.E, m.nu)
    if result.plane == "stress":
        return cl.stiffness_plane_stress(m.E, m.nu)
    return cl.stiffness_plane_strain(m.E, m.nu)


def element_matrices(result, block: int = 0, element: int = 0) -> dict:
    """The numbers of one element: nodes, Gauss points, B, D, k_e, u_e, f_e, strain, stress."""
    er = result.elements[block]
    blk = er.block
    if not 0 <= element < len(blk):
        raise IndexError(f"element {element} does not exist (the block has {len(blk)})")
    et = blk.etype
    nd = result.ndim
    conn = blk.connectivity[element]
    X = result.mesh.nodes[conn][:, :nd]
    pts, w = _rule(et)
    N, dNdx, det = _jacobian(et, X[None], pts)
    B = _B(dNdx, nd)[0]                                    # (q, v, n_dof_e)
    mi = int(er.material_indices()[element])
    D = material_matrix(result, mi)
    t = result.load_case.thickness if nd == 2 else 1.0
    ke = np.einsum("qvi,vw,qwj,q->ij", B, D, B, det[0] * w * t)
    dofs = (conn[:, None] * nd + np.arange(nd)).ravel()
    ue = result.displacement[conn].ravel()
    return {
        "type": blk.name, "tag": int(blk.element_tags[element]), "nodes": conn,
        "node_tags": np.asarray(result.mesh.node_tags)[conn], "X": X, "gauss_xi": pts, "weights": w,
        "detJ": det[0], "B": B, "D": D, "material": result.materials[mi], "thickness": t, "ke": ke,
        "dofs": dofs, "ue": ue, "fe": ke @ ue, "strain": er.strain[element], "stress": er.stress[element],
        "body": int(blk.entity_tags[element]),
    }


# --------------------------------------------------------------------------- html
def _f(x: float) -> str:
    if x == 0:
        return '<span class="z">0</span>'
    return f"{x:.4g}"


def _matrix(a, rows=None, cols=None, max_size: int = MAX_SIZE) -> str:
    a = np.atleast_2d(np.asarray(a, dtype=float))
    if a.shape[0] > max_size or a.shape[1] > max_size:
        return (f'<p class="note">{a.shape[0]} × {a.shape[1]}: too large to print (more than {max_size} '
                "rows). Use a coarser mesh or linear elements to see it.</p>")
    head = ""
    if cols is not None:
        head = "<tr><th></th>" + "".join(f"<th>{_html.escape(str(c))}</th>" for c in cols) + "</tr>"
    body = []
    for i, row in enumerate(a):
        label = f"<th>{_html.escape(str(rows[i]))}</th>" if rows is not None else ("<th></th>" if cols else "")
        body.append("<tr>" + label + "".join(f"<td>{_f(x)}</td>" for x in row) + "</tr>")
    return f'<table class="m">{head}{"".join(body)}</table>'


def _dof_names(node_tags, nd: int) -> list[str]:
    return [f"u{int(n)}{_COMP[c]}" for n in node_tags for c in range(nd)]


_STYLE = """
<style>
body { font-family: Segoe UI, Arial, sans-serif; font-size: 10pt; color: #222; }
h2 { font-size: 12pt; margin: 18px 0 4px 0; }
p { margin: 4px 0; }
table.m { border-collapse: collapse; margin: 4px 0 8px 0; }
table.m td, table.m th { border: 1px solid #ccc; padding: 2px 6px; text-align: right; font-size: 9pt; }
table.m th { background: #f0f2f5; }
.z { color: #aaa; }
.eq { font-family: Cambria Math, Times New Roman, serif; font-size: 11pt; margin: 4px 0 4px 16px; }
.note { color: #666; }
.ok { color: #0a7a1e; font-weight: bold; }
</style>
"""


def explain_html(result, block: int = 0, element: int = 0, max_size: int = MAX_SIZE) -> str:
    """The step-by-step page (HTML) for ``element`` of element block ``block``."""
    lc, mesh, nd = result.load_case, result.mesh, result.ndim
    e = element_matrices(result, block, element)
    n_dofs = lc.n_dofs
    tags = np.asarray(mesh.node_tags)
    voigt = ["εxx", "εyy", "γxy"] if nd == 2 else ["εxx", "εyy", "εzz", "γyz", "γxz", "γxy"]
    svoigt = ["σxx", "σyy", "τxy"] if nd == 2 else ["σxx", "σyy", "σzz", "τyz", "τxz", "τxy"]
    out = [_STYLE]
    model = (f"{nd}D" + (f", plane {result.plane}, thickness t = {lc.thickness:g} mm" if nd == 2 else ""))
    out.append(f"<p><b>{mesh.n_nodes} nodes, {mesh.n_elements} elements, {n_dofs} unknowns</b> "
               f"({nd} displacements per node; {model}). Units: mm, N, MPa.</p>")

    # 1. material law
    out.append("<h2>1. Material law: Hooke's law (governing equation 4, Form A)</h2>")
    out.append("<p>Stress from strain, σ = D ε" + (" − (thermal stress)" if result.delta_T else "")
               + ". Each element uses the D of its material.</p>")
    for i, m in enumerate(result.materials):
        what = ("3D" if nd == 3 else f"plane {result.plane}")
        out.append(f"<p>D of <b>{_html.escape(m.name)}</b> (E = {m.E:g} MPa, ν = {m.nu:g}, {what}):</p>")
        out.append(_matrix(material_matrix(result, i), voigt, voigt, max_size))

    # 2. one element
    out.append(f"<h2>2. Element {e['tag']} ({e['type']}, body {e['body']}, "
               f"{_html.escape(e['material'].name)})</h2>")
    out.append("<p>Its nodes (undeformed coordinates, mm):</p>")
    out.append(_matrix(e["X"], [f"node {int(n)}" for n in e["node_tags"]], list(_COMP[:nd]), max_size))
    out.append("<p>Gauss points (reference coordinates ξ), weights w and det J (J = ∂x/∂ξ):</p>")
    gp = np.column_stack([e["gauss_xi"], e["weights"], e["detJ"]])
    out.append(_matrix(gp, [f"q{q + 1}" for q in range(len(gp))],
                       [f"ξ{k + 1}" for k in range(e["gauss_xi"].shape[1])] + ["w", "det J"], max_size))
    out.append("<p>Strain–displacement (governing equation 2): ε = B uₑ, with B from the shape-function "
               "derivatives ∂N/∂x. B at the first Gauss point:</p>")
    dofs_e = _dof_names(e["node_tags"], nd)
    out.append(_matrix(e["B"][0], voigt, dofs_e, max_size))
    out.append('<p class="eq">kₑ = Σ<sub>q</sub> B<sub>q</sub>ᵀ D B<sub>q</sub> det J<sub>q</sub> w<sub>q</sub>'
               + (" t" if nd == 2 else "") + "</p>")
    out.append(f"<p>Element stiffness kₑ ({len(dofs_e)} × {len(dofs_e)}, N/mm):</p>")
    out.append(_matrix(e["ke"], dofs_e, dofs_e, max_size))
    sym = float(np.abs(e["ke"] - e["ke"].T).max() / max(np.abs(e["ke"]).max(), 1e-300))
    rows = np.abs(e["ke"].reshape(len(dofs_e), -1, nd).sum(axis=1)).max() / max(np.abs(e["ke"]).max(), 1e-300)
    out.append(f"<p>Checks: kₑ is symmetric (difference {sym:.1e}); moving the element without "
               f"stretching it needs no force (rows of each direction add up to {rows:.1e}).</p>")

    # 3. assembly
    out.append("<h2>3. Assembly: K u = F</h2>")
    out.append("<p>Every element adds its kₑ into the global stiffness K at the rows and columns of its "
               "nodes' displacements. Element " + str(e["tag"]) + " goes to rows "
               + ", ".join(dofs_e) + ".</p>")
    K = result.K
    out.append(f"<p>K is {n_dofs} × {n_dofs} with {K.nnz} non-zero entries "
               f"({100 * K.nnz / n_dofs ** 2:.2g} % full; it is stored sparse).</p>")
    names = _dof_names(tags, nd)
    if n_dofs <= max_size:
        out.append(_matrix(K.toarray(), names, names, max_size))
    else:
        out.append(f'<p class="note">K has more than {max_size} rows, so it is not printed. To see every '
                   "number, mesh a small 2D part with a large element size and linear elements.</p>")
    F = result.applied.ravel()
    nz = np.flatnonzero(np.abs(F) > 1e-12 * max(np.abs(F).max(), 1e-300))
    out.append(f"<p>Load vector F (N): {len(nz)} non-zero entries (loads, gravity and thermal forces "
               "turned into nodal forces).</p>")
    if len(nz):
        shown = nz[:max_size]
        out.append(_matrix(F[shown][:, None], [names[i] for i in shown], ["F (N)"], max_size))
        if len(nz) > max_size:
            out.append(f'<p class="note">... and {len(nz) - max_size} more.</p>')

    # 4. supports
    out.append("<h2>4. Supports: the reduced system</h2>")
    T, fixed, values = lc._system()
    out.append(f"<p>{len(fixed)} displacements are prescribed by the fixtures (most are 0). Their rows and "
               "columns are taken out of K; prescribed non-zero values move to the right-hand side:</p>")
    out.append('<p class="eq">K<sub>ff</sub> u<sub>f</sub> = F<sub>f</sub> − K<sub>fc</sub> u<sub>c</sub></p>')
    if T is not None:
        out.append('<p class="note">Rollers or pins on slanted or curved faces: those nodes use their own '
                   "axes (normal and tangential), so their supports become ordinary fixed values.</p>")
    if len(fixed):
        shown = fixed[:max_size]
        out.append(_matrix(values[: len(shown)][:, None], [names[i] for i in shown], ["prescribed (mm)"],
                           max_size))
        if len(fixed) > max_size:
            out.append(f'<p class="note">... and {len(fixed) - max_size} more.</p>')
    free = n_dofs - len(fixed)
    out.append(f"<p>{free} unknowns are left; the sparse solver solves K<sub>ff</sub> u<sub>f</sub> = "
               "F<sub>f</sub>.</p>")
    if free <= max_size and T is None:
        K_ff, F_f = lc.reduce(K, F)
        fixed_set = set(fixed.tolist())
        keep = [i for i in range(n_dofs) if i not in fixed_set]
        out.append(_matrix(np.column_stack([K_ff.toarray(), F_f]), [names[i] for i in keep],
                           [names[i] for i in keep] + ["F_f"], max_size + 1))

    # 5. displacements
    out.append("<h2>5. Displacements u (mm)</h2>")
    if mesh.n_nodes <= max_size:
        out.append(_matrix(result.displacement, [f"node {int(t)}" for t in tags],
                           [f"u{c}" for c in _COMP[:nd]], max_size))
    else:
        i = int(np.argmax(np.linalg.norm(result.displacement, axis=1)))
        out.append(f"<p>Largest: {np.linalg.norm(result.displacement[i]):.4g} mm at node {int(tags[i])}.</p>")
    out.append(f"<p>Element {e['tag']}: uₑ =</p>")
    out.append(_matrix(e["ue"][None, :], None, dofs_e, max_size))

    # 6. strains and stresses of the element
    out.append(f"<h2>6. Strain and stress in element {e['tag']} (equations 2 and 4)</h2>")
    q = len(e["weights"])
    if nd == 2:
        strain = e["strain"][:, [0, 1, 5]]
        stress = e["stress"][:, [0, 1, 5]]
    else:
        strain, stress = e["strain"], e["stress"]
    out.append("<p>ε = B uₑ at each Gauss point (engineering shear γ):</p>")
    out.append(_matrix(strain, [f"q{k + 1}" for k in range(q)], voigt, max_size))
    out.append("<p>σ = D ε" + (" − (thermal stress)" if result.delta_T else "") + " (MPa):</p>")
    out.append(_matrix(stress, [f"q{k + 1}" for k in range(q)], svoigt, max_size))

    # 7. reactions and equilibrium
    out.append("<h2>7. Reactions and equilibrium (governing equation 1)</h2>")
    R = result.reactions
    out.append("<p>Reactions R = K u − F at the supported nodes; all reactions and loads together must "
               "balance:</p>")
    sums = np.vstack([R.sum(axis=0), result.applied.sum(axis=0), R.sum(axis=0) + result.applied.sum(axis=0)])
    out.append(_matrix(sums, ["Σ reactions", "Σ loads", "Σ R + Σ F"], [f"{c} (N)" for c in _COMP[:nd]], max_size))
    out.append(f"<p>Element {e['tag']}'s nodal forces fₑ = kₑ uₑ (N): what its neighbours push on it with. "
               "Without body forces they add up to zero by themselves:</p>")
    fe = e["fe"].reshape(-1, nd)
    out.append(_matrix(fe, [f"node {int(n)}" for n in e["node_tags"]], [f"f{c}" for c in _COMP[:nd]], max_size))
    out.append(f"<p>Σ fₑ = ({', '.join(f'{x:.3g}' for x in fe.sum(axis=0))}) N.</p>")
    c = result.checks
    out.append("<p>Checks of the whole model (as in the Solver report):</p><ul>"
               f"<li>global balance |ΣR + ΣF| / |F| = {c['global']:.1e}</li>"
               f"<li>every free node, |K u − F| / |F| ≤ {c['nodal']:.1e}</li>"
               f"<li>every element, forces {c['element_force']:.1e}, moments {c['element_moment']:.1e}</li>"
               f"<li>Hooke's law Form A → Form B round trip {c['hooke']:.1e}</li></ul>")
    ok = max(c["global"], c["nodal"], c["element_force"], c["element_moment"]) < 1e-6
    out.append(f'<p class="{"ok" if ok else "note"}">'
               + ("Equilibrium holds to round-off." if ok else "Some checks are not at round-off level.")
               + "</p>")
    return "\n".join(out)
