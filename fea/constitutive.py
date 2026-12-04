r"""Constitutive law: generalized Hooke's law with thermal strain (governing equation 4).

Voigt order used everywhere in the solver (engineering shear strains)::

    strain = [eps_xx, eps_yy, eps_zz, gamma_yz, gamma_xz, gamma_xy]     gamma_ij = 2 eps_ij
    stress = [sig_xx, sig_yy, sig_zz, tau_yz,   tau_xz,   tau_xy]

Form A (stiffness form, stress in terms of strain)::

    sig_xx = E/((1+nu)(1-2nu)) [(1-nu) eps_xx + nu (eps_yy + eps_zz)] - E alpha dT / (1-2nu)
    sig_yy = E/((1+nu)(1-2nu)) [nu eps_xx + (1-nu) eps_yy + nu eps_zz] - E alpha dT / (1-2nu)
    sig_zz = E/((1+nu)(1-2nu)) [nu (eps_xx + eps_yy) + (1-nu) eps_zz] - E alpha dT / (1-2nu)
    tau_yz = E/((1+nu)(1-2nu)) (1-2nu)/2 * 2 eps_yz = E/(2(1+nu)) gamma_yz = G gamma_yz
    tau_xz = G gamma_xz,      tau_xy = G gamma_xy

Form B (compliance form, strain in terms of stress)::

    eps_xx = [sig_xx - nu (sig_yy + sig_zz)] / E + alpha dT
    eps_yy = [sig_yy - nu (sig_xx + sig_zz)] / E + alpha dT
    eps_zz = [sig_zz - nu (sig_xx + sig_yy)] / E + alpha dT
    gamma_yz = 2 eps_yz = 2(1+nu)/E tau_yz = tau_yz / G   (same for xz, xy)

2D reductions (added on request, both follow from Form A/B):

* plane stress (thin plate):  sig_zz = tau_yz = tau_xz = 0
  -> eps_zz = -nu/(1-nu) (eps_xx + eps_yy) + (1+nu)/(1-nu) alpha dT
* plane strain (long body):   eps_zz = gamma_yz = gamma_xz = 0
  -> sig_zz = nu (sig_xx + sig_yy) - E alpha dT

Stress measures (added on request): von Mises, principal stresses, Tresca, factor of safety.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "stiffness_3d", "compliance_3d", "stiffness_plane_stress", "stiffness_plane_strain",
    "hooke_stress", "hooke_strain", "thermal_strain", "complete_2d",
    "von_mises", "principal_stresses", "tresca", "factor_of_safety",
]


def stiffness_3d(E: float, nu: float) -> np.ndarray:
    """6x6 matrix D of Form A: stress = D (strain - thermal strain)."""
    c = E / ((1 + nu) * (1 - 2 * nu))
    G = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = c * nu
    D[[0, 1, 2], [0, 1, 2]] = c * (1 - nu)
    D[[3, 4, 5], [3, 4, 5]] = G          # = c (1 - 2 nu) / 2
    return D


def compliance_3d(E: float, nu: float) -> np.ndarray:
    """6x6 matrix S of Form B: strain = S stress + thermal strain (S = D^-1)."""
    S = np.zeros((6, 6))
    S[:3, :3] = -nu / E
    S[[0, 1, 2], [0, 1, 2]] = 1 / E
    S[[3, 4, 5], [3, 4, 5]] = 2 * (1 + nu) / E    # = 1 / G
    return S


def stiffness_plane_stress(E: float, nu: float) -> np.ndarray:
    """3x3 D for [eps_xx, eps_yy, gamma_xy] with sig_zz = 0."""
    c = E / (1 - nu ** 2)
    return c * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])


def stiffness_plane_strain(E: float, nu: float) -> np.ndarray:
    """3x3 D for [eps_xx, eps_yy, gamma_xy] with eps_zz = 0 (rows/cols of the 3D Form A)."""
    return stiffness_3d(E, nu)[np.ix_([0, 1, 5], [0, 1, 5])]


def thermal_strain(alpha: float, dT, ndim: int = 6) -> np.ndarray:
    """alpha*dT on the normal components (Voigt vector of length 6, or 3 for 2D)."""
    v = np.zeros(ndim)
    v[: (3 if ndim == 6 else 2)] = alpha * dT
    return v


def hooke_stress(strain: np.ndarray, E: float, nu: float, alpha: float = 0.0, dT=0.0) -> np.ndarray:
    """Form A, written out term by term. ``strain`` (..., 6) Voigt -> stress (..., 6)."""
    e = np.asarray(strain, dtype=float)
    exx, eyy, ezz, gyz, gxz, gxy = (e[..., i] for i in range(6))
    c = E / ((1 + nu) * (1 - 2 * nu))
    th = E * alpha * np.asarray(dT) / (1 - 2 * nu)
    G = E / (2 * (1 + nu))
    sxx = c * ((1 - nu) * exx + nu * eyy + nu * ezz) - th
    syy = c * (nu * exx + (1 - nu) * eyy + nu * ezz) - th
    szz = c * (nu * exx + nu * eyy + (1 - nu) * ezz) - th
    return np.stack([sxx, syy, szz, G * gyz, G * gxz, G * gxy], axis=-1)


def hooke_strain(stress: np.ndarray, E: float, nu: float, alpha: float = 0.0, dT=0.0) -> np.ndarray:
    """Form B, written out term by term. ``stress`` (..., 6) -> strain (..., 6)."""
    s = np.asarray(stress, dtype=float)
    sxx, syy, szz, tyz, txz, txy = (s[..., i] for i in range(6))
    th = alpha * np.asarray(dT)
    G = E / (2 * (1 + nu))
    exx = (sxx - nu * (syy + szz)) / E + th
    eyy = (syy - nu * (sxx + szz)) / E + th
    ezz = (szz - nu * (sxx + syy)) / E + th
    return np.stack([exx, eyy, ezz, tyz / G, txz / G, txy / G], axis=-1)


def complete_2d(strain2: np.ndarray, E: float, nu: float, plane: str, alpha: float = 0.0, dT=0.0):
    """Full 3D strain and stress (..., 6) from 2D strain [eps_xx, eps_yy, gamma_xy].

    Plane stress: sig_zz = 0 and eps_zz follows from Form B. Plane strain: eps_zz = 0 and
    sig_zz follows from Form A.
    """
    e2 = np.asarray(strain2, dtype=float)
    exx, eyy, gxy = e2[..., 0], e2[..., 1], e2[..., 2]
    if plane == "stress":
        ezz = -nu / (1 - nu) * (exx + eyy) + (1 + nu) / (1 - nu) * alpha * np.asarray(dT)
    elif plane == "strain":
        ezz = np.zeros_like(exx)
    else:
        raise ValueError("plane must be 'stress' or 'strain'")
    zero = np.zeros_like(exx)
    strain = np.stack([exx, eyy, ezz, zero, zero, gxy], axis=-1)
    stress = hooke_stress(strain, E, nu, alpha, dT)
    if plane == "stress":
        stress[..., 2] = 0.0            # exactly zero (removes round-off)
    return strain, stress


def _tensor(stress: np.ndarray) -> np.ndarray:
    s = np.asarray(stress, dtype=float)
    T = np.empty(s.shape[:-1] + (3, 3))
    T[..., 0, 0], T[..., 1, 1], T[..., 2, 2] = s[..., 0], s[..., 1], s[..., 2]
    T[..., 1, 2] = T[..., 2, 1] = s[..., 3]
    T[..., 0, 2] = T[..., 2, 0] = s[..., 4]
    T[..., 0, 1] = T[..., 1, 0] = s[..., 5]
    return T


def von_mises(stress: np.ndarray) -> np.ndarray:
    """sig_vm = sqrt( ((sxx-syy)^2 + (syy-szz)^2 + (szz-sxx)^2)/2 + 3 (tyz^2 + txz^2 + txy^2) )."""
    s = np.asarray(stress, dtype=float)
    sxx, syy, szz, tyz, txz, txy = (s[..., i] for i in range(6))
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                   + 3.0 * (tyz ** 2 + txz ** 2 + txy ** 2))


def principal_stresses(stress: np.ndarray) -> np.ndarray:
    """Principal stresses sig1 >= sig2 >= sig3 (eigenvalues of the stress tensor), (..., 3)."""
    return np.linalg.eigvalsh(_tensor(stress))[..., ::-1]


def tresca(stress: np.ndarray) -> np.ndarray:
    """Tresca equivalent stress sig1 - sig3 (= 2 tau_max)."""
    p = principal_stresses(stress)
    return p[..., 0] - p[..., 2]


def factor_of_safety(stress: np.ndarray, yield_strength: float) -> np.ndarray:
    """Yield factor of safety with the von Mises criterion: Sy / sig_vm (inf where unstressed)."""
    vm = von_mises(stress)
    with np.errstate(divide="ignore"):
        return np.where(vm > 0, yield_strength / np.maximum(vm, 1e-300), np.inf)
