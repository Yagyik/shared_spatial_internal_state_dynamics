"""Interaction potentials and analytic derivatives for the model.

Radial interaction (pair i-j, distance r = |r_j - r_i|, phenotype difference Δτ = τ_i - τ_j):

    V_ij(r, Δτ) = Φ_H(r; a) + J(Δτ) Φ_shell(r; a, r_c)  +  C(Δτ) * 1_{r<a}

where

    Φ_H(r;a) = ε_rep * ((a-r)/a)^{α_rep} Θ(a-r)                                (Hertzian core repulsion)

    J(Δτ)    = J0 + J2 * (1 - (Δτ/σ_τ)^2) Θ(σ_τ - |Δτ|)                         (phenotype coupling)

    Φ_shell(r;a,r_c) = -ε_att * (1 - q(s(u))) Θ(r-a) Θ(r_c-r)                  (flat-end tanh-like shell)
        u = (r-a)/(r_c-a) ∈ [0,1]
        s(u) = 3u^2 - 2u^3                                                    (smoothstep; s'(0)=s'(1)=0)
        q(z) = [tanh(κ(z-1/2)) + tanh(κ/2)] / [2 tanh(κ/2)]                   (tanh-shaped map [0,1]→[0,1])

The constant offset for r<a is chosen as C(Δτ)=J(Δτ) Φ_shell(a) so that V_ij is continuous at r=a.
It is r-independent and therefore does not affect positional forces, but its Δτ-dependence contributes to the
internal-state force inside the core.

Forces (conservative, no noise here):

    F_i^r   = -∂H/∂r_i = Σ_{j∈nbr(i)}  (d/dr V_ij(r,Δτ)) * (r_j - r_i)/r
    F_i^τ   = -∂H/∂τ_i = -Σ_{j∈nbr(i)} (dJ/dΔτ)(Δτ) * Φ_eff(r; a,r_c)  - dV_intr/dτ_i

where Φ_eff(r)=Φ_shell(a) for r<a and Φ_eff(r)=Φ_shell(r) otherwise.

Intrinsic single-cell τ potential is kept:

    V_intr(τ) = (λ/2) τ^2 (τ-1)^2,  so  -dV_intr/dτ = -λ τ (τ-1)(2τ-1).

Notes
-----
* All derivatives are analytic (no finite-difference spikes at r=a).
* Φ_shell is constructed so that Φ_shell'(a)=Φ_shell'(r_c)=0 and Φ_shell(r_c)=0.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple

__all__ = [
    "ParamsStat",
    "phi_rep",
    "dphi_rep_dr",
    "phi_shell",
    "dphi_shell_dr",
    "J_delta",
    "dJ_dtau",
    "pair_forces",
    "pair_energies",
]


# ---------------------------------------------------------------------
# Parameter container
# ---------------------------------------------------------------------
@dataclass(slots=True)
class ParamsStat:
    # phenotype parameters
    J0: float
    J2: float
    sigma_tau: float

    # geometric parameters
    rc: float
    a: float

    # shell-shape control (steepness in [a, rc])
    kappa: float = 10.0

    # smoothing width for *spatial kernel* φ(r;rc,w) used elsewhere (integrator)
    w: float = 0.1

    # elastic core (Hertz-like)
    epsilon_rep: float = 1.0
    alpha_rep: float = 2.5

    # shell amplitude
    epsilon_att: float = 1.0

    # intrinsic phenotype potential (kept as before)
    lam: float = 10.0


# ---------------------------------------------------------------------
# Hertz repulsion Φ_H and derivative
# ---------------------------------------------------------------------
def phi_rep(r: np.ndarray | float, p: ParamsStat) -> np.ndarray | float:
    """Hertzian repulsive core Φ_H(r); nonzero only for r < a."""
    r_arr = np.asarray(r, dtype=float)
    x = (p.a - r_arr) / p.a
    out = np.zeros_like(r_arr)
    m = x > 0
    out[m] = p.epsilon_rep * x[m] ** p.alpha_rep
    return out


def dphi_rep_dr(r: np.ndarray | float, p: ParamsStat) -> np.ndarray | float:
    """
    Derivative dΦ_H/dr.

    For r < a, dΦ_H/dr is **negative** (potential decreases as r increases toward a).
    For r >= a, derivative is 0.
    """
    r_arr = np.asarray(r, dtype=float)
    x = (p.a - r_arr) / p.a
    out = np.zeros_like(r_arr)
    m = x > 0
    if p.alpha_rep == 0:
        return out
    out[m] = -p.epsilon_rep * p.alpha_rep * x[m] ** (p.alpha_rep - 1) / p.a
    return out


# ---------------------------------------------------------------------
# Flat-end tanh-like shell Φ_shell and derivative
# ---------------------------------------------------------------------
def _smoothstep(u: np.ndarray) -> np.ndarray:
    return 3.0 * u * u - 2.0 * u * u * u


def _dsmoothstep_du(u: np.ndarray) -> np.ndarray:
    return 6.0 * u - 6.0 * u * u


def _q_tanh01(z: np.ndarray, kappa: float) -> np.ndarray:
    return (np.tanh(kappa * (z - 0.5)) + np.tanh(kappa / 2.0)) / (2.0 * np.tanh(kappa / 2.0))


def _dq_tanh01_dz(z: np.ndarray, kappa: float) -> np.ndarray:
    denom = 2.0 * np.tanh(kappa / 2.0)
    x = kappa * (z - 0.5)
    sech2 = 1.0 / (np.cosh(x) ** 2)
    return (kappa * sech2) / denom


def phi_shell(r: np.ndarray | float, p: ParamsStat) -> np.ndarray | float:
    """
    Φ_shell(r) = -ε_att * (1 - q(s(u))) for r in [a, rc], else 0,
    with u=(r-a)/(rc-a).
    """
    r_arr = np.asarray(r, dtype=float)
    out = np.zeros_like(r_arr)
    m = (r_arr >= p.a) & (r_arr <= p.rc)
    if not np.any(m):
        return out
    u = (r_arr[m] - p.a) / (p.rc - p.a)
    z = _smoothstep(u)
    g = _q_tanh01(z, p.kappa)
    out[m] = -p.epsilon_att * (1.0 - g)
    return out


def dphi_shell_dr(r: np.ndarray | float, p: ParamsStat) -> np.ndarray | float:
    """
    Analytic derivative dΦ_shell/dr.

    dΦ/dr = ε_att * q'(s(u)) * s'(u) * (1/(rc-a)) for r in [a, rc], else 0.

    Guarantees dΦ/dr = 0 at r=a and r=rc (flat endpoints).
    """
    r_arr = np.asarray(r, dtype=float)
    out = np.zeros_like(r_arr)
    m = (r_arr >= p.a) & (r_arr <= p.rc)
    if not np.any(m):
        return out
    u = (r_arr[m] - p.a) / (p.rc - p.a)
    z = _smoothstep(u)
    dz_du = _dsmoothstep_du(u)
    dq_dz = _dq_tanh01_dz(z, p.kappa)
    du_dr = 1.0 / (p.rc - p.a)
    out[m] = p.epsilon_att * dq_dz * dz_du * du_dr
    return out


# ---------------------------------------------------------------------
# Phenotype weight J(Δτ) and derivative
# ---------------------------------------------------------------------
def J_delta(delta_tau: np.ndarray | float, p: ParamsStat) -> np.ndarray | float:
    """J(Δτ) = J0 + J2*(1 - (Δτ/σ)^2) Θ(σ - |Δτ|)."""
    dt = np.asarray(delta_tau, dtype=float)
    abs_dt = np.abs(dt)
    factor = np.where(abs_dt < p.sigma_tau, 1.0 - (dt / p.sigma_tau) ** 2, 0.0)
    return p.J0 + p.J2 * factor


def dJ_dtau(delta_tau: np.ndarray | float, p: ParamsStat) -> np.ndarray | float:
    """
    dJ/dτ_i given Δτ = τ_i - τ_j.

    Since dΔτ/dτ_i = 1, this equals dJ/d(Δτ).
    """
    dt = np.asarray(delta_tau, dtype=float)
    abs_dt = np.abs(dt)
    deriv = np.where(abs_dt < p.sigma_tau, -2.0 * p.J2 * dt / (p.sigma_tau ** 2), 0.0)
    return deriv


# ---------------------------------------------------------------------
# Pairwise forces / energies for one i and its neighbor list
# ---------------------------------------------------------------------
def pair_forces(
    pos_i: np.ndarray,
    tau_i: float,
    positions: np.ndarray,
    taus: np.ndarray,
    nbr_ids: np.ndarray,
    p: ParamsStat,
) -> Tuple[np.ndarray, float]:
    """
    Forces on particle i from neighbors j in nbr_ids.

    Returns
    -------
    F_r_i  : (2,) array,  -∂H/∂r_i
    F_tau_i: float,      -∂H/∂τ_i
    """
    # intrinsic τ force always present
    F_tau_intr = -p.lam * tau_i * (tau_i - 1.0) * (2.0 * tau_i - 1.0)

    if nbr_ids.size == 0:
        return np.zeros(2), F_tau_intr

    r_vec = positions[nbr_ids] - pos_i
    r = np.linalg.norm(r_vec, axis=1)
    r_safe = np.maximum(r, 1e-12)

    dtau = tau_i - taus[nbr_ids]
    J_val = J_delta(dtau, p)

    # radial derivatives
    dVdr = J_val * dphi_shell_dr(r, p) + dphi_rep_dr(r, p)  # d/dr (J Φ_shell + Φ_H)

    # Correct sign: F_i = Σ_j (dV/dr) * (r_j - r_i)/r
    coeff = (dVdr / r_safe)[:, None]
    F_r = (coeff * r_vec).sum(axis=0)

    # Tau force: the shell and the continuity offset depend on τ via J(Δτ).
    # Inside the core, differentiate J(Δτ) * Φ_shell(a), not the zero-valued
    # shell function. This keeps the force equal to -∂V/∂τ everywhere.
    dJ = dJ_dtau(dtau, p)
    shell_r = phi_shell(r, p)
    shell_a = float(phi_shell(np.array([p.a], dtype=float), p)[0])
    shell_eff = np.where(r < p.a, shell_a, shell_r)
    F_tau_pair = -np.sum(dJ * shell_eff)

    return F_r, (F_tau_pair + F_tau_intr)


def pair_energies(
    pos_i: np.ndarray,
    tau_i: float,
    positions: np.ndarray,
    taus: np.ndarray,
    nbr_ids: np.ndarray,
    p: ParamsStat,
) -> Tuple[float, float]:
    """
    Energies associated with particle i (not halved; caller may remove double-counting).

    Returns
    -------
    E_r_i  : float  (pairwise contribution sum_j V_ij)
    E_tau_i: float  (intrinsic τ potential only, plus optional bookkeeping)
    """
    E_tau_intr = 0.5 * p.lam * (tau_i ** 2) * ((tau_i - 1.0) ** 2)

    if nbr_ids.size == 0:
        return 0.0, E_tau_intr

    r_vec = positions[nbr_ids] - pos_i
    r = np.linalg.norm(r_vec, axis=1)

    dtau = tau_i - taus[nbr_ids]
    J_val = J_delta(dtau, p)

    # shell with continuity offset inside core:
    shell_r = phi_shell(r, p)
    shell_a = float(phi_shell(np.array([p.a], dtype=float), p)[0])  # = -epsilon_att
    shell_eff = np.where(r < p.a, shell_a, shell_r)

    E_pairs = np.sum(phi_rep(r, p) + J_val * shell_eff)
    return float(E_pairs), float(E_tau_intr)
