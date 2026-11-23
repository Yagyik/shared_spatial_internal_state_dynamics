"""Mobility and cross-coupling coefficients for the revised model.

The diagonal mobilities may depend on the local density. Three dimensionless
strengths are deliberately kept separate: ``chi_noise`` controls active cross
covariance, while ``chi_tau`` and ``chi_r`` control density-curvature response
in the internal and spatial equations. The rigorously passive reference uses
constant diagonal mobilities and sets all three strengths to zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "Mobility",
    "MobilityArrays",
    "gamma_r",
    "gamma_tau",
    "M_components",
    "M_components_all",
]


@dataclass(frozen=True, slots=True)
class Mobility:
    M_r: float
    M_tau: float
    M_noise: float
    A_tau: float
    A_r: float


@dataclass(frozen=True, slots=True)
class MobilityArrays:
    M_r: np.ndarray
    M_tau: np.ndarray
    M_noise: np.ndarray
    A_tau: np.ndarray
    A_r: np.ndarray


def _friction(
    rho: float,
    gamma0: float,
    beta: float,
    rho_c: float,
    density_dependent: bool,
) -> float:
    if gamma0 <= 0.0:
        raise ValueError("gamma0 must be positive")
    if not density_dependent:
        return float(gamma0)
    if rho_c <= 0.0:
        raise ValueError("rho_c must be positive for density-dependent mobility")
    if beta < 0.0:
        raise ValueError("mobility exponent beta must be non-negative")
    return float(gamma0 * (1.0 + (max(float(rho), 0.0) / rho_c) ** beta))


def gamma_r(
    rho: float,
    gamma_r0: float,
    beta_r: float,
    rho_c: float,
    density_dependent: bool = True,
) -> float:
    return _friction(rho, gamma_r0, beta_r, rho_c, density_dependent)


def gamma_tau(
    rho: float,
    gamma_tau0: float,
    beta_tau: float,
    rho_c: float,
    density_dependent: bool = True,
) -> float:
    return _friction(rho, gamma_tau0, beta_tau, rho_c, density_dependent)


def M_components(
    *,
    rho: float,
    gamma_r0: float,
    gamma_tau0: float,
    beta_r: float,
    beta_tau: float,
    rho_c: float,
    chi_noise: float,
    chi_tau: float,
    chi_r: float,
    density_dependent_r: bool,
    density_dependent_tau: bool,
) -> Mobility:
    """Return diagonal mobilities and independently controlled cross scales."""
    M_r = 1.0 / gamma_r(
        rho, gamma_r0, beta_r, rho_c, density_dependent_r
    )
    M_tau = 1.0 / gamma_tau(
        rho, gamma_tau0, beta_tau, rho_c, density_dependent_tau
    )
    geometric_mobility = np.sqrt(max(M_r, 0.0) * max(M_tau, 0.0))
    return Mobility(
        M_r=M_r,
        M_tau=M_tau,
        M_noise=float(chi_noise) * geometric_mobility,
        A_tau=float(chi_tau) * geometric_mobility,
        A_r=float(chi_r) * geometric_mobility,
    )


def M_components_all(
    *,
    rho: np.ndarray,
    gamma_r0: float,
    gamma_tau0: float,
    beta_r: float,
    beta_tau: float,
    rho_c: float,
    chi_noise: float,
    chi_tau: float,
    chi_r: float,
    density_dependent_r: bool,
    density_dependent_tau: bool,
) -> MobilityArrays:
    """Vectorized counterpart of :func:`M_components`."""
    rho = np.asarray(rho, dtype=float)
    if gamma_r0 <= 0.0 or gamma_tau0 <= 0.0:
        raise ValueError("baseline frictions must be positive")
    if rho_c <= 0.0 and (density_dependent_r or density_dependent_tau):
        raise ValueError("rho_c must be positive for density-dependent mobility")
    if beta_r < 0.0 or beta_tau < 0.0:
        raise ValueError("mobility exponents must be non-negative")

    nonnegative_rho = np.maximum(rho, 0.0)
    if density_dependent_r:
        gamma_r_values = gamma_r0 * (
            1.0 + (nonnegative_rho / rho_c) ** beta_r
        )
    else:
        gamma_r_values = np.full_like(rho, gamma_r0, dtype=float)
    if density_dependent_tau:
        gamma_tau_values = gamma_tau0 * (
            1.0 + (nonnegative_rho / rho_c) ** beta_tau
        )
    else:
        gamma_tau_values = np.full_like(rho, gamma_tau0, dtype=float)

    M_r = 1.0 / gamma_r_values
    M_tau = 1.0 / gamma_tau_values
    geometric_mobility = np.sqrt(np.maximum(M_r, 0.0) * np.maximum(M_tau, 0.0))
    return MobilityArrays(
        M_r=M_r,
        M_tau=M_tau,
        M_noise=float(chi_noise) * geometric_mobility,
        A_tau=float(chi_tau) * geometric_mobility,
        A_r=float(chi_r) * geometric_mobility,
    )
