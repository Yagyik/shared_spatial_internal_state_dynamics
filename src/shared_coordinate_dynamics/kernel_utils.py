"""
kernel_utils.py
===============

Spatial kernels and their moments for the 2 + 1-D cell simulation.

* φ(r; rc, w) — interaction kernel that decays smoothly to 0 near r = rc
* K_loc(r; ell) — Gaussian smoothing kernel used to measure local density
* moments(rc, w) — zeroth and second moments M0, M2 of φ
"""

from __future__ import annotations
import numpy as np
from typing import Tuple

__all__ = ["phi", "K_loc", "moments"]


def phi(r: np.ndarray | float, rc: float, w: float) -> np.ndarray | float:
    """
    Smooth cut-off interaction kernel.

    φ(r) = ½ [1 − tanh((r − rc) / w)]

    Parameters
    ----------
    r : array_like or float
        Pairwise distance(s).
    rc : float
        Cut-off radius.
    w : float
        Smoothing width (0.05 – 0.2 rc typically).

    Returns
    -------
    φ : same shape as ``r``
    """
    return 0.5 * (1.0 - np.tanh((np.asarray(r) - rc) / w))


def K_loc(r: np.ndarray | float, ell: float) -> np.ndarray | float:
    """
    Gaussian kernel for computing the local density felt by a particle.

    K(r) = (1 / (2π ℓ²)) exp(−r² / (2 ℓ²))

    Parameters
    ----------
    r : array_like or float
        Distance(s) from the evaluation point (periodic min-image distance).
    ell : float
        Kernel width (default: same as interaction cut-off ``rc``).

    Returns
    -------
    K : same shape as ``r``
    """
    prefactor = 1.0 / (2.0 * np.pi * ell * ell)
    return prefactor * np.exp(-0.5 * (np.asarray(r) / ell) ** 2)


def moments(rc: float, w: float) -> Tuple[float, float]:
    """
    Compute the isotropic moments::

        M0 = ∫ φ(r) d²r
        M2 = ∫ r² φ(r) d²r

    in 2-D using polar coordinates.

    Parameters
    ----------
    rc : float
        Cut-off radius of φ.
    w : float
        Smoothing width of φ.

    Returns
    -------
    M0, M2 : float
        Zeroth and second moments.
    """
    # numerical quadrature (Gauss–Legendre) over r ∈ [0, r_c + 6 w]
    r_max = rc + 6.0 * w  # tanh≈1 beyond 6 widths
    r_grid, weights = np.polynomial.legendre.leggauss(400)
    # map Legendre points x ∈ [−1,1] → r ∈ [0, r_max]
    r_vals = 0.5 * (r_grid + 1.0) * r_max
    jac = 0.5 * r_max
    phi_vals = phi(r_vals, rc, w)

    integrand_M0 = phi_vals * r_vals
    integrand_M2 = phi_vals * (r_vals ** 3)

    M0 = 2.0 * np.pi * jac * np.sum(integrand_M0 * weights)
    M2 = 2.0 * np.pi * jac * np.sum(integrand_M2 * weights)
    return M0, M2
