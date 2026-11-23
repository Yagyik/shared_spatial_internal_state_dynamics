"""Vectorised conservative forces for all particles.

Exposed functions
-----------------
compute_all_forces(...)
    Return arrays F_r (N, 2) and F_tau (N,) for every cell.

minimum_image(vec, box_size)
    Apply periodic wrapping to a displacement vector.
"""

from __future__ import annotations
import numpy as np
from typing import List, Tuple

from .interactions import (
    J_delta,
    ParamsStat,
    dJ_dtau,
    dphi_rep_dr,
    dphi_shell_dr,
    phi_shell,
)


__all__ = ["minimum_image", "compute_all_forces"]


# ------------------------------------------------------------------ #
#  Periodic minimum-image displacement
# ------------------------------------------------------------------ #
def minimum_image(vec: np.ndarray, box_size: float) -> np.ndarray:
    """
    Apply periodic wrapping to displacement vector(s).

    Parameters
    ----------
    vec : ndarray, shape (..., 2)
        Raw displacement(s) r_j − r_i.
    box_size : float
        Domain length in x and y (square box, periodic).

    Returns
    -------
    vec_mi : ndarray, same shape
        Displacements shifted into interval (−L/2, L/2].
    """
    half_box = 0.5 * box_size
    vec_mi = vec - box_size * np.round(vec / box_size)
    # ensure in (−L/2, L/2]
    vec_mi[np.abs(vec_mi) > half_box] -= (
        np.sign(vec_mi[np.abs(vec_mi) > half_box]) * box_size
    )
    return vec_mi


# ------------------------------------------------------------------ #
#  Main driver
# ------------------------------------------------------------------ #
def compute_all_forces(
    positions: np.ndarray,           # (N, 2)
    taus: np.ndarray,                # (N,)
    neighbor_lists: List[np.ndarray],
    params: ParamsStat,
    box_size: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Conservative forces for the entire system.

    Parameters
    ----------
    positions : ndarray, shape (N, 2)
        Current positions.
    taus : ndarray, shape (N,)
        Current τ values.
    neighbor_lists : list of ndarray[int]
        neighbor_lists[i] = array of indices j within rc of i
        (include periodic images via KD-tree with box wrapping).
    params : ParamsStat
        Static interaction parameters.
    box_size : float
        Periodic domain length (same in x and y).

    Returns
    -------
    F_r : ndarray, shape (N, 2)
        -∂H/∂r_i  for each i.
    F_tau : ndarray, shape (N,)
        -∂H/∂τ_i  for each i.
    """
    particle_count = positions.shape[0]
    F_r = np.zeros_like(positions)
    tau_values = np.asarray(taus, dtype=float)
    F_tau = (
        -params.lam
        * tau_values
        * (tau_values - 1.0)
        * (2.0 * tau_values - 1.0)
    )

    lengths = np.fromiter(
        (len(row) for row in neighbor_lists), dtype=int, count=particle_count
    )
    edge_count = int(lengths.sum())
    if edge_count == 0:
        return F_r, F_tau

    # Evaluate every directed neighbour contribution in one batch. Neighbour
    # rows remain contiguous, so the final per-particle reductions retain the
    # same row-wise summation structure as the scalar reference.
    sources = np.repeat(np.arange(particle_count), lengths)
    targets = np.concatenate(neighbor_lists)
    displacement = minimum_image(
        positions[targets] - positions[sources], box_size
    )
    distance = np.linalg.norm(displacement, axis=1)
    safe_distance = np.maximum(distance, 1.0e-12)
    delta_tau = taus[sources] - taus[targets]

    coupling = J_delta(delta_tau, params)
    radial_derivative = (
        coupling * dphi_shell_dr(distance, params)
        + dphi_rep_dr(distance, params)
    )
    radial_contribution = (
        radial_derivative / safe_distance
    )[:, None] * displacement

    shell = phi_shell(distance, params)
    shell_at_core = float(
        phi_shell(np.asarray([params.a], dtype=float), params)[0]
    )
    effective_shell = np.where(distance < params.a, shell_at_core, shell)
    internal_contribution = -dJ_dtau(delta_tau, params) * effective_shell

    offsets = np.concatenate(([0], np.cumsum(lengths)))
    for i in range(particle_count):
        start, stop = int(offsets[i]), int(offsets[i + 1])
        if start == stop:
            continue
        F_r[i] = radial_contribution[start:stop].sum(axis=0)
        F_tau[i] += internal_contribution[start:stop].sum()

    return F_r, F_tau
