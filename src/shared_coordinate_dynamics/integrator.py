"""Euler--Maruyama dynamics for coupled spatial--internal-state matter.

The conservative forces are derived from the Hamiltonian. Uncompensated
density-dependent *spatial* mobility defines a production nonequilibrium
kinetics. Tau-only mobility depending on spatial density is a useful special
case: its own diagonal divergence is zero because density has no direct tau
dependence. Active density-curvature responses and cross covariance are
separately parameterized. All stochastic increments use the Itô convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from . import forces as fo
from . import kernel_utils as ku
from . import mobility_utils as mu
from . import noise_utils as nu
from .interactions import ParamsStat

__all__ = [
    "State",
    "ParamsDyn",
    "compute_local_density_phi",
    "compute_lap_rho_phi",
    "compute_lap_rho_all_phi",
    "active_signal_from_laplacian",
    "smooth_internal_force_direction",
    "compute_snapshot_fields",
    "step",
]

_MOMENTS_CACHE: dict[Tuple[float, float], Tuple[float, float]] = {}


def _moments_cached(rc: float, w: float) -> Tuple[float, float]:
    key = (float(rc), float(w))
    if key not in _MOMENTS_CACHE:
        _MOMENTS_CACHE[key] = ku.moments(rc, w)
    return _MOMENTS_CACHE[key]


@dataclass(slots=True)
class State:
    positions: np.ndarray
    taus: np.ndarray


@dataclass(slots=True)
class ParamsDyn:
    gamma_r0: float
    gamma_tau0: float
    beta_r: float
    beta_tau: float
    rho_c: float
    chi_noise: float
    chi_tau: float
    chi_r: float
    dt: float
    kBT: float = 1.0
    force_r_star: float = 1.0e-8
    force_tau_star: float = 1.0e-8
    cross_noise: bool = True
    density_dependent_r: bool = True
    density_dependent_tau: bool = True
    active_signal_mode: str = "measured"

    def validate(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.kBT < 0.0:
            raise ValueError("kBT must be non-negative")
        if self.force_r_star <= 0.0 or self.force_tau_star <= 0.0:
            raise ValueError("force regularizers must be strictly positive")
        if abs(self.chi_noise) > 1.0:
            raise ValueError("|chi_noise| must not exceed 1 for a globally PSD covariance")
        if self.active_signal_mode not in {
            "measured",
            "shuffled",
            "constant_plus",
            "constant_minus",
        }:
            raise ValueError(
                "active_signal_mode must be measured, shuffled, "
                "constant_plus, or constant_minus"
            )


def smooth_internal_force_direction(force_tau: float, force_tau_star: float) -> float:
    force_tau = float(force_tau)
    force_tau_star = float(force_tau_star)
    if force_tau_star <= 0.0:
        raise ValueError("force_tau_star must be strictly positive")
    return force_tau / np.sqrt(force_tau**2 + force_tau_star**2)


def active_signal_from_laplacian(
    measured_laplacian: np.ndarray,
    mode: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return the signal applied to the active response.

    The measured Laplacian remains a diagnostic even in the constant-signal
    ablations.  This function changes only the field multiplying the active
    response, so every other force, mobility, and stochastic term is held
    fixed.
    """
    measured = np.asarray(measured_laplacian, dtype=float)
    if mode == "measured":
        return measured
    if mode == "shuffled":
        if rng is None:
            raise ValueError("shuffled active signal requires a random generator")
        # Preserve the complete instantaneous empirical distribution while
        # removing its association with particle position and identity.
        return rng.permutation(measured)
    if mode == "constant_plus":
        return np.ones_like(measured)
    if mode == "constant_minus":
        return -np.ones_like(measured)
    raise ValueError(
        "active_signal_mode must be measured, shuffled, "
        "constant_plus, or constant_minus"
    )


def compute_local_density_phi(
    positions: np.ndarray,
    box_size: float,
    neighbor_lists: List[np.ndarray],
    rc: float,
    w: float,
    include_self: bool = True,
) -> np.ndarray:
    particle_count = positions.shape[0]
    rho = np.zeros(particle_count, dtype=float)
    if include_self:
        rho += float(ku.phi(0.0, rc, w))
    lengths = np.fromiter((len(row) for row in neighbor_lists), dtype=int, count=particle_count)
    if int(lengths.sum()) == 0:
        return rho
    sources = np.repeat(np.arange(particle_count), lengths)
    targets = np.concatenate(neighbor_lists)
    displacement = positions[targets] - positions[sources]
    displacement -= box_size * np.round(displacement / box_size)
    weights = ku.phi(np.linalg.norm(displacement, axis=1), rc, w)
    rho += np.bincount(sources, weights=weights, minlength=particle_count)
    return rho


def compute_lap_rho_phi(
    i: int,
    positions: np.ndarray,
    box_size: float,
    neighbor_lists: List[np.ndarray],
    rho: np.ndarray,
    rc: float,
    w: float,
    eps: float = 1.0e-12,
) -> float:
    """Normalized isotropic graph/SPH estimator of the density Laplacian."""
    numerator = 0.0
    denominator = 0.0
    for j in neighbor_lists[i]:
        displacement = positions[j] - positions[i]
        displacement -= box_size * np.round(displacement / box_size)
        weight = float(ku.phi(np.linalg.norm(displacement), rc, w))
        denominator += weight
        numerator += weight * (float(rho[j]) - float(rho[i]))
    M0, M2 = _moments_cached(rc, w)
    return (4.0 * M0 / (M2 + eps)) * numerator / (denominator + eps)


def compute_lap_rho_all_phi(
    positions: np.ndarray,
    box_size: float,
    neighbor_lists: List[np.ndarray],
    rho: np.ndarray,
    rc: float,
    w: float,
    eps: float = 1.0e-12,
) -> np.ndarray:
    """Vectorized evaluation of the same estimator for every particle."""
    particle_count = positions.shape[0]
    lengths = np.fromiter((len(row) for row in neighbor_lists), dtype=int, count=particle_count)
    if int(lengths.sum()) == 0:
        return np.zeros(particle_count, dtype=float)
    sources = np.repeat(np.arange(particle_count), lengths)
    targets = np.concatenate(neighbor_lists)
    displacement = positions[targets] - positions[sources]
    displacement -= box_size * np.round(displacement / box_size)
    weights = ku.phi(np.linalg.norm(displacement, axis=1), rc, w)
    denominator = np.bincount(sources, weights=weights, minlength=particle_count)
    numerator = np.bincount(
        sources,
        weights=weights * (rho[targets] - rho[sources]),
        minlength=particle_count,
    )
    M0, M2 = _moments_cached(rc, w)
    return (4.0 * M0 / (M2 + eps)) * numerator / (denominator + eps)


def _mobility(rho_i: float, params: ParamsDyn) -> mu.Mobility:
    return mu.M_components(
        rho=rho_i,
        gamma_r0=params.gamma_r0,
        gamma_tau0=params.gamma_tau0,
        beta_r=params.beta_r,
        beta_tau=params.beta_tau,
        rho_c=params.rho_c,
        chi_noise=params.chi_noise,
        chi_tau=params.chi_tau,
        chi_r=params.chi_r,
        density_dependent_r=params.density_dependent_r,
        density_dependent_tau=params.density_dependent_tau,
    )


def _mobility_all(rho: np.ndarray, params: ParamsDyn) -> mu.MobilityArrays:
    return mu.M_components_all(
        rho=rho,
        gamma_r0=params.gamma_r0,
        gamma_tau0=params.gamma_tau0,
        beta_r=params.beta_r,
        beta_tau=params.beta_tau,
        rho_c=params.rho_c,
        chi_noise=params.chi_noise,
        chi_tau=params.chi_tau,
        chi_r=params.chi_r,
        density_dependent_r=params.density_dependent_r,
        density_dependent_tau=params.density_dependent_tau,
    )


def compute_snapshot_fields(
    state: State,
    params_stat: ParamsStat,
    params_dyn: ParamsDyn,
    neighbor_lists: List[np.ndarray],
    box_size: float,
) -> Dict[str, np.ndarray]:
    """Evaluate fields saved for provenance and post-processing diagnostics."""
    positions = state.positions
    F_r, F_tau = fo.compute_all_forces(
        positions, state.taus, neighbor_lists, params_stat, box_size
    )
    rho = compute_local_density_phi(
        positions, box_size, neighbor_lists, params_stat.rc, params_stat.w
    )
    lap = compute_lap_rho_all_phi(
        positions,
        box_size,
        neighbor_lists,
        rho,
        params_stat.rc,
        params_stat.w,
    )
    return {
        "rho_loc": rho,
        "lap_loc": lap,
        "force_r_norm": np.linalg.norm(F_r, axis=1),
        "force_tau": F_tau,
    }


def step(
    state: State,
    params_stat: ParamsStat,
    params_dyn: ParamsDyn,
    neighbor_lists: List[np.ndarray],
    box_size: float,
    rng: np.random.Generator,
    active_signal_rng: np.random.Generator | None = None,
) -> None:
    params_dyn.validate()
    positions = state.positions
    taus = state.taus
    dt = params_dyn.dt

    F_r, F_tau = fo.compute_all_forces(
        positions, taus, neighbor_lists, params_stat, box_size
    )
    rho = compute_local_density_phi(
        positions, box_size, neighbor_lists, params_stat.rc, params_stat.w
    )
    lap_all = None
    active_signal = None
    if params_dyn.chi_tau != 0.0 or params_dyn.chi_r != 0.0:
        if params_dyn.active_signal_mode in {"measured", "shuffled"}:
            lap_all = compute_lap_rho_all_phi(
                positions,
                box_size,
                neighbor_lists,
                rho,
                params_stat.rc,
                params_stat.w,
            )
        else:
            # The constant-signal ablation deliberately bypasses the evolving
            # density field in the active term.  The measured field is still
            # evaluated and saved at diagnostic frames by compute_snapshot_fields.
            lap_all = np.zeros_like(rho)
        active_signal = active_signal_from_laplacian(
            lap_all,
            params_dyn.active_signal_mode,
            rng=active_signal_rng,
        )

    mobility = _mobility_all(rho, params_dyn)
    n_r = F_r / np.sqrt(
        np.sum(np.asarray(F_r, dtype=float) ** 2, axis=1)
        + params_dyn.force_r_star**2
    )[:, None]
    n_tau = F_tau / np.sqrt(
        np.asarray(F_tau, dtype=float) ** 2 + params_dyn.force_tau_star**2
    )

    velocity_r = mobility.M_r[:, None] * F_r
    velocity_tau = mobility.M_tau * F_tau
    if params_dyn.chi_tau != 0.0 or params_dyn.chi_r != 0.0:
        if active_signal is None:
            raise RuntimeError("active response requested without an active signal")
        velocity_tau += params_dyn.kBT * mobility.A_tau * active_signal * n_tau
        velocity_r += (
            params_dyn.kBT * mobility.A_r * active_signal
        )[:, None] * n_r

    eta, zeta = nu.draw_noise_all(
        M_r=mobility.M_r,
        M_tau=mobility.M_tau,
        M_noise=mobility.M_noise,
        direction=n_r,
        dt=dt,
        kBT=params_dyn.kBT,
        rng=rng,
        cross_noise=params_dyn.cross_noise,
    )
    positions += (velocity_r * dt + eta).astype(positions.dtype, copy=False)
    taus += (velocity_tau * dt + zeta).astype(taus.dtype, copy=False)
    positions[:] = (positions + 0.5 * box_size) % box_size - 0.5 * box_size
