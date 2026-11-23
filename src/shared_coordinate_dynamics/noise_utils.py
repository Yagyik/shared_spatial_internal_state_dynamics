"""Gaussian increments for two spatial and one internal-state coordinate.

When active cross noise is enabled, its spatial/internal covariance is aligned
with the instantaneous conservative spatial-force direction ``n_r``:

    Cov(d r, d tau) = 2 kBT M_noise n_r dt.

The construction rotates with the aggregate. At zero spatial force the
regularized direction is zero and the cross covariance vanishes.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = [
    "smooth_vector_direction",
    "draw_noise",
    "draw_noise_all",
    "increment_covariance",
]


def smooth_vector_direction(vector: np.ndarray, force_star: float) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    force_star = float(force_star)
    if force_star <= 0.0:
        raise ValueError("force_star must be strictly positive")
    return vector / np.sqrt(float(np.dot(vector, vector)) + force_star**2)


def increment_covariance(
    M_r: float,
    M_tau: float,
    M_noise: float,
    direction: np.ndarray,
    dt: float,
    kBT: float,
) -> np.ndarray:
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (2,):
        raise ValueError("direction must be a two-vector")
    if M_r < 0.0 or M_tau < 0.0 or dt <= 0.0 or kBT < 0.0:
        raise ValueError("mobilities and kBT must be non-negative; dt must be positive")

    direction_norm = float(np.linalg.norm(direction))
    bound = np.sqrt(max(M_r * M_tau, 0.0))
    if abs(M_noise) * direction_norm > bound * (1.0 + 1.0e-12):
        raise ValueError(
            "cross-noise covariance is not positive semidefinite: "
            "require |M_noise|*||direction|| <= sqrt(M_r*M_tau)"
        )

    mobility = np.zeros((3, 3), dtype=float)
    mobility[0, 0] = M_r
    mobility[1, 1] = M_r
    mobility[2, 2] = M_tau
    mobility[:2, 2] = M_noise * direction
    mobility[2, :2] = M_noise * direction
    return 2.0 * kBT * dt * mobility


def draw_noise(
    *,
    M_r: float,
    M_tau: float,
    M_noise: float,
    direction: np.ndarray,
    dt: float,
    kBT: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    cross_noise: bool = True,
) -> Tuple[np.ndarray, float]:
    if rng is None:
        rng = np.random.default_rng()

    if not cross_noise or M_noise == 0.0:
        eta = rng.normal(0.0, np.sqrt(2.0 * kBT * M_r * dt), size=2)
        zeta = float(rng.normal(0.0, np.sqrt(2.0 * kBT * M_tau * dt)))
        return eta, zeta

    # Draw in the instantaneous parallel/perpendicular basis. This avoids a
    # 3x3 factorization for every particle at every integration step.
    direction_norm = float(np.linalg.norm(direction))
    if abs(M_noise) * direction_norm > np.sqrt(M_r * M_tau) * (1.0 + 1.0e-12):
        raise ValueError("cross-noise covariance is not positive semidefinite")
    if direction_norm <= 1.0e-15:
        eta = rng.normal(0.0, np.sqrt(2.0 * kBT * M_r * dt), size=2)
        zeta = float(rng.normal(0.0, np.sqrt(2.0 * kBT * M_tau * dt)))
        return eta, zeta

    parallel = direction / direction_norm
    perpendicular = np.array([-parallel[1], parallel[0]])
    correlation = M_noise * direction_norm / np.sqrt(M_r * M_tau)
    correlation = float(np.clip(correlation, -1.0, 1.0))
    z_parallel, z_perpendicular, z_tau = rng.normal(size=3)
    spatial_scale = np.sqrt(2.0 * kBT * M_r * dt)
    tau_scale = np.sqrt(2.0 * kBT * M_tau * dt)
    eta = spatial_scale * (
        z_parallel * parallel + z_perpendicular * perpendicular
    )
    zeta = tau_scale * (
        correlation * z_parallel
        + np.sqrt(max(0.0, 1.0 - correlation**2)) * z_tau
    )
    return eta, float(zeta)


def draw_noise_all(
    *,
    M_r: np.ndarray,
    M_tau: np.ndarray,
    M_noise: np.ndarray,
    direction: np.ndarray,
    dt: float,
    kBT: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    cross_noise: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized equivalent of calling :func:`draw_noise` particle by particle.

    The random array is shaped ``(N, 3)`` so its flattened draw order is the
    same as the scalar loop: two spatial normals followed by one internal
    normal for each particle.
    """
    if rng is None:
        rng = np.random.default_rng()
    M_r = np.asarray(M_r, dtype=float)
    M_tau = np.asarray(M_tau, dtype=float)
    M_noise = np.asarray(M_noise, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if M_r.ndim != 1 or M_tau.shape != M_r.shape or M_noise.shape != M_r.shape:
        raise ValueError("mobility arrays must be one-dimensional with equal shapes")
    if direction.shape != (M_r.size, 2):
        raise ValueError("direction must have shape (N,2)")
    if np.any(M_r < 0.0) or np.any(M_tau < 0.0) or dt <= 0.0 or kBT < 0.0:
        raise ValueError("mobilities and kBT must be non-negative; dt must be positive")

    normals = rng.normal(size=(M_r.size, 3))
    spatial_scale = np.sqrt(2.0 * kBT * M_r * dt)
    tau_scale = np.sqrt(2.0 * kBT * M_tau * dt)
    if not cross_noise or np.all(M_noise == 0.0):
        return spatial_scale[:, None] * normals[:, :2], tau_scale * normals[:, 2]

    direction_norm = np.linalg.norm(direction, axis=1)
    bound = np.sqrt(M_r * M_tau)
    if np.any(np.abs(M_noise) * direction_norm > bound * (1.0 + 1.0e-12)):
        raise ValueError("cross-noise covariance is not positive semidefinite")

    eta = np.empty((M_r.size, 2), dtype=float)
    zeta = np.empty(M_r.size, dtype=float)
    coupled = (direction_norm > 1.0e-15) & (M_noise != 0.0)
    uncoupled = ~coupled
    if np.any(coupled):
        parallel = direction[coupled] / direction_norm[coupled, None]
        perpendicular = np.column_stack((-parallel[:, 1], parallel[:, 0]))
        correlation = (
            M_noise[coupled]
            * direction_norm[coupled]
            / np.sqrt(M_r[coupled] * M_tau[coupled])
        )
        correlation = np.clip(correlation, -1.0, 1.0)
        eta[coupled] = spatial_scale[coupled, None] * (
            normals[coupled, 0, None] * parallel
            + normals[coupled, 1, None] * perpendicular
        )
        zeta[coupled] = tau_scale[coupled] * (
            correlation * normals[coupled, 0]
            + np.sqrt(np.maximum(0.0, 1.0 - correlation**2))
            * normals[coupled, 2]
        )
    if np.any(uncoupled):
        eta[uncoupled] = spatial_scale[uncoupled, None] * normals[uncoupled, :2]
        zeta[uncoupled] = tau_scale[uncoupled] * normals[uncoupled, 2]
    return eta, zeta
