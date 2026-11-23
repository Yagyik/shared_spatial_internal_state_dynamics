"""Core trajectory observables used in the manuscript."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def centered_positions(positions: np.ndarray, box_size: float) -> np.ndarray:
    """Center a compact periodic aggregate using its circular mean."""
    angles = 2.0 * np.pi * positions / box_size
    mean_angle = np.arctan2(
        np.mean(np.sin(angles), axis=0), np.mean(np.cos(angles), axis=0)
    )
    center = box_size * mean_angle / (2.0 * np.pi)
    return (positions - center + 0.5 * box_size) % box_size - 0.5 * box_size


def largest_cluster_fraction(
    positions: np.ndarray, box_size: float, link_distance: float
) -> float:
    """Fraction of particles in the largest distance-connected component."""
    shifted = (positions + 0.5 * box_size) % box_size
    pairs = cKDTree(shifted, boxsize=box_size).query_pairs(link_distance)
    parent = np.arange(positions.shape[0])
    size = np.ones(positions.shape[0], dtype=int)

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return int(index)

    for left, right in pairs:
        left_root, right_root = root(left), root(right)
        if left_root == right_root:
            continue
        if size[left_root] < size[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        size[left_root] += size[right_root]
    counts = np.bincount([root(index) for index in range(positions.shape[0])])
    return float(np.max(counts) / positions.shape[0])


def effective_pair_coupling(
    positions: np.ndarray,
    taus: np.ndarray,
    box_size: float,
    rc: float,
    J0: float,
    J2: float,
    sigma_tau: float,
    a: float,
    kappa: float,
) -> float:
    """Contact-weighted mean state-dependent coupling, J_eff."""
    shifted = (positions + 0.5 * box_size) % box_size
    pairs = cKDTree(shifted, boxsize=box_size).query_pairs(rc)
    if not pairs:
        return float("nan")
    indices = np.asarray(list(pairs), dtype=int)
    displacement = positions[indices[:, 1]] - positions[indices[:, 0]]
    displacement -= box_size * np.round(displacement / box_size)
    distance = np.linalg.norm(displacement, axis=1)
    weights = np.ones_like(distance)
    shell = distance >= a
    u = np.clip((distance[shell] - a) / (rc - a), 0.0, 1.0)
    smoothstep = 3.0 * u**2 - 2.0 * u**3
    mapped = (
        np.tanh(kappa * (smoothstep - 0.5)) + np.tanh(kappa / 2.0)
    ) / (2.0 * np.tanh(kappa / 2.0))
    weights[shell] = 1.0 - mapped
    delta_tau = taus[indices[:, 0]] - taus[indices[:, 1]]
    similarity = np.where(
        np.abs(delta_tau) < sigma_tau,
        1.0 - (delta_tau / sigma_tau) ** 2,
        0.0,
    )
    coupling = J0 + J2 * similarity
    return float(np.sum(weights * coupling) / np.sum(weights))


def initial_rim_mask(initial_positions: np.ndarray, box_size: float) -> np.ndarray:
    """Particles in the outer radial quintile of the initial aggregate."""
    radii = np.linalg.norm(centered_positions(initial_positions, box_size), axis=1)
    return radii >= np.quantile(radii, 0.8)


def initial_rim_tau_sd(taus: np.ndarray, rim_mask: np.ndarray) -> float:
    """Internal-state standard deviation of the fixed initial-rim cohort."""
    return float(np.std(taus[rim_mask]))
