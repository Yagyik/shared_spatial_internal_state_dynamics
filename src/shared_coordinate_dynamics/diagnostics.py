"""Trajectory output and diagnostics for the interaction model.

This module computes and stores:
  * total energy H(t)
  * mean-square displacement MSD(t)
  * snapshots of positions and taus
  * local density rho_loc and laplacian proxy lap_loc

Energy is computed consistently with the interaction rules in
`interactions.pair_energies`:

    H = sum_{i<j} V(r_ij, Δτ_ij) + sum_i V_intr(τ_i)

We compute it as:

    H_pairs = 0.5 * sum_i sum_{j in nbr(i)} V_ij
    H_intr  = sum_i V_intr(τ_i)

so that double counting over symmetric neighbor lists is removed.
"""

from __future__ import annotations

import numpy as np
import h5py
from typing import List
from dataclasses import dataclass

from .interactions import ParamsStat, pair_energies
from .forces import minimum_image

__all__ = ["Diagnostics", "create_h5"]


def create_h5(filename: str, N: int) -> h5py.File:
    """Create an HDF5 trajectory with extendible, compressed datasets."""
    f = h5py.File(filename, "w")
    maxshape = (None, N)
    options = {"compression": "gzip", "compression_opts": 1, "shuffle": True}
    f.create_dataset("step", (0,), maxshape=(None,), dtype=np.int64, **options)
    f.create_dataset("time", (0,), maxshape=(None,), dtype=np.float64, **options)
    f.create_dataset("energy", (0,), maxshape=(None,), dtype=np.float64, **options)
    f.create_dataset("tau", (0, N), maxshape=maxshape, dtype=np.float32, **options)
    f.create_dataset("pos", (0, N, 2), maxshape=(None, N, 2), dtype=np.float32, **options)
    f.create_dataset("rho_loc", (0, N), maxshape=maxshape, dtype=np.float32, **options)
    f.create_dataset("lap_loc", (0, N), maxshape=maxshape, dtype=np.float32, **options)
    f.create_dataset("force_r_norm", (0, N), maxshape=maxshape, dtype=np.float32, **options)
    f.create_dataset("force_tau", (0, N), maxshape=maxshape, dtype=np.float32, **options)
    return f


@dataclass
class Diagnostics:
    params_stat: ParamsStat
    box_size: float
    h5file: h5py.File
    initial_pos: np.ndarray

    energy_list: List[float] = None

    def __post_init__(self):
        self.energy_list = []

    def compute_energy(
        self,
        positions: np.ndarray,
        taus: np.ndarray,
        neighbor_lists: List[np.ndarray],
    ) -> float:
        """Compute total energy consistent with pair_energies."""
        N = positions.shape[0]
        H_pairs = 0.0
        H_intr = 0.0

        # We must apply minimum-image convention when evaluating pair energies,
        # exactly as in forces.
        for i in range(N):
            nbr_ids = neighbor_lists[i]
            if nbr_ids.size == 0:
                # pair_energies returns (0.0, V_intr)
                _, e_intr = pair_energies(positions[i], float(taus[i]), positions, taus, nbr_ids, self.params_stat)
                H_intr += e_intr
                continue

            disp = positions[nbr_ids] - positions[i]
            disp = minimum_image(disp, self.box_size)
            pos_wrapped = positions.copy()
            pos_wrapped[nbr_ids] = positions[i] + disp

            e_pairs_i, e_intr_i = pair_energies(
                positions[i],
                float(taus[i]),
                pos_wrapped,
                taus,
                nbr_ids,
                self.params_stat,
            )
            H_pairs += e_pairs_i
            H_intr += e_intr_i

        return 0.5 * float(H_pairs) + float(H_intr)

    def msd(self, positions: np.ndarray) -> float:
        disp = positions - self.initial_pos
        disp -= self.box_size * np.round(disp / self.box_size)
        return float(np.mean((disp ** 2).sum(axis=1)))

    def dump(
        self,
        step_idx: int,
        time: float,
        positions: np.ndarray,
        taus: np.ndarray,
        energy: float,
        rho_local: np.ndarray,
        lap_rho: np.ndarray,
        force_r_norm: np.ndarray,
        force_tau: np.ndarray,
    ) -> None:
        ds_step = self.h5file["step"]
        ds_time = self.h5file["time"]
        ds_E = self.h5file["energy"]
        ds_tau = self.h5file["tau"]
        ds_pos = self.h5file["pos"]
        ds_rho = self.h5file["rho_loc"]
        ds_lap = self.h5file["lap_loc"]
        ds_force_r = self.h5file["force_r_norm"]
        ds_force_tau = self.h5file["force_tau"]

        for ds, new_data in (
            (ds_step, np.asarray(step_idx, dtype=np.int64)),
            (ds_time, np.asarray(time, dtype=np.float64)),
            (ds_E, np.asarray(energy, dtype=np.float64)),
            (ds_tau, taus.astype(np.float32)),
            (ds_pos, positions.astype(np.float32)),
            (ds_rho, rho_local.astype(np.float32)),
            (ds_lap, lap_rho.astype(np.float32)),
            (ds_force_r, force_r_norm.astype(np.float32)),
            (ds_force_tau, force_tau.astype(np.float32)),
        ):
            ds.resize((ds.shape[0] + 1), axis=0)
            ds[-1] = new_data
