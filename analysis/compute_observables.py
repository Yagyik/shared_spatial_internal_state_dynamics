#!/usr/bin/env python3
"""Compute J_eff, largest-component fraction and initial-rim tau SD."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import (  # noqa: E402
    effective_pair_coupling,
    initial_rim_mask,
    initial_rim_tau_sd,
    largest_cluster_fraction,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-time", type=float)
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--link-distance", type=float, default=1.5)
    args = parser.parse_args()

    with h5py.File(args.trajectory, "r") as handle:
        config = json.loads(handle.attrs["config_json"])
        time = np.asarray(handle["time"])
        selected = np.ones(time.size, dtype=bool)
        if args.start_time is not None:
            selected &= time >= args.start_time
        if args.end_time is not None:
            selected &= time <= args.end_time
        frame_indices = np.flatnonzero(selected)
        if frame_indices.size == 0:
            raise ValueError("the requested time window contains no stored frames")

        initial_positions = np.asarray(handle["pos"][0], dtype=float)
        rim = initial_rim_mask(initial_positions, float(config["box_size"]))
        rows = []
        for frame in frame_indices:
            positions = np.asarray(handle["pos"][frame], dtype=float)
            taus = np.asarray(handle["tau"][frame], dtype=float)
            rows.append(
                (
                    int(handle["step"][frame]),
                    float(time[frame]),
                    largest_cluster_fraction(
                        positions, float(config["box_size"]), args.link_distance
                    ),
                    initial_rim_tau_sd(taus, rim),
                    effective_pair_coupling(
                        positions,
                        taus,
                        float(config["box_size"]),
                        float(config["rc"]),
                        float(config["J0"]),
                        float(config["J2"]),
                        float(config["sigma_tau"]),
                        float(config["lattice_a"]),
                        float(config["kappa"]),
                    ),
                )
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output,
        np.asarray(rows),
        header="step time largest_component_fraction initial_rim_tau_sd J_eff",
        comments="# ",
        fmt=["%d", "%.10g", "%.10g", "%.10g", "%.10g"],
    )


if __name__ == "__main__":
    main()
