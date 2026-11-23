"""Configuration loading and validation with portable path handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


REQUIRED_KEYS = {
    "schema_version",
    "run_name",
    "seed",
    "kBT",
    "N",
    "lattice_a",
    "box_size",
    "J0",
    "J2",
    "sigma_tau",
    "rc",
    "kernel_smoothing",
    "epsilon_rep",
    "epsilon_att",
    "kappa",
    "lambda",
    "Dr0",
    "Dtau0",
    "beta_r",
    "beta_tau",
    "rho_c",
    "density_dependent_r",
    "density_dependent_tau",
    "chi_noise",
    "chi_tau",
    "chi_r",
    "cross_noise",
    "force_r_star",
    "force_tau_star",
    "dt",
    "n_steps",
    "frame_stride",
    "output_directory",
}


def load_config(path: Path) -> Dict[str, Any]:
    path = Path(path).expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = sorted(REQUIRED_KEYS.difference(config))
    if missing:
        raise ValueError(f"configuration is missing keys: {', '.join(missing)}")
    if config["schema_version"] != 1:
        raise ValueError("only schema_version=1 is supported")
    if Path(str(config["run_name"])).name != str(config["run_name"]):
        raise ValueError("run_name must be a plain filename component")
    for key in ("N", "n_steps", "frame_stride"):
        if int(config[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    for key in ("kBT", "lattice_a", "box_size", "rc", "kernel_smoothing", "Dr0", "Dtau0", "dt"):
        if float(config[key]) <= 0.0:
            raise ValueError(f"{key} must be positive")
    if abs(float(config["chi_noise"])) > 1.0:
        raise ValueError("|chi_noise| must not exceed 1")
    return config


def resolve_output_directory(
    config_path: Path,
    config: Dict[str, Any],
    override: Path | None,
) -> Path:
    if override is not None:
        output = Path(override).expanduser()
    else:
        output = Path(str(config["output_directory"])).expanduser()
        if not output.is_absolute():
            output = Path(config_path).expanduser().resolve().parent / output
    return output.resolve()
