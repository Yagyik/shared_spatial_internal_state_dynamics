"""Simulation setup and execution for the coupled-coordinate model."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .interactions import ParamsStat
from .diagnostics import Diagnostics, create_h5
from .integrator import (
    ParamsDyn,
    State,
    compute_snapshot_fields,
    step,
)
from .provenance import (
    code_fingerprint,
    runtime_environment,
    sha256_file,
    utc_now,
    write_json_atomic,
)


def hex_lattice(a: float, box_size: float, N_target: int) -> np.ndarray:
    Ny = int(np.ceil(box_size / (np.sqrt(3.0) * a)))
    Nx = int(np.ceil(box_size / a))
    half = 0.5 * box_size
    points = []
    for row in range(-Ny, Ny + 1):
        y = row * np.sqrt(3.0) * a / 2.0
        if abs(y) > half:
            continue
        offset = 0.0 if row % 2 == 0 else 0.5 * a
        for column in range(-Nx, Nx + 1):
            x = column * a + offset
            if abs(x) <= half:
                points.append((x, y))
    positions = np.asarray(points, dtype=np.float32)
    if positions.shape[0] < N_target:
        raise ValueError(
            f"N={N_target} exceeds {positions.shape[0]} available lattice sites"
        )
    order = np.argsort(np.sum(positions**2, axis=1))[:N_target]
    return positions[order]


def neighbour_lists(
    positions: np.ndarray,
    rc: float,
    box_size: float,
    kernel_smoothing: float,
) -> List[np.ndarray]:
    if kernel_smoothing <= 0.0:
        raise ValueError("kernel_smoothing must be positive")
    shifted = positions - np.min(positions, axis=0)
    tree = cKDTree(shifted, boxsize=box_size)
    resolved_cutoff = rc + 6.0 * kernel_smoothing
    pairs = tree.query_pairs(resolved_cutoff, output_type="set")
    neighbors: List[list[int]] = [[] for _ in range(positions.shape[0])]
    for i, j in pairs:
        neighbors[i].append(j)
        neighbors[j].append(i)
    return [np.asarray(row, dtype=int) for row in neighbors]


def _parameters(config: Dict[str, Any]) -> tuple[ParamsStat, ParamsDyn]:
    pstat = ParamsStat(
        J0=float(config["J0"]),
        J2=float(config["J2"]),
        epsilon_att=float(config["epsilon_att"]),
        epsilon_rep=float(config["epsilon_rep"]),
        alpha_rep=float(config.get("alpha_rep", 2.5)),
        sigma_tau=float(config["sigma_tau"]),
        rc=float(config["rc"]),
        w=float(config["kernel_smoothing"]),
        kappa=float(config["kappa"]),
        lam=float(config["lambda"]),
        a=float(config["lattice_a"]),
    )
    kBT = float(config["kBT"])
    pdyn = ParamsDyn(
        gamma_r0=kBT / float(config["Dr0"]),
        gamma_tau0=kBT / float(config["Dtau0"]),
        beta_r=float(config["beta_r"]),
        beta_tau=float(config["beta_tau"]),
        rho_c=float(config["rho_c"]),
        chi_noise=float(config["chi_noise"]),
        chi_tau=float(config["chi_tau"]),
        chi_r=float(config["chi_r"]),
        dt=float(config["dt"]),
        kBT=kBT,
        force_r_star=float(config["force_r_star"]),
        force_tau_star=float(config["force_tau_star"]),
        cross_noise=bool(config["cross_noise"]),
        density_dependent_r=bool(config["density_dependent_r"]),
        density_dependent_tau=bool(config["density_dependent_tau"]),
        active_signal_mode=str(config.get("active_signal_mode", "measured")),
    )
    pdyn.validate()
    return pstat, pdyn


def _write_checkpoint(
    h5: Any,
    rng: np.random.Generator,
    active_signal_rng: np.random.Generator | None,
    step_index: int,
    physical_time: float,
) -> None:
    """Persist the state needed for an exact stochastic continuation."""
    h5.attrs["checkpoint_step"] = int(step_index)
    h5.attrs["checkpoint_time"] = float(physical_time)
    h5.attrs["rng_state_json"] = json.dumps(rng.bit_generator.state, sort_keys=True)
    if active_signal_rng is not None:
        h5.attrs["active_signal_rng_state_json"] = json.dumps(
            active_signal_rng.bit_generator.state,
            sort_keys=True,
        )


def _active_signal_rng(config: Dict[str, Any]) -> np.random.Generator | None:
    """Return an independent RNG for instantaneous signal permutations."""
    if str(config.get("active_signal_mode", "measured")) != "shuffled":
        return None
    if "active_signal_seed" not in config:
        raise ValueError(
            "active_signal_mode='shuffled' requires active_signal_seed"
        )
    return np.random.default_rng(int(config["active_signal_seed"]))


def _record_frame(
    h5: h5py.File,
    diagnostics: Diagnostics,
    state: State,
    pstat: ParamsStat,
    pdyn: ParamsDyn,
    neighbors: List[np.ndarray],
    box_size: float,
    rng: np.random.Generator,
    active_signal_rng: np.random.Generator | None,
    step_index: int,
) -> None:
    """Append one diagnostic frame and its exact continuation checkpoint."""
    physical_time = step_index * pdyn.dt
    fields = compute_snapshot_fields(state, pstat, pdyn, neighbors, box_size)
    energy = diagnostics.compute_energy(
        state.positions,
        state.taus,
        neighbors,
    )
    diagnostics.dump(
        step_index,
        physical_time,
        state.positions,
        state.taus,
        energy,
        fields["rho_loc"],
        fields["lap_loc"],
        fields["force_r_norm"],
        fields["force_tau"],
    )
    _write_checkpoint(
        h5,
        rng,
        active_signal_rng,
        step_index,
        physical_time,
    )
    h5.flush()


def _advance_state(
    h5: h5py.File,
    diagnostics: Diagnostics,
    state: State,
    pstat: ParamsStat,
    pdyn: ParamsDyn,
    box_size: float,
    rng: np.random.Generator,
    active_signal_rng: np.random.Generator | None,
    start_step: int,
    target_step: int,
    frame_stride: int,
    record_start: bool,
    progress_prefix: str,
) -> None:
    """Advance a state and record frames on the common simulation schedule."""
    if target_step < start_step:
        raise ValueError("target_step must not precede start_step")
    advance_count = target_step - start_step
    progress_interval = max(1, advance_count // 10)
    current_step = start_step

    while True:
        neighbors = neighbour_lists(
            state.positions,
            pstat.rc,
            box_size,
            pstat.w,
        )
        should_record = (
            (record_start or current_step > start_step)
            and (
                current_step % frame_stride == 0
                or current_step == target_step
            )
        )
        if should_record:
            _record_frame(
                h5,
                diagnostics,
                state,
                pstat,
                pdyn,
                neighbors,
                box_size,
                rng,
                active_signal_rng,
                current_step,
            )
        if current_step == target_step:
            return

        step(
            state,
            pstat,
            pdyn,
            neighbors,
            box_size,
            rng,
            active_signal_rng,
        )
        current_step += 1
        completed_steps = current_step - start_step
        if completed_steps == 1 or completed_steps % progress_interval == 0:
            print(
                f"{progress_prefix} {current_step}/{target_step}",
                flush=True,
            )


def run(
    config: Dict[str, Any],
    config_path: Path,
    output_directory: Path,
) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    run_name = str(config["run_name"])
    trajectory_path = output_directory / f"{run_name}.h5"
    metadata_path = output_directory / f"{run_name}.metadata.json"
    if trajectory_path.exists() or metadata_path.exists():
        raise FileExistsError(f"refusing to overwrite existing output for {run_name}")

    package_directory = Path(__file__).resolve().parent
    source_paths = list(package_directory.glob("*.py"))
    started = utc_now()
    metadata: Dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "run_name": run_name,
        "started_utc": started,
        "config_source": str(Path(config_path).resolve()),
        "resolved_config": config,
        "resolved_neighbor_cutoff": float(config["rc"]) + 6.0 * float(config["kernel_smoothing"]),
        "environment": runtime_environment(),
        "source_sha256": code_fingerprint(source_paths, package_directory),
    }
    write_json_atomic(metadata_path, metadata)

    rng = np.random.default_rng(int(config["seed"]))
    active_signal_rng = _active_signal_rng(config)
    pstat, pdyn = _parameters(config)
    box_size = float(config["box_size"])
    positions = hex_lattice(
        float(config["lattice_a"]), box_size, int(config["N"])
    )
    taus = np.full(int(config["N"]), float(config.get("initial_tau", 0.0)), dtype=np.float32)
    state = State(positions, taus)
    started_clock = time.perf_counter()
    h5 = None

    try:
        h5 = create_h5(str(trajectory_path), int(config["N"]))
        h5.attrs["schema_version"] = 1
        h5.attrs["model"] = "coupled-spatial-internal-state"
        h5.attrs["stochastic_convention"] = "Ito"
        h5.attrs["config_json"] = json.dumps(config, sort_keys=True)
        h5.attrs["started_utc"] = started
        diagnostics = Diagnostics(pstat, box_size, h5, positions.copy())

        n_steps = int(config["n_steps"])
        _advance_state(
            h5,
            diagnostics,
            state,
            pstat,
            pdyn,
            box_size,
            rng,
            active_signal_rng,
            start_step=0,
            target_step=n_steps,
            frame_stride=int(config["frame_stride"]),
            record_start=True,
            progress_prefix="step",
        )

        elapsed = time.perf_counter() - started_clock
        h5.attrs["completed_utc"] = utc_now()
        h5.attrs["elapsed_seconds"] = elapsed
        h5.close()
        h5 = None
        metadata.update(
            {
                "status": "complete",
                "completed_utc": utc_now(),
                "elapsed_seconds": elapsed,
                "trajectory": trajectory_path.name,
                "trajectory_bytes": trajectory_path.stat().st_size,
                "trajectory_sha256": sha256_file(trajectory_path),
            }
        )
        write_json_atomic(metadata_path, metadata)
        print(f"completed {trajectory_path} in {elapsed:.2f} s", flush=True)
        return trajectory_path
    except BaseException as error:
        if h5 is not None:
            h5.close()
        metadata.update(
            {
                "status": "failed",
                "failed_utc": utc_now(),
                "elapsed_seconds": time.perf_counter() - started_clock,
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        write_json_atomic(metadata_path, metadata)
        raise


def resume(
    config: Dict[str, Any],
    config_path: Path,
    trajectory_path: Path,
    additional_steps: int,
) -> Path:
    """Append an exact continuation to a completed checkpointed trajectory.

    The stored particle state and random-generator state refer to the same
    saved global step.  Continuing from them is therefore equivalent to an
    uninterrupted run, apart from roundoff associated with the float32 state
    already used by the simulation itself.
    """
    trajectory_path = Path(trajectory_path).expanduser().resolve()
    if additional_steps <= 0:
        raise ValueError("additional_steps must be positive")
    if not trajectory_path.is_file():
        raise FileNotFoundError(trajectory_path)
    metadata_path = trajectory_path.with_name(
        trajectory_path.name.removesuffix(".h5") + ".metadata.json"
    )

    package_directory = Path(__file__).resolve().parent
    source_paths = list(package_directory.glob("*.py"))
    started = utc_now()
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = {"schema_version": 1, "run_name": str(config["run_name"])}
    history = list(metadata.get("continuation_history", []))
    metadata.update(
        {
            "status": "continuing",
            "continuation_started_utc": started,
            "config_source": str(Path(config_path).resolve()),
            "environment": runtime_environment(),
            "source_sha256": code_fingerprint(source_paths, package_directory),
        }
    )
    write_json_atomic(metadata_path, metadata)

    pstat, pdyn = _parameters(config)
    box_size = float(config["box_size"])
    started_clock = time.perf_counter()
    h5 = None
    try:
        h5 = h5py.File(trajectory_path, "r+")
        required_attrs = {"config_json", "checkpoint_step", "rng_state_json"}
        if pdyn.active_signal_mode == "shuffled":
            required_attrs.add("active_signal_rng_state_json")
        missing = sorted(required_attrs.difference(h5.attrs.keys()))
        if missing:
            raise ValueError(
                "trajectory is not restartable; missing attributes: "
                + ", ".join(missing)
            )
        stored_config = json.loads(h5.attrs["config_json"])
        comparison_keys = set(config).intersection(stored_config)
        comparison_keys.difference_update({"n_steps", "output_directory"})
        mismatches = sorted(
            key for key in comparison_keys if config[key] != stored_config[key]
        )
        if mismatches:
            raise ValueError(
                "continuation configuration differs from trajectory for: "
                + ", ".join(mismatches)
            )
        if int(h5["pos"].shape[1]) != int(config["N"]):
            raise ValueError("particle count differs from stored trajectory")

        start_step = int(h5.attrs["checkpoint_step"])
        if int(h5["step"][-1]) != start_step:
            raise ValueError("last saved frame and checkpoint step disagree")
        start_time = float(h5["time"][-1])
        expected_time = start_step * pdyn.dt
        if not np.isclose(start_time, expected_time, rtol=0.0, atol=1.0e-10):
            raise ValueError("checkpoint time is inconsistent with dt")

        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(h5.attrs["rng_state_json"])
        active_signal_rng = _active_signal_rng(config)
        if active_signal_rng is not None:
            active_signal_rng.bit_generator.state = json.loads(
                h5.attrs["active_signal_rng_state_json"]
            )
        state = State(h5["pos"][-1].copy(), h5["tau"][-1].copy())
        diagnostics = Diagnostics(pstat, box_size, h5, h5["pos"][0].copy())
        target_step = start_step + int(additional_steps)
        h5.attrs["continuation_started_utc"] = started
        h5.attrs["continuation_start_step"] = start_step
        h5.attrs["continuation_target_step"] = target_step
        _advance_state(
            h5,
            diagnostics,
            state,
            pstat,
            pdyn,
            box_size,
            rng,
            active_signal_rng,
            start_step=start_step,
            target_step=target_step,
            frame_stride=int(config["frame_stride"]),
            record_start=False,
            progress_prefix="continuation step",
        )

        elapsed = time.perf_counter() - started_clock
        completed = utc_now()
        final_config = dict(stored_config)
        final_config["n_steps"] = target_step
        h5.attrs["config_json"] = json.dumps(final_config, sort_keys=True)
        h5.attrs["completed_utc"] = completed
        h5.attrs["elapsed_seconds_last_continuation"] = elapsed
        h5.flush()
        h5.close()
        h5 = None

        history.append(
            {
                "started_utc": started,
                "completed_utc": completed,
                "start_step": start_step,
                "target_step": target_step,
                "additional_steps": int(additional_steps),
                "elapsed_seconds": elapsed,
            }
        )
        metadata.update(
            {
                "status": "complete",
                "completed_utc": completed,
                "elapsed_seconds_last_continuation": elapsed,
                "resolved_config": final_config,
                "continuation_history": history,
                "trajectory": trajectory_path.name,
                "trajectory_bytes": trajectory_path.stat().st_size,
                "trajectory_sha256": sha256_file(trajectory_path),
            }
        )
        write_json_atomic(metadata_path, metadata)
        print(
            f"continued {trajectory_path} to step {target_step} in {elapsed:.2f} s",
            flush=True,
        )
        return trajectory_path
    except BaseException as error:
        if h5 is not None:
            h5.close()
        metadata.update(
            {
                "status": "continuation_failed",
                "failed_utc": utc_now(),
                "elapsed_seconds_last_continuation": time.perf_counter()
                - started_clock,
                "error_type": type(error).__name__,
                "error": str(error),
                "continuation_history": history,
            }
        )
        write_json_atomic(metadata_path, metadata)
        raise
