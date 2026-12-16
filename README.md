# Shared spatial--internal-state dynamics

Simulation code for particles evolving in physical space and along a continuous internal-state coordinate.

## Manuscript

Yagyik Goswami, *Collective spatial reorganization from arrest to peeling and migration through active dynamics in an internal-state coordinate*.

- [Manuscript (PDF)](manuscript/manuscript.pdf)
- [Supplementary Information (PDF)](manuscript/supplementary-information.pdf)

## Requirements

- Python 3.10 or newer
- NumPy, SciPy and h5py (installed by the command below)

## Run the smoke example

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python run_simulation.py --config examples/configs/smoke.json
python analysis/compute_observables.py \
  outputs/smoke/smoke_tau_response_seed42.h5 \
  --output outputs/smoke/observables.dat
```

## Run a batch

Copy `examples/configs/batch_template.json`, give every configuration a unique `run_name` and `seed`, and list the paths in a manifest. The supplied Slurm examples can then be adapted to the local cluster:

```sh
sbatch examples/slurm/smoke.sbatch
sbatch --array=1-N examples/slurm/batch_array.sbatch examples/configs/manifest.txt
```

## Files

- `src/shared_coordinate_dynamics/`: simulation engine, interactions, mobilities, noise, integration and HDF5 output.
- `run_simulation.py`: command-line driver for new and resumed runs.
- `analysis/metrics.py`: definitions of $J_{\rm eff}$, largest-component fraction and initial-rim internal-state SD.
- `analysis/compute_observables.py`: space-delimited trajectory summary for those observables.
- `examples/configs/`: smoke and batch configuration examples.
- `examples/slurm/`: generic single-run and array submission examples.
