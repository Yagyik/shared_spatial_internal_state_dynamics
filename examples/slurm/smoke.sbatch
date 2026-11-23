#!/bin/bash
#SBATCH --job-name=scd-smoke
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=slurm-%j.out

set -euo pipefail
repo_root="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$repo_root"
python run_simulation.py --config examples/configs/smoke.json
