#!/bin/bash
#SBATCH --job-name=scd-batch
#SBATCH --time=23:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --array=1-1
#SBATCH --output=slurm-%A_%a.out

set -euo pipefail
repo_root="${SLURM_SUBMIT_DIR:-$PWD}"
manifest="${1:-examples/configs/manifest.txt}"
config="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$manifest")"
test -n "$config"
cd "$repo_root"
python run_simulation.py --config "$config"
