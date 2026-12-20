#!/bin/bash
#SBATCH --job-name=attn-smoke
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --array=0-1%2
#SBATCH --output=attn-smoke-%A_%a.log

set -euo pipefail
output_root=${1:?Pass an absolute output directory outside the checkout}
rhos=(0.25 4)
rho=${rhos[${SLURM_ARRAY_TASK_ID:?Run this as a Slurm array}]}
output="$output_root/${SLURM_ARRAY_JOB_ID:?Missing Slurm array job ID}"

python -u scripts/03_sweep.py \
    --n 48 --T 24 --d 96 --rhos "$rho" --seeds 17 --lr 2 \
    --steps 1000 --workers 1 --out "$output/rho-$rho.json"
