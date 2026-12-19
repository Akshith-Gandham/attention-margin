#!/bin/bash
# Run on Sol from any directory. Keep test submissions explicit after dev review.
set -euo pipefail
root=${1:?Pass absolute sprint directory}
bootstrap=${2:?Pass the environment bootstrap Slurm job ID}
mkdir -p "$root/logs"
batch="$root/repo/cloud/sol_research.sbatch"

submit() {
    sbatch --parsable --kill-on-invalid-dep=yes --output="$root/logs/%x-%A_%a.log" "$@"
}

smoke=$(submit --job-name=attn-smoke --dependency="afterok:$bootstrap" -c 2 --mem=4G -t 00:10:00 "$batch" "$root" smoke)
synthetic=$(submit --job-name=attn-synthetic --dependency="afterok:$bootstrap" --array=0-5%6 -c 1 --mem=4G -t 00:50:00 "$batch" "$root" synthetic)
fetch=$(submit --job-name=attn-fetch --dependency="afterok:$bootstrap" -c 2 --mem=6G -t 01:00:00 "$batch" "$root" fetch)
embed=$(submit --job-name=attn-embed --dependency="afterok:$fetch" --array=0-2%3 -c 8 --mem=16G -t 02:00:00 "$batch" "$root" embed)
prep=$(submit --job-name=attn-prep --dependency="afterok:$embed" -c 2 --mem=16G -t 00:30:00 "$batch" "$root" prep)
select=$(submit --partition=highmem --job-name=attn-select --dependency="afterok:$prep" --array=0-8%3 -c 32 --mem=128G -t 1-00:00:00 "$batch" "$root" select)
score=$(submit --job-name=attn-score-s --dependency="afterok:$select" -c 1 --mem=4G -t 00:15:00 "$batch" "$root" score-select)
cpu=$(submit --job-name=attn-pilot-cpu --dependency="afterok:$prep" -c 4 --mem=12G -t 00:30:00 "$batch" "$root" pilot cpu)
gpu=$(submit --job-name=attn-pilot-gpu --dependency="afterok:$prep" -c 4 --mem=12G -G a100:1 -t 00:30:00 "$batch" "$root" pilot cuda)

for phase in smoke synthetic fetch embed prep select score cpu gpu; do
    printf '%s %s\n' "$phase" "${!phase}"
done
