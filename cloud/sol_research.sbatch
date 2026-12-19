#!/bin/bash
#SBATCH --partition=htc
#SBATCH --qos=public
set -euo pipefail

root=${1:?Pass Sol sprint directory}
phase=${2:?Pass pipeline phase}
device=${3:-cpu}
python="$root/env/bin/python"
task=${SLURM_ARRAY_TASK_ID:-0}
threads=${SLURM_CPUS_PER_TASK:-1}
cd "$root/repo"
mkdir -p "$root/runs/stage4" "$root/runs/select" "$root/runs/synthetic"
export HF_HOME="$root/hf"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

case "$phase" in
    fetch)
        "$python" -u scripts/27_fetch_stage2a.py --verify docs/STAGE2A_PROVENANCE.json
        ;;
    embed)
        encoders=(E1 E2 E0)
        "$python" -u scripts/28_embed_stage2a.py --encoder "${encoders[$task]}" --threads "$threads"
        ;;
    prep)
        "$python" -u scripts/34_prep_stage2a.py
        "$python" -m pip freeze > "$root/runs/dependencies.txt"
        ;;
    smoke)
        "$python" -u scripts/03_sweep.py --n 48 --T 24 --d 96 --rhos 0.25 4 \
            --seeds 17 --lr 2 --steps 1000 --workers "$threads" --out "$root/runs/sol-smoke.json"
        ;;
    synthetic)
        conditions=(local relational)
        "$python" -u scripts/45_stage4_synthetic.py --task "${conditions[task % 2]}" \
            --seed "$((task / 2))" --out "$root/runs/synthetic/task-$task.json"
        ;;
    select)
        encoders=(E1 E2 E0)
        datasets=(sst2 fpb tfn)
        enc=${encoders[task / 3]}
        ds=${datasets[task % 3]}
        "$python" -u scripts/33_stage2a_select.py --encoders "$enc" --datasets "$ds" \
            --workers "$threads" --out "$root/runs/select/$enc-$ds.json"
        ;;
    score-select)
        "$python" -u scripts/44_score_selectability.py --runs "$root/runs/select" --out "$root/runs/score-select.json"
        ;;
    pilot)
        "$python" -u scripts/42_stage4a.py dev --task 14 --pilot --device "$device" \
            --emb cache/stage2a/npy --threads "$threads" --out "$root/runs/pilot-$device"
        ;;
    dev|test|diagnostic)
        "$python" -u scripts/42_stage4a.py "$phase" --task "$task" --device "$device" \
            --emb cache/stage2a/npy --threads "$threads" --out "$root/runs/stage4"
        ;;
    score-test|score-diagnostic)
        "$python" -u scripts/43_score_stage4a.py "${phase#score-}" \
            --runs "$root/runs/stage4" --out "$root/runs/$phase.json"
        ;;
    *)
        echo "Unknown phase: $phase" >&2
        exit 2
        ;;
esac
