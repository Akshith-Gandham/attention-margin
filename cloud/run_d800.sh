#!/bin/bash
set -euo pipefail
cd "$HOME/am"
. .venv/bin/activate
export ATTN_GIT_SHA="$(cat GIT_SHA)" ATTN_GIT_DIRTY=0
mkdir -p results/phase_test
W="${WORKERS:-$(nproc)}"
for T in "$@"; do
  a=$(python -c "import json;print(json.load(open('results/phase_theory_a0.json'))['metrics']['$T']['alpha_c'])")
  A=$(python -c "print(' '.join(f'{$a*m:.5f}' for m in (0.9,0.95,0.98,1.0,1.02,1.05,1.1)))")
  python -u scripts/08_phase_l1.py --T "$T" --d 800 --alphas $A --reps 30 --seed0 1000 --workers "$W" --out "results/phase_test/a0_T${T}_d800.json"
done
