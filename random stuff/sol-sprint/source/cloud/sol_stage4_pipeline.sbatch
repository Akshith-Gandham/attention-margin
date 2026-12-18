#!/bin/bash
#SBATCH --job-name=attn-launch-4a
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
# Submit with afterany on both pilot jobs. The CPU pilot is required.
set -euo pipefail
root=${1:?Pass the absolute sprint directory}
python="$root/env/bin/python"
batch="$root/repo/cloud/sol_research.sbatch"

device=$("$python" - "$root" <<'PY'
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
def benchmark(device):
    p = root / "runs" / f"pilot-{device}" / "E2-sst2-k64-SA2.pilot.json"
    result = json.loads(p.read_text())
    manifest = result["manifest"]
    if manifest["device"] != device or not manifest["config"]["pilot"]:
        raise ValueError(f"Unexpected pilot data: {p}")
    epochs, = result["metrics"]["grid"][0]["histories"]
    if not epochs or not all(math.isfinite(v) for v in epochs):
        raise ValueError(f"Nonfinite pilot data: {p}")
    return epochs, manifest["wall_seconds"]

cpu, cpu_seconds = benchmark("cpu")
try:
    gpu, gpu_seconds = benchmark("cuda")
except (OSError, ValueError, KeyError) as error:
    print(f"GPU pilot unavailable: {error}", file=sys.stderr)
    print("cpu")
else:
    comparable = len(cpu) == len(gpu) and max(abs(a-b) for a,b in zip(cpu, gpu)) <= 0.001
    print(f"cpu={cpu_seconds}s gpu={gpu_seconds}s comparable={comparable}", file=sys.stderr)
    print("cuda" if comparable and gpu_seconds < cpu_seconds else "cpu")
PY
)

# Guard against submitting the held-out pass twice for the same sprint directory.
mkdir "$root/stage4-submission"
record="$root/stage4-submission/jobs.txt"
printf 'device %s\n' "$device" | tee "$record"

resources=(-c 4 --mem=12G)
concurrent=8
if [[ "$device" == cuda ]]; then
    resources+=(-G a100:1)
    concurrent=4
fi

submit() {
    local name=$1
    shift
    local id
    id=$(sbatch --parsable --kill-on-invalid-dep=yes --output="$root/logs/%x-%A_%a.log" "$@")
    printf '%s %s\n' "$name" "$id" | tee -a "$record" >&2
    echo "$id"
}

dev=$(submit dev --job-name=attn-4a-dev --partition=public --array="0-23%$concurrent" \
    -t 08:00:00 "${resources[@]}" "$batch" "$root" dev "$device")
test=$(submit test --job-name=attn-4a-test --partition=public --dependency="afterok:$dev" \
    --array="0-23%$concurrent" -t 06:00:00 "${resources[@]}" "$batch" "$root" test "$device")
diagnostic=$(submit diagnostic --job-name=attn-4a-diag --partition=public --dependency="afterok:$dev" \
    --array="0-23%$concurrent" -t 04:00:00 "${resources[@]}" "$batch" "$root" diagnostic "$device")
submit score-test --job-name=attn-4a-score --dependency="afterok:$test" \
    -c 2 --mem=8G -t 00:30:00 "$batch" "$root" score-test >/dev/null
submit score-diagnostic --job-name=attn-4a-diag-score --dependency="afterok:$diagnostic" \
    -c 1 --mem=4G -t 00:20:00 "$batch" "$root" score-diagnostic >/dev/null
