#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ! -f "$root/HPC_BUNDLE_INVENTORY.csv" ]]; then
    printf 'Run the launch.sh at the root of the extracted HPC bundle.\n' >&2
    exit 2
fi
cd -- "$root"
python=${SA_STF_PYTHON:-python3}
out=work/results/research_2026/sa_stf_observation_interval_20261202

"$python" -B -u scripts/verify_migration_snapshot.py --root . --manifest HPC_BUNDLE_INVENTORY.csv
"$python" -B - <<'PY'
import einops, numpy, scipy, torch, torchvision, tqdm

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("The active platform Python environment must see the assigned GPU with BF16 support.")
gpu = torch.cuda.get_device_properties(0)
print(f"GPU {gpu.name}, {gpu.total_memory / 2**30:.2f} GiB; torch {torch.__version__}; torchvision {torchvision.__version__}")
PY
mkdir -p -- "$out"
nohup "$python" -B -u scripts/run_sa_stf_observation_interval.py supervise --out "$out" \
    </dev/null >>"$out/queue.log" 2>&1 &
printf 'Queue launcher PID %s\nStatus: %s/QUEUE_STATUS.json\nLog: %s/queue.log\n' "$!" "$out" "$out"
