#!/usr/bin/env bash
# Supplement only. Do not rebuild the original tables, models, or candidates.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ "${1:-}" == --check ]]; then exec python -m hyrer.single.ghrb_queue --check; fi
mkdir -p artifacts/work/ghrb-supplement artifacts/logs
exec 9>artifacts/work/ghrb-supplement/run.lock
flock -n 9
python -m hyrer.single.ghrb_queue "$@"
