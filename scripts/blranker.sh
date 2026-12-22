#!/usr/bin/env bash
# Offline, receipt-aware single-route experiments. See docs/blranker-reproduction.md.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ "${1:-}" == --check-results ]]; then exec python -m hyrer.single.public; fi
if [[ "${1:-}" == --check-archives ]]; then exec python -m hyrer.single.reproduce; fi
if [[ "${1:-}" == --status ]]; then
  python -m hyrer.single.status
  sed -n '/^<!-- run-table -->/,/^<!-- run-table-end -->/p' EXPERIMENT_STATUS.md
  exit 0
fi
exec python -m hyrer.single.workflow "$@"
