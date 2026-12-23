#!/usr/bin/env bash
# Run a single index pass. Every pass is safe to resume from a committed shard.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mode=${1:?S3, S0, S1 or S2}
shift
for split in "$@"; do
  while [[ ! -s artifacts/work/chunks/$split.json ]]; do
    if [[ -e artifacts/logs/chunks.exit ]]; then
      echo "No complete chunk inventory for $split"
      exit 1
    fi
    sleep 10
  done
  python -m hyrer.single.vectors "$mode" "$split"
  python -m hyrer.single.retrieve "$mode" "$split"
done
