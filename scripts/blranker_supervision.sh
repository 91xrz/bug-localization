#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
while [[ ! -s artifacts/work/retrieval/S3/train/complete.json ]]; do
  if [[ -e artifacts/logs/s3.exit ]]; then echo 'Training candidates incomplete' >&2; exit 1; fi
  sleep 10
done
python -m hyrer.single.smoke
python scripts/train.py --single-experiment --prepare
