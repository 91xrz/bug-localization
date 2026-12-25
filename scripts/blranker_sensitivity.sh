#!/usr/bin/env bash
# Three-seed, development-only single-route E5 sensitivity study.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "${1:-}" in
  --check) exec python -B -m hyrer.single.sensitivity_train check ;;
  --status) exec python -BS -m hyrer.single.sensitivity_queue --status ;;
  --check-results) exec python -BS -m hyrer.single.sensitivity_verify ;;
  --devices) python -B -m hyrer.single.sensitivity_queue "$@" ;;
  --analysis) ;;
  *) echo "Usage: bash scripts/blranker_sensitivity.sh --check|--status|--devices 0 [1]|--analysis|--check-results"
     [[ ${1:-} == --help || ${1:-} == -h ]] && exit 0
     exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=''
python -B -m hyrer.single.sensitivity_report
exec python -BS -m hyrer.single.sensitivity_verify
