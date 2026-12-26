#!/usr/bin/env bash
# The independent third-seed test replication. Never write to the two-seed archive.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "${1:-}" in
  --train|--test)
    [[ $# -ge 3 && "$3" =~ ^[0-9]+$ ]] || exit 2
    log=artifacts/blranker-objectives/logs
    mkdir -p "$log"
    if [[ $1 == --test ]]; then
      [[ $2 =~ ^E[135]$ ]] || exit 2
      python -B -m hyrer.single.objectives_eval "${@:2}" 2>&1 | tee -a "$log/eval-$2.log"
    else
      [[ $# == 3 && $2 =~ ^E[13]$ ]] || exit 2
      CUDA_VISIBLE_DEVICES="$3" python -B -m hyrer.single.objectives_train "$2" 2>&1 | tee -a "$log/train-$2.log"
    fi ;;
  --analysis) exec python -B -m hyrer.single.objectives_report ;;
  --status) exec python -BS -m hyrer.single.objectives_plan ;;
  --check-results) exec python -BS -m hyrer.single.objectives_verify ;;
  --statistics) exec python -B -m hyrer.single.objectives_verify --statistics ;;
  *) echo "Usage: bash scripts/blranker_objectives.sh --train E1|E3 GPU / --test E1|E3|E5 GPU [GPU...] / --status / --analysis / --check-results / --statistics"
     [[ ${1:-} == --help || ${1:-} == -h ]] && exit 0
     exit 2 ;;
esac
