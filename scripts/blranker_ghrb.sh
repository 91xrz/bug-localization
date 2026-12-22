#!/usr/bin/env bash
# Reuse only the frozen Java inputs and direct E5 predictions from the original run.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "${1:-}" in
    --check) exec python -m hyrer.single.ghrb_queue --check ;;
    --check-results) exec python -m hyrer.single.ghrb_verify ;;
    --check-archives) exec python -c 'from hyrer.single.reproduce import check_ghrb; check_ghrb()' ;;
esac
mkdir -p artifacts/work/ghrb-supplement artifacts/logs
exec 9>artifacts/work/ghrb-supplement/run.lock
flock -n 9
case "${1:-}" in
    --archive) exec python -m hyrer.single.archive ghrb-supplement ;;
    --analysis) ;;
    --predict) shift; exec python -m hyrer.single.ghrb_queue "$@" ;;
    *) python -m hyrer.single.ghrb_queue "$@" ;;
esac
export CUDA_VISIBLE_DEVICES=''
if python -m hyrer.single.ghrb_results 2>&1 | tee -a artifacts/logs/ghrb-analysis.log; then
    echo 0 > artifacts/logs/ghrb-analysis.exit
else
    result=$?
    echo "$result" > artifacts/logs/ghrb-analysis.exit
    exit "$result"
fi
