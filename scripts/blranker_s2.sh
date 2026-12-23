#!/usr/bin/env bash
# S2 uses the original physical S3 chunks, report vectors and E5 checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
case "${1:-}" in
    --help|-h)
        echo 'Usage: bash scripts/blranker_s2.sh [--predict] [--device N]'
        echo '       bash scripts/blranker_s2.sh --check|--check-index|--analysis|--check-results|--archive|--check-archives'
        exit 0 ;;
    --check) exec python -m hyrer.single.s2_queue --check ;;
    --check-index) exec python -m hyrer.single.s2_prefix ;;
    --check-results) exec python -m hyrer.single.s2_verify ;;
    --check-archives) exec python -c 'from hyrer.single.reproduce import check_s2; check_s2()' ;;
esac
mkdir -p artifacts/work/s2-supplement artifacts/logs
exec 9>artifacts/work/s2-supplement/run.lock
flock -n 9
case "${1:-}" in
    --archive) exec python -m hyrer.single.archive s2-supplement ;;
    --analysis) ;;
    --predict) shift; exec python -m hyrer.single.s2_queue "$@" ;;
    *) python -m hyrer.single.s2_queue "$@" ;;
esac
export CUDA_VISIBLE_DEVICES=''
if python -m hyrer.single.s2_results 2>&1 | tee -a artifacts/logs/s2-analysis.log; then
    echo 0 > artifacts/logs/s2-analysis.exit
else
    result=$?
    echo "$result" > artifacts/logs/s2-analysis.exit
    exit "$result"
fi
