#!/usr/bin/env bash
# Extend the sealed SWE runs. One device is sufficient, a second runs the two seeds in parallel.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -x .venv/bin/python ]]; then export PATH="$PWD/.venv/bin:$PATH"; fi
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
usage() {
    echo 'bash scripts/blranker_rq3.sh [--devices GPU_FOR_WIDTH_AND_04 [GPU_FOR_03]]'
    echo 'bash scripts/blranker_rq3.sh --check|--cached|--width-results|--analysis|--check-results'
    echo 'bash scripts/blranker_rq3.sh --archive|--check-archives'
}
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --check) exec python -m hyrer.single.rq3_queue --check ;;
    --check-results) exec python -BS -m hyrer.single.rq3_verify ;;
    --check-archives) exec python -c 'from hyrer.single.reproduce import check_rq3; check_rq3()' ;;
    --cached|--width-results|--analysis|--archive) [[ $# == 1 ]] || { usage; exit 2; } ;;
    --devices)
        [[ ($# == 2 || $# == 3) && $2 =~ ^[0-9]+$ && ${3:-$2} =~ ^[0-9]+$ ]] || { usage; exit 2; } ;;
    '') ;;
    *) usage; exit 2 ;;
esac
mkdir -p artifacts/work/rq3-supplement artifacts/logs
exec 9>artifacts/work/rq3-supplement/run.lock
flock -n 9
run_stage() {
    local name=$1 result
    shift
    if "$@" 2>&1 | tee -a "artifacts/logs/rq3-$name.log"; then
        result=0
    else
        result=$?
    fi
    echo "$result" > "artifacts/logs/rq3-$name.exit"
    return "$result"
}
case "${1:-}" in
    --archive) exec python -m hyrer.single.archive rq3-supplement ;;
    --cached|--width-results|--analysis) ;;
    *)
        first=${2:-0}
        second=${3:-$first}
        if [[ "$first" == "$second" ]]; then
            run_stage lane1 python -m hyrer.single.rq3_queue --lane 1 --device "$first"
            run_stage lane0 python -m hyrer.single.rq3_queue --lane 0 --device "$second"
        else
            run_stage lane1 python -m hyrer.single.rq3_queue --lane 1 --device "$first" &
            lane1=$!
            run_stage lane0 python -m hyrer.single.rq3_queue --lane 0 --device "$second" &
            lane0=$!
            ok=0
            wait "$lane1" || ok=1
            wait "$lane0" || ok=1
            [[ $ok == 0 ]] || exit 1
        fi ;;
esac
export CUDA_VISIBLE_DEVICES=''
if [[ ${1:-} != --width-results ]]; then
    run_stage cached python -c 'from hyrer.single.rq3_cached import publish_cached; publish_cached(rebuild=True)'
fi
if [[ ${1:-} != --cached ]]; then
    run_stage width-results python -m hyrer.single.rq3_width_results
fi
if [[ ${1:-} != --cached && ${1:-} != --width-results ]]; then
    run_stage analysis python -m hyrer.single.rq3_results
fi
