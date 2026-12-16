#!/usr/bin/env bash
# This pipeline only starts the single predeclared NoF run after validation.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
root=results/rghr/v1
log="$root/logs/confirmation-$(date +%s)"
mkdir "$log"
echo "$log"
py=.venv/bin/python
exp=scripts/experiments
analysis=scripts/analysis
until test -f "$root/rerank/controlled1/NoF/validation/audit.json"; do sleep 15; done
sha=$("$py" -B "$exp/rghr_confirm.py" freeze)
printf '%s\n' "$sha" > "$log/freeze.sha256"
echo "Frozen $sha"
lock=(--lock "$root/freeze.json" --lock-sha256 "$sha")
args=(--run confirm1 --method NoF --split test "${lock[@]}")
# Single local GPU for singleton query embeddings. Never claim an occupied device.
until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 4000 ]; do sleep 15; done
CUDA_VISIBLE_DEVICES=1 "$py" -uB "$exp/rghr_confirm.py" encode --lock-sha256 "$sha" >"$log/logic.log" 2>&1 &
encoder=$!
"$py" -uB "$exp/rghr_rerank.py" --split test "${lock[@]}" >"$log/frozen.log" 2>&1 &
baseline=$!
"$py" -uB "$exp/build_rghr_graph.py" test --workers 14 "${lock[@]}" >"$log/graph.log" 2>&1
wait "$encoder"
wait "$baseline"
"$py" -uB "$exp/build_rghr_graph.py" check-test --workers 10 "${lock[@]}" >"$log/check.log" 2>&1 &
checking=$!
"$py" -uB "$exp/rghr_prefetch.py" "${args[@]}" --workers 3 >"$log/prefetch.log" 2>&1 &
prefetch=$!
"$py" -uB "$exp/rghr_confirm.py" retrieve --lock-sha256 "$sha" --workers 6 >"$log/retrieve.log" 2>&1
wait "$checking"
wait "$prefetch"
echo "Retrieval and evidence complete"
# An exactly matching sealed batch may also have been supplied by an independent GPU worker.
"$py" -uB "$exp/rghr_dual.py" "${args[@]}" >"$log/rerank.log" 2>&1
"$py" -uB "$exp/rghr_rerank.py" "${args[@]}" --audit >"$log/audit.log" 2>&1
"$py" -uB "$exp/rghr_rerank.py" --split test "${lock[@]}" --audit >"$log/frozen-audit.log" 2>&1
"$py" -B "$analysis/evaluate_rghr.py" --run confirm1 --methods NoF --split test >"$log/retrieval_scores.log"
"$py" -B "$analysis/rghr_statistics.py" --run confirm1 --methods NoF --split test >"$log/stats.log"
echo "Confirmation complete"
