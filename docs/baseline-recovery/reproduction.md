# 失败样本的复现与复核

[结果与解释](README.md) · [逐条修正](corrections.jsonl) · [运行程序](../../scripts/experiments/recover_baselines.py) · [逐例核验](../../scripts/analysis/verify_baseline_recovery.py) · [汇总和离线复算](../../scripts/analysis/report_baseline_recovery.py)

## 只用仓库内的表格复算

在仓库根目录使用 Python 3.12 和 NumPy 运行以下命令。这一步无需下载模型、数据集或推理日志。

```bash
.venv/bin/python -B scripts/analysis/report_baseline_recovery.py --check
```

程序对齐原 [SWE 逐条 AP](../e5-supplement/p0/test-cases.csv)、[LocAgent 逐条指标](../locagent/test-cases.csv)和 [GHRB 逐条 AP](../e5-supplement/p2/ghrb-cases.csv)，按方法检查原失败集合的身份、数量和顺序。每个补跑记录保留实际文件排名、命中的名次和全部修复文件数。若命中名次为 `r₁, …, rₘ`，修复文件数为 `G`，则 AP@10 为 `Σ(i / rᵢ) / G`。零命中得零分。只取前十个唯一文件，短排名不补位。

初始失败贡献为零。全量新均值等于原均值加上补跑得分总和除以原报告数。程序同时从合并后的逐条 AP 复算 MAP，并在导出时核对六项指标与完整预测重评的差异不超过 `1e-12`。最后检查配对统计、各份表格和 SHA-256。这里使用已记录的命中名次。要独立验证名次与真实修改文件的关系，需使用下一节的原始数据。

## 在原实验环境重放

需要 [原实验目录清单](../../src/bug_localization/recovery/common.py)中七个运行的逐例证据、修复前源码、原报告和标签、RRL 工作区及 Lucene 索引、Agentless 向量库和已固定版本的作者仓库。使用原项目的 `.venv`、`.runtime` 依赖、已下载的量化模型和本地 llama.cpp。程序校验模型与服务程序的 SHA-256，只在本机回环地址启动服务。SWE 只取冻结测试集 1,294 条，GHRB 取完整 134 条。

若已有本机推理记录，直接跳到“核验与导出”。重新生成时使用新目录，按下列顺序串行运行可节约显存。示例沿用原实验的 GPU 1，向量库标识包括设备编号、组批大小和软件版本。恢复同一任务时请保持服务端口、实现和模型配置一致。

```bash
set -e
export PYTHONPATH=src
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LITELLM_LOCAL_MODEL_COST_MAP=True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=.runtime/baseline-recovery-replay
py=.venv/bin/python
runner=scripts/experiments/recover_baselines.py
port=18106

"$py" -B -m bug_localization.recovery.chunks --output "$out" --workers 8
"$py" -B -m bug_localization.recovery.vectors --output "$out"

for job in swe-locagent swe-rrl ghrb-rrl swe-cosil ghrb-cosil; do
    "$py" -B "$runner" "$job" --output "$out" --gpu 1 --port "$port"
    port=$((port + 1))
done

for job in ghrb-agentless swe-agentless; do
    "$py" -B "$runner" "$job" --output "$out" --gpu 1 --port "$port" --stage generate
    "$py" -B "$runner" "$job" --output "$out" --gpu 1 --stage retrieve
    port=$((port + 1))
done
```

`--limit 1` 可在独立目录试跑首条原失败样本。一个方法每次只允许一个写入进程。中断后重发相同命令，已有请求只有在请求内容相等、响应校验值一致时才会复用。完整的 `prediction.json` 是该条终态。输出超限、空结果等明确的模型失败仍计零。缺文件、连接错误和证据不一致会中止，不能按已完成计入。重新推理可能受后端浮点运算及采样影响，原始凭据和随仓库提交的排名可用于核查本次实际结果。

## 核验与导出

下文默认检查本机实际运行目录 `.runtime/baseline-recovery-v1`。若使用上节的新运行，请将 `out` 改为 `.runtime/baseline-recovery-replay`。评测阶段才加载修改文件标签。`--original-only` 可在补跑前单独核对各方法旧分数。

```bash
set -e
export PYTHONPATH=src
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false LITELLM_LOCAL_MODEL_COST_MAP=True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=.runtime/baseline-recovery-v1
py=.venv/bin/python
verify=scripts/analysis/verify_baseline_recovery.py
for job in swe-agentless ghrb-agentless; do
    "$py" -B "$verify" --input "$out" --job "$job" --chunks-only
done
for job in swe-locagent swe-rrl swe-agentless swe-cosil ghrb-agentless ghrb-cosil ghrb-rrl; do
    "$py" -B "$verify" --input "$out" --job "$job"
done
"$py" -B scripts/analysis/report_baseline_recovery.py --build-from "$out" --output "$out/replay"
```

`--chunks-only` 对每个不同的文件路径和内容哈希组合单独解析，逐项对照批量缓存的文本、顺序和代码块标识。后续核验校验该缓存和构建清单的摘要。其余核对包括 LocAgent 两条轨迹与融合次序、RRL 查询和 BM25 结果、CoSIL 每页输入与导入关系、Agentless 两路证据和完整余弦排序。所有方法均检查原成功排名、新排名、报告身份、候选范围和评测分母。

`assessment/<job>.json` 包含每条原成功与补跑后的合并预测、原状态、新状态和六项分数。`<job>/cases/<position>/` 保存新增请求、响应、预测与校验值。SWE 的 `position` 是 2,294 条原清单中的一基位置，`dataset_row` 为零基数据行号。两个数据集的编号独立。原始推理内容、源码、向量和模型留在本地。
