# 十文件对照的复核与运行

[结果表](README.md) · [CoSIL 与 Agentless 配置](../../configs/experiments/external_top10.json) · [LocAgent Java 配置](../../configs/experiments/locagent_ghrb.json) · [评测与核对](../../scripts/analysis/report_external_top10.py)

## 复核仓库中的表

在仓库根目录使用 Python 3.12 和 NumPy。以下命令读取汇总前的命中名次、输出长度和固定的逐报告对照。无需模型或显卡。

```bash
.venv/bin/python -B tests/test_external_top10.py
.venv/bin/python -B tests/test_locagent_ghrb_report.py
.venv/bin/python -B scripts/analysis/report_external_top10.py --check
```

[逐报告文件](cases.csv)按数据集、原清单一基位置、方法和种子给出全部修改文件数。SWE 的位置属于 2,294 条原始清单，GHRB 独立编号。每组的 `*_len` 是前十内实际输出长度，−1 是模型失败，0 是成功但没有文件。空白表示该对照不适用。`*_hits` 是按空格分隔的命中名次。逐例 AP@k 等于前 k 名中每次命中时精确率之和除以全部修改文件数。RR 在前 k 名未命中时为零。Topk 是至少一次命中的报告比例。Recall 是各报告命中文件比例的均值。

[本轮预测](rankings.jsonl)含 CoSIL 的初选和复核、Agentless 的两路前十、合并排名 `ranking`、续选排名 `continued`、命中证据、用量和原始预测摘要。离线复核会逐项检查顺序、覆盖、长度、命中位置、失败状态、逐例历史 AP 和汇总指标，并核对[文件摘要](checksums.json)。仅凭这些文件无法验证真实修改路径、模型回复和代码快照。使用原始材料的步骤见下文。

[LocAgent 的 Java 排名](locagent-ghrb.jsonl)另存两条轨迹的首次文件、补跑后文件、各次工具返回的候选、续选与最终排名，以及四组命中位置。`--check` 会独立合并两条轨迹，按原顺序重建工具追加，检查同一文件的命中判定、分母、调用预算、预测与索引摘要，重算[逐报告明细](locagent-ghrb.csv)、汇总和配对表。完整模型、上游版本、代码与依赖摘要在[运行清单](locagent-ghrb-manifest.json)。

## 重建已有排名

需要 [SWE 清单与标签源](../evaluation.md)、GHRB 格式化数据和快照、[历史补跑](../baseline-recovery/reproduction.md)的完整记录、[HyRER 冻结包](../frozen-abc/README.md)及两组 [E5 迁移记录](../e5-supplement/p2/README.md)。单路基线使用本机 BLRanker 的 `S3/{test,ghrb}/E5-20261203` 预测，运行清单摘要固定在[收集程序](../../scripts/analysis/collect_external_top10.py)。若使用其他存储位置，给收集程序传入 `--single` 指向对应的 S3 目录。

```bash
out=.runtime/external-top10-v1
.venv/bin/python -B scripts/analysis/collect_external_top10.py --output "$out"
```

程序按报告、项目、修复前提交和数据行匹配原始结果，重算原排名分数，校验补跑凭据，同时核对 Agentless 的原两路排名能复原各取前三的结果。收集的中间表包含标签，只供评测。推理程序独立从无标签清单和每例的 `inputs.json` 读取报告和候选文件，对照快照与内容哈希，完全不读取这张中间表。两步可以独立执行。

## LocAgent 在 Java 上的准备与推理

这批预测与 CoSIL、Agentless 独立生成。原始报告和快照需要仓库内 `results/ghrb_external/20261203_v1/selection.json`、`results/ghrb_java_adaptations/20261214_v1/agentless/cases/*/inputs.json` 和对应的 GHRB 修复前源码。`--prepare` 重读每个 Java 文件并校验摘要，只向推理阶段提供报告、源码、候选和身份信息。评分标签由独立导出步骤从 `datasets/ghrb_formatted` 读取。

已有权重和上游代码时可跳过以下准备。新环境需使用项目 Python 3.12、[固定的 llama.cpp 编译环境与量化程序](../../scripts/datasets/prepare_locagent_server.py)和 [Java 额外依赖](../../configs/environment/requirements-locagent-java.txt)中列出的基础版本。上游代码可检出到空目录，也可解包同一提交的归档。本机归档 SHA256 为 `059b1a9034a1f1c40c148f1fc6128464b1b82aa10ef4a92665b1d91cad72b365`，运行时还会校验用到的 14 份作者源码的合并摘要。本次 RapidFuzz 复用 `.runtime/genloc-deps` 中的同版本包。

```bash
set -e
py=.venv/bin/python
mkdir -p .runtime/locagent
git clone https://github.com/gersteinlab/LocAgent.git .runtime/locagent/upstream
git -C .runtime/locagent/upstream checkout --detach 4935b557326c154bad8e8dcf3747cc8d32d1f387
"$py" -m pip install --target .runtime/locagent/java-deps --no-deps -r configs/environment/requirements-locagent-java.txt
"$py" -B scripts/datasets/prepare_locagent_server.py
```

Java 解析从主环境加载 Tree-sitter 0.26.0。原 SWE 图的 Python 依赖需要单独的目录。以下命令在新目录准备并运行全部 134 条。原结果在 `.runtime/locagent-ghrb-v1`，仅复核时把 `java` 指向它，跳过准备和推理。`--replay` 会逐条重建图、工具回复、上下文、候选和模型请求，对照保存的响应，并验证最终文件与清单摘要。它不启动模型服务。

```bash
set -e
py=.venv/bin/python
java=.runtime/locagent-ghrb-reproduction
"$py" -B tests/test_locagent_ghrb.py
"$py" -B scripts/experiments/run_locagent_ghrb.py --prepare --output "$java"
"$py" -B scripts/experiments/run_locagent_ghrb.py --run --output "$java" --gpu 1 --port 18134 --wait-free
"$py" -B scripts/experiments/run_locagent_ghrb.py --replay --output "$java"
```

`--positions 1 36 82 123` 可用于局部试跑和重放。正式运行使用同一目录，去掉 `--positions` 后重新执行 `--run`，校验并复用已完成的请求。只有全部 134 条形成完整清单才可汇总。每条固定槽位、采样参数与随机种子。重新采样会受并发和硬件浮点差异影响，保存的请求重放可以避免这类差异。

另可执行 `.venv/bin/python -B scripts/analysis/audit_locagent_ghrb.py --output "$java"`，用原作者的消息转换器直接检查常规轨迹中模型返回的工具名、参数和结束消息。此步骤还需 [SWE 的独立依赖](../../configs/environment/requirements-locagent.txt)中的 LiteLLM 等消息处理组件。它不调度任何工具，也不执行模型文本。

## 重新生成 CoSIL、Agentless 并导出三种方法

使用本地冻结的 llama.cpp、两份 Q4_K_M 权重、两套上游提示和 Java 解析依赖。模型与二进制指纹见[运行程序](../../scripts/experiments/run_external_top10.py)及[原模型登记](../../src/bug_localization/recovery/inference.py)。以下示例把新输出写入独立目录。只重做已有推理的核验时，将 `out` 设为原目录并跳过两条推理命令。

```bash
set -e
out=.runtime/external-top10-reproduction
py=.venv/bin/python
"$py" -B scripts/experiments/run_external_top10.py --output "$out" --gpu 1 --wait-free
"$py" -B scripts/experiments/run_external_top10.py --output "$out" --gpu 1 --wait-free --complete-lists
"$py" -B scripts/analysis/collect_external_top10.py --output "$out"
"$py" -B scripts/analysis/report_external_top10.py --build-from "$out" --locagent "${java:-.runtime/locagent-ghrb-v1}" --output "$out/report"
"$py" -B scripts/analysis/report_external_top10.py --check --output "$out/report"
```

每组使用同一份 1,428 条清单，依次处理 SWE 测试和 GHRB。可用 `--method cosil` 或 `--method agentless` 单独执行。首轮实际运行使用 GPU 1、端口 18132 和 GPU 0、端口 18133。`--limit 4` 可在独立目录检查前四条输入，不能由此导出全量成绩。默认使用回环地址和端口 18132，`--wait-free` 等待指定卡没有其他计算进程。中断时保持运行配置和端口不变并重发命令，已完成的请求须通过输入、响应与文件名次复核才能复用。服务、输入、证据或文件系统异常中止运行。模型的上下文超限、空响应和输出截断记失败。导出新版总表还需要 GHRB 的 LocAgent 全量运行记录。

[续选](../../src/bug_localization/complete_top10.py)只处理去重并合并后仍然缺少文件的成功预测。它从同一修复前清单排除已经返回的路径，把剩余文件、报告、已有排名和 CoSIL 的初选导入关系交还给本方法的模型。Agentless 从未附加修复标签的历史检索凭据读取向量分支。剩余目录过长时逐页提名再合并，每次只接受剩余集合内的文件，同一轮重复文件只保留一次。至少新增一项，至多九次续选轮次，直到达到十个不同文件。完整排名和原来的失败均不发追加请求。新一轮开始前不读命中情况。

CoSIL 和 Agentless 推理使用贪心生成，seed 42，每槽 32,768 上下文，单次最多 1,024 个输出 token。CoSIL 用四槽，Agentless 用三槽，沿用原本机的普通 CUDA 注意力。每条报告有自己的消息，模型槽位可以复用相同的输入前缀。批次和浮点差异可能影响重新生成的结果。`--build-from` 会离线重构提示和候选，核对导入、目录分页和保存的响应，检查新旧候选一致，重新合并 Agentless 两路，对照仓库计分器重算六项指标。原运行的文件位置是 `.runtime/external-top10-v1`。

Excel 使用 XlsxWriter。本机依赖目录和生成命令如下，已安装该包时可省去 `PYTHONPATH`。

```bash
PYTHONPATH=.runtime/presentation-deps .venv/bin/python -B scripts/analysis/export_external_top10.py --folder "$out/report"
```

## 分组和统计

[逐报告等长对照](matched.csv)单列双方都给出非空排名的报告。每条的截断点取 10、外部方法长度和基线长度三者的最小值。双方都截到该位置再求均值。外部方法原来只有三个文件时，基线第四名以后的命中也不计。列 `baseline_MAP_excluded` 为同一子集上基线完整 MAP@10 与等长 MAP 的差值。该对照按外部方法和种子分组，配对报告数不同，不用于跨行排名。

| CSV 组别 | 解释 |
|---|---|
| `original` | 原预算，失败计零。GHRB 的 LocAgent 首次适配就请求十项，此处直接合并未补跑的双轨迹。 |
| `recovered` | 失败补跑后的版本。GHRB 的 LocAgent 只对未返回有效文件的轨迹补充收尾请求。没有补跑的方法保留原结果。 |
| `expanded` | CoSIL 和 Agentless 改用重新请求十项的结果。其余方法同 `recovered`。 |
| `distinct10` | 在 `expanded` 上对 CoSIL、Agentless 及 GHRB 的 LocAgent 短名单用各自模型续选，保留已有名次。 |
| `own10` | 保留 `recovered` 的所有名次，只在末尾按本方法候选顺序追加。CoSIL 和 Agentless 使用本轮新候选。Java LocAgent 先用工具中实际出现的文件，仍短时再追加模型续选。 |
| `native10` | 本地方法总表。CoSIL 和 Agentless 取 `distinct10`，其余方法取 `own10`。保留不足十项的真实排名。 |
| `equal10` | 十项混合对照。在 `native10` 上，仅对非空且不足十个的排名按 BM25 顺序追加。`used_bm25` 列给出实际使用补充检索的报告数，双种子取均值。 |
| `bm25_tail` | 保留 `recovered` 的所有名次，按相同报告的 BM25 顺序追加。这是混合方法的敏感性分析。 |
| `vote10_original`、`vote10` | 分别在原预算、失败补跑后只改变 Agentless 的合并深度，各取十项投票。 |
| `append_vote10` | 保留补跑后的 Agentless 顺序，追加旧两路重新投票得到的候选。 |

追加时按路径去重，最多十项。原失败或成功空列表均保持原样。平均长度和满十率的分母是全部报告。SWE 的 GenLoc 先对每条报告的两个种子等权取均值，表中失败数、空列表数和满十条数按 42、43 顺序分开。每个组别的 `old_retry_calls` 仅用于查阅同一方法曾经追加的调用数。`calls`、`prompt_tokens` 和 `completion_tokens` 在 `expanded` 记录首次推理，`distinct10` 记录首次推理和续选的总用量，`extra_calls` 为其中的续选调用数。其余组共享已有结果，不能把这些列解释为从头运行所需的总成本。

GHRB 的 LocAgent 单独记录 `original` 双轨迹首次用量。`recovered` 和 `expanded` 均含首次与失败补跑，`distinct10` 再含模型续选。三者为累计值。该方法首次在 Java 上运行，`old_retry_calls` 为零。逐条用量、可达标签数和实际追加来源见 [Java 明细](locagent-ghrb.csv)。

配对分析按报告对齐，取左项 AP@10 减右项。使用[现有检验](../../src/bug_localization/paired_statistics.py)按项目分层抽样估算逐项 95% 置信区间，双侧配对随机化检验与自助法各 20,000 次，种子 20261218。每个数据集、每套基线、每个组别分别对七项外部比较做 Holm 校正，含 BM25。`depth_change` 保留原 CoSIL 和 Agentless 的四项深度变化，按数据集各成一族。新增 `locagent_depth` 把 Java 两种追加方式与同一份双轨迹补跑结果比较，两项单独校正。多组均为事后分析，冻结主表和原检验保留。
