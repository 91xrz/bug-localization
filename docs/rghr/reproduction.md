# RGHR 运行、恢复与资源说明

全部命令从项目根目录运行。依赖当前服务器上的预先准备资产。根目录的 results、cache、models、repos 是数据盘入口，Git 只保留脚本、配置、测试和研究文档。确认运行的 SHA256 为 `91f31aabd9df9f741d6479c691c430be20abcf58e14017faefcf940c20c3539d`，可与 [freeze.json](../../results/rghr/v1/freeze.json) 比对。此值固定方法、确认清单和主评分代码，不包含启动脚本及报告排版。

## 核验与清单

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
exp=scripts/experiments
ana=scripts/analysis
run=results/rghr/v1
"$py" -B scripts/retrieval/run_current_baseline.py --check-only
"$py" -B "$exp/run_current_reranking.py" --legacy --check-only
"$py" -B "$exp/rghr_prepare.py"
PYTHONPATH=src "$py" -B -m unittest discover -s tests -p 'test_rghr*.py'
```

读取冻结训练与开发清单，与旧召回逐条核对同一报告、仓库、修复前版本和位置。抽样种子 20261215。按项目比例向下取整、每项目至少一条，余量按距离配额的差距依次分配。96 条先导属于训练 600。训练与开发报告组不重叠，两个划分共享 8 个修复前快照。分组隔离不等同于项目或代码完全隔离。历史旧开发 500 与本次三组分别重叠 129、85、286 条。开发集已用于两阶段选模和本轮筛选。

## 只读资产与新增特征

```bash
"$py" -uB "$exp/build_rghr_graph.py" pilot --workers 16
"$py" -uB "$exp/build_rghr_graph.py" cases --workers 4
"$py" -uB "$exp/build_rghr_graph.py" all --workers 16
"$py" -uB "$exp/build_rghr_graph.py" compare --workers 1
"$py" -uB "$exp/build_rghr_graph.py" check --workers 8
for split in pilot train cases; do
  "$py" -B "$ana/diagnose_rghr.py" --split "$split"
  "$py" -B "$ana/diagnose_rghr.py" --split "$split" --graph
done
CUDA_VISIBLE_DEVICES=1 "$py" -uB "$exp/rghr_encode.py" pilot train validation
"$py" -uB "$exp/rghr_features.py" pilot --limit 2 --workers 2
"$py" -uB "$exp/rghr_features.py" pilot validation train --workers 5
"$py" -uB "$exp/build_rghr_knowledge.py" pilot train validation --workers 12
```

从 20261118_swe2294_v2 复用推测、Q0 和 AST64，旧 SQLite 仅以 immutable、只读模式打开。代码向量按 embedding_text 的散列取回，校验长度、校验和及范数。训练开发共检查 19,884,555 个块，四个视角合计使用 279,779 个查询输入 token，未发生额外截断。新增查询编码的进程峰值分配约 1,150 MiB。Q0 重算文件 Max 与原 ES 值最大绝对差 4.90×10⁻⁷，低于 2×10⁻⁵。验证不改变原分数。

最初的新增查询 SQLite 每个单例同步落盘，机械盘竞争严重。主动中断该进程并改为内存查询缓存，保留每条报告独立封印的向量文件，继续处理其余报告。最早两例包含冷盘读取，各耗时约 293 秒，并行运行。1,000 例多进程特征准备累计 4,492 进程秒，其中矩阵乘法共约 14.1 秒。这些数值含缓存及并发影响，不能作为单次在线延迟。图构建、预热和知识缓存的单独成本见各专题。

## 各轮实验

```bash
"$py" -uB "$exp/run_rghr.py" --run roles2 --family roles --split pilot train validation
for family in semantic graph ground; do
  "$py" -uB "$exp/run_rghr.py" --run "${family}1" --family "$family" --split pilot validation train
done
"$py" -uB "$exp/rghr_compare.py" --run controlled1 --split pilot train validation
for group in roles2 semantic1 graph1 ground1 controlled1; do
  for split in pilot train validation; do
    "$py" -B "$ana/evaluate_rghr.py" --run "$group" --split "$split"
  done
done
"$py" -B "$ana/audit_rghr_nof.py" --workers 8
"$py" -B "$exp/rghr_confirm.py" preflight --workers 10
```

上面将先后调用同一入口的相邻命令合并。每个组固定自己的配置与实现身份。roles1 在读取图时发现历史字段名差异，尚未产出排名即停止。修正后新建 roles2，原日志仍可核对。在统一进度表中，同一 B0 和若干重复对照保留在各自实验族内。所有分数都是实测值，缺少完整 C 审计的行保持空白。

按项目留出时，在每次的 11 个项目上重新选择 AB MAP@10 最高的方法。要求 B MAP 不低于基线，B 与 AB 的 MeanRecall@50 各自降幅不超过 0.0025。并列依次比较 B MAP 和方法名。该容差是本轮采用的筛选参数。最终受控组十二折中 11 折选中 NoF，留出 Sphinx 时改选 File@0.5。拼接各留出项目的逐例 AB 后，ΔMAP 为 +0.080842。这项检查仍共享先前探索过的项目和设计，只有选择步骤按项目隔离。

## 双种子补分及统计

```bash
for split in pilot train validation; do
  "$py" -B "$exp/rghr_rerank.py" --run frozen --method B0 --split "$split"
  "$py" -B "$exp/rghr_rerank.py" --run frozen --method B0 --split "$split" --audit
done
for pair in "roles2 R_path@0.5 pilot" "roles2 R_path@0.5 validation" "controlled1 NoF validation" "controlled1 P90 validation"; do
  read -r group method split <<< "$pair"
  opts=(--split "$split" --run "$group" --method "$method")
  "$py" -B "$exp/rghr_rerank.py" "${opts[@]}" --device cuda:1
  "$py" -B "$exp/rghr_rerank.py" "${opts[@]}" --audit
done
"$py" -B "$ana/rghr_statistics.py" --split train --run controlled1 --methods NoF P90
"$py" -B "$ana/rghr_statistics.py" --split validation --run controlled1 --methods NoF P90
"$py" -B "$ana/rghr_statistics.py" --split validation --run controlled1 --methods NoF --baseline P90
"$py" -B "$ana/rghr_statistics.py" --split validation --run roles2 --methods R_path@0.5
```

此处给出串行复现命令。实际运行另使用预取与双卡分工，见[补分记录](rerank.md)。预取 R_path 开发案例 0901 时两个进程碰到同一新增缓存，防覆盖检查触发。两份哈希一致，复核后从断点恢复。该基础设施事件未更改分母。

正式包和所有冻结模型均未替换。旧预测仅在模型、种子、实际文本和物理批次身份一致时重用。新增证据填补旧的空槽，Max 同分沿用新 AB，联合包保持原块排序。C 固定在各自的 Max 前十内重排，双种子先逐报告计算指标再取均值。

## 单次确认

```bash
bash scripts/experiments/run_rghr_confirmation.sh
"$py" -B "$ana/rghr_tables.py" --include-confirmed
```

启动脚本等待开发 C 审计，锁定一个方法，取 2,294 清单扣除既有训练和开发清单得到 1,294 个无标签身份。读取冻结测试预测后仅能执行 B0 和 NoF 配对。单独编码 QL。与开发筛选相比，确认入口跳过未使用的 QC、QF、QFL 和职责描述。简化后的评分器已在 1,000 条训练开发记录逐条核查，对照与 NoF 的排名和先验均完全相同。

所有命令保留旧输入及研究结果。出现基础设施错误时先查询 logs 与 pending 记录，修复后同命令按封印身份续跑。缓存失配时不跳过样本，不将未完成记录计零。模型输入超限和生成失败计零，共同成功样本另报。无法从新的独立实现复现既有身份时应使用新运行目录，并记录与原协议的区别。

## 解释、资产再核验和论文用表

```bash
"$py" -B "$ana/rghr_explain.py" --split train
"$py" -B "$ana/rghr_explain.py" --split validation
"$py" -B "$ana/audit_rghr_assets.py" --lock-sha256 "$(sha256sum "$run/freeze.json" | cut -d' ' -f1)" --follow --workers 3
"$py" -B "$ana/rghr_role_groups.py" validation --abc
"$py" -B "$ana/rghr_role_groups.py" test --abc
"$py" -B "$ana/rghr_paper.py" validation
"$py" -B "$ana/rghr_paper.py" test
```

[逐例调用依据](../../results/rghr/v1/explanation/)包含 G5 三个权重下所有名次提高且进入 B50 的文件。三档合计训练 4,929 次提升，其中 937 次从 50 外进入，开发为 3,188 次和 597 次。这是文件排名变动次数，同一报告或文件可重复，不能等同于找回的修复文件数。每个文件的增量均从调用者、函数、调用行、目标、关系方向和语义分数独立复原。正式确认的 NoF 在对应报告的 traces 内记录原名次、最终名次、路径角色调整和入边支持。

[确认资产复核](../../results/rghr/v1/asset_audit/summary.json)独立核对了 1,257 个唯一修复前快照。按报告累计 1,927,384 份候选文件与 25,551,252 个块，包含上游失败报告的可用源码。逐报告检查块标识的唯一性，按字节连接重建源码，32 份还原了 UTF-8 BOM。另核对检索指令、原始报告和生成记录、Q0 与 QL 的输入及向量身份，包含一条 27,050 token 的历史超限报告。生成输出与块的 token 数使用缓存元数据，没有重新生成或逐块重新分词。历史语义配置在主锁外由额外审计核对 SHA256。开发为五列点积，确认只计算 Q0 和 QL 两列，检查精度容差，不要求两种矩阵宽度按位一致。

[统计实现](../../scripts/analysis/rghr_statistics.py)将每个报告的两种子指标取均值，再做项目内配对。正式比较只包括三个阶段的 MAP，固定执行 20,000 次分层配对重采样和 20,000 次符号翻转，以 Holm 校正。额外角色分组仅描述已冻结预测的差值来源，未生成新的正式测试排名。验证阶段任何筛选或事后对照均不作为独立证据。

## 冻结后的机制复核

[NoF 匹配图对照](edge_controls.md)单独列出五次重连、五次节点置换与同目录控制。它们仅使用训练和开发数据，未重新开放确认阶段。该分析和[独立消融](ablation.md)属于事后复核，单独列报，不纳入选型进度 CSV。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B -u scripts/analysis/rghr_edge_controls.py
```
