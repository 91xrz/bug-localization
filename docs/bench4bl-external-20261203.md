# Bench4BL 论文复现：冒烟验证与全量准备

**当前执行范围（用户随后更新）：只完成三个方法的冒烟测试，暂不运行或排队全量。** 用户进一步确定SWE为主实验、GHRB134为独立迁移RQ，当前执行转到[GHRB复现](ghrb-external-20261203.md)。Bench4BL全量清单与入口仅作为已准备材料保留；`execution_scope.json`明确记录全量未授权，统一控制器会在启动前拒绝全量阶段。

**冒烟结果：2026-12-03已完成。** RRL、IGSIL／CoSIL、BLAgent各3／3成功，均无失败或待处理；三种方法的共同输入、完整标签、候选源码、逐条排名及@5／@10指标独立核验通过。BLAgent另通过模型调用、工具使用与EAR排列审计。测试服务已退出，未启动或排队全量；本项目C阶段容量／蒸馏实验也未启动。结果见[九次运行的共同核验](../results/bench4bl_external/20261203_v1/smoke_audit_rrl_igsil_blagent.json)。这仅证明小批流程可执行，不构成完整数据集性能结论。

2026-12-03按用户决定，先在Bench4BL上验证已有正式论文复现版，**本项目A+B+C的0.6B／4B／8B容量实验暂缓，待C阶段蒸馏及评分方案确定后再运行**。本轮不运行BLAZE，也不追加本项目的生成式多文件／头部重排；GenLoc的SWE全量双种子现已完成，状态见[全量结果](genloc-full-swe-20261209.md)。

## 方法及固定设置

| 方法 | 本地复现设置 | Bench4BL所需适配 |
| --- | --- | --- |
| RRL | 作者agent；Qwen2.5-Coder-7B-Instruct Q4_K_M；16,384上下文、1,024输出、24次调用；文件Top10 | Java文件语料与作者发布版本源码；保留作者Lucene检索和代理流程 |
| IGSIL／CoSIL | 作者文件级定位及imports反思；相同7B Q4_K_M；32,768上下文、最多2,048输出；有序Top5 | Java目录显示、答案后缀、提示示例及Java import解析；不扩成函数级实验 |
| BLAgent | 作者查询、SAS及EAR流程；Qwen3-8B BF16、双slot各32,768上下文；Qwen3-Embedding-0.6B AST64检索；历史bounded-v2恢复协议 | Java Tree-sitter代码骨架与证据裁剪，实际使用的四条提示改为Java语言及示例；保留原有调用预算和检索流程 |

这些是**历史模型替换版加明确Java适配**，不是原论文模型配置／原论文成绩的原样复现。IGSIL与BLAgent的历史入口和作者源码不覆盖，新建独立适配层。BLAgent内置EAR属于这篇论文的完整定位流程，区别于暂缓的本项目C阶段及其生成式扩展。

详见[RRL协议](bench4bl-external-20261203.md)、[IGSIL协议](bench4bl-external-20261203.md)、[BLAgent Java冒烟协议](bench4bl-external-20261203.md)。BLAgent使用[独立配置](../configs/experiments/blagent_bench4bl_full_20261203.json)和[独立入口](../scripts/experiments/run_blagent_bench4bl.py)。

## 共同数据协议

- 本地已适配的46个现代项目，**9,459条报告、690个源码发布版本**；不是原始51项目10,017条。
- [共同清单](../results/bench4bl_external/20261203_v1/selection.json)保留原始数据顺序，身份、查询、标签逐条冻结。选择指纹为`8113db18`开头，完整值以清单为准。
- 查询使用原始报告标题＋正文；禁止补丁、修复信息和gold进入模型输入。
- 源码使用作者发布版本分组，`before_fix_sha`仅为兼容字段，不解释为逐缺陷修复前提交；[逐条源码版本](../results/bench4bl_external/20261203_v1/source_revisions.json)保留真实语义。
- 共同候选为原配置允许的Java文件，保留测试文件。未映射gold不删除，失败计入全部报告分母。数据转换的已知限制见[Bench4BL说明](bench4bl.md)。
- 正式汇总按完整清单计算；运行中成功子集不作为完整成绩。共同报告@5，另保存@10；IGSIL原生最多5项，不补造第6—10项。
- 参数沿用历史复现，不按Bench4BL新结果选参。此前783条系数研究与本轮全量重叠，不能将本轮宣称全新盲测。

## 执行和恢复

完整任务根目录：[results/bench4bl_external/20261203_v1](../results/bench4bl_external/20261203_v1)。先用CSV、CODEC、Spring AMQP各自原始顺序的首条报告检查真实推理、Java工具及结果审计；三条仅是实现检查，不作为效果结论。检查完成后停止；是否启动全量等待用户后续安排。

调度先让RRL使用GPU0、IGSIL使用GPU1并行；两者完成并释放服务后，BLAgent使用双卡共享BF16模型。每次只管理本控制器创建的服务，不停止其他用户进程。显存不足时等待；配置、代码或数据指纹变化时停止并保留待运行样本。

```bash
.venv/bin/python scripts/experiments/prepare_bench4bl_external.py
.venv/bin/python -u scripts/experiments/control_bench4bl_external.py --phase smoke
```

控制器、模型调用、逐条结果和失败原因分别保存；重新运行相同命令须先通过身份和校验和检查，仅处理未完成报告。方法本身的格式／预算失败保留并计零；基础设施或完整性故障停止，不把后续未尝试样本伪装成失败或完成。未完成的模型调用也保留，不能覆盖后重试到成功。

运行状态以`launch/status.json`和各方法的`summary.json`为准。适配及小批真实验证完成前不标记全量启动；全量启动后也不写成完成。RRL旧SWE运行的逐条累计时间约15.87小时，按报告数线性折算本轮约65.4小时，仅用于粗略资源安排，Java项目规模与共享索引会影响实际耗时；跨方法运行耗时不作为公平端到端效率比较。
