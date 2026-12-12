# RRL Bench4BL 全量入口（2026-12-03）

**当前范围：按用户最新要求只做冒烟，不启动全量。** 真实模型已完成CSV、CODEC、Spring AMQP各1条，共3／3成功；原始查询、源码候选、完整标签和@5／@10指标独立复算通过。完整结果及共同约束见[本轮记录](bench4bl-external-20261203.md)。

该入口把历史 RRL 复现版本迁移到本地 Bench4BL 的全部 9,459 条、46 项目、690 release 快照。它沿用作者 agent 和本地 **Qwen2.5-Coder-7B-Instruct Q4_K_M**，不等同于原论文模型成绩。配置为 `configs/experiments/rrl_full_bench4bl_20261203.json`，公共冻结清单为 `results/bench4bl_external/20261203_v1/selection.json`。

## 不变的复现协议

- 作者 revision `50903acf3d6124514ff4f4c179cfd67a3e8ea414`；直接复用历史 `rrl.run_agent` 和 `rrl_index`，没有修改这些文件。
- 16,384 context、每次最多 1,024 输出 token、每报告最多 24 次调用、单次超时 600 秒；temperature 0、seed 42、repeat penalty 1.05。
- 原作者 live query extraction、turn 1/2/3 和 self-review；原始文件 Anserini/Lucene BM25，k1=0.9、b=0.4、默认 English analyzer。
- 运行前核对历史 SWE 全量 run 的 agent/index SHA、GGUF SHA、tokenizer SHA 和模型调用预算；服务配置必须与历史单槽 16K CUDA 服务一致。

## Bench4BL 适配

复用 `configs/retrieval/bench4bl/bm25.json` 的 title+body、`.java` 候选及 `bench4bl_release` 来源。基础配置中的 Elasticsearch BM25 参数不是 RRL 的检索参数；这里继续使用上述 Lucene 0.9/0.4。候选包括共享策略保留的测试文件，不增加作者 convenience collector 的 skip-tests 过滤。源码来自作者发布版本，不解释为逐 bug 修复前 commit。

作者 agent 不做 Python AST 分析；`RunContext.dataset` 仅用于原作者预提取表读取，而历史适配器已经把它替换为本报告实时提取结果。独立入口把这个 context 标签改为 `bench4bl`，没有更换提示词或检索流程。README.md 如存在仍仅作辅助阅读，不能进入 Java 排名。

按 release 与源码清单指纹共享隔离 workspace 和 Lucene 索引，避免复制 9,459 份源码；每次复用都验证候选内容及索引校验和。各报告的 query、模型调用、作者日志和结果分别写入私有 attempt 目录，工具只允许读共享候选及 README，不把 gold 暴露给模型。

## 启动与恢复

先由统一 controller 在 GPU0、端口 8097 启动历史 llama-server，参数与 `scripts/experiments/run_rrl_full.py` 中历史命令一致，CUDA_VISIBLE_DEVICES 改为 0。这个 worker 自身不启动服务。

```bash
.venv/bin/python scripts/experiments/run_rrl_bench4bl.py --preflight

.venv/bin/python -u scripts/experiments/run_rrl_bench4bl.py \
  --selection results/bench4bl_external/20261203_v1/smoke_selection.json \
  --output results/bench4bl_external/20261203_v1/smoke/rrl

.venv/bin/python -u scripts/experiments/run_rrl_bench4bl.py \
  --output results/bench4bl_external/20261203_v1/rrl
```

重新运行同一命令即恢复。只有带原子 `completion.json`、身份匹配且结果校验通过的报告会被跳过；未完成的 attempt 原样保留，使用新的 attempt 继续。成功与模型行为失败都是终态，失败不自动反复重试。源文件、索引准备、服务连接/超时或进程中断会停止执行，当前报告仍 pending，不把全局故障扩散为大量 failed。

`--max-new-samples N` 可以在 N 条新增终态后正常退出，全量分母仍是 9,459。冒烟的 `--selection` 或 `--positions` 必须使用独立输出目录，分母是该子集；所有身份仍对齐完整冻结清单，`run_identity.json.active_positions` 保存全量位置，输出 `selection.json` 保留完整主清单。主指标在 pending=0 时才计算，失败按零分纳入全量分母，同时报告 successful-only 指标。

## 资源与已完成验证

历史单槽 16K 服务约占 6.5 GB 显存；统一 controller 应预留至少 10,000 MiB。历史 SWE 2,294 条逐条 elapsed 共 15.87 小时，线性放大到 9,459 条约 65.44 小时；该数值仅用于初步资源计划，Java 文件数、报告长度和 release 索引共享都会影响实际耗时。

2026-12-03 已通过全量身份核验及三条 smoke selection 的离线 preflight；5 项测试通过，覆盖旧 5,000 条上限、修改报告/子集拒绝、真实 Java Lucene 检索、缓存内容篡改检测、模型服务中断保留 pending，以及重启只补未完成报告。随后完成真实模型冒烟3／3成功，模型服务已退出；全量仍未启动。
