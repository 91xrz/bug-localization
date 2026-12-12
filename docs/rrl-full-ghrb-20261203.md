# RRL GHRB 全量入口（2026-12-03）

正式范围为 `ghrb_formatted/test` 的全部134条，冻结清单位于 `results/ghrb_external/20261203_v1/selection.json`。模型仍是历史 RRL 作者 agent + Qwen2.5-Coder-7B-Instruct Q4_K_M：16K上下文、每次输出1024、每报告24次模型调用、单次超时600秒；没有更换原作者agent流程或原始整文件Lucene BM25（k1=0.9、b=0.4）。这是此前本地复现版本的跨数据集运行，不等同于原论文模型成绩。

源码通过 `ghrb_inputs` 从已下载的 GHRB_sources 离线核对，使用未施加新增测试补丁的 buggy_commit；候选按原GHRB实验采用UTF-8 replacement解码。查询只读body，该字段已含标题。保留原始gold，含不在候选中的文件，不因候选覆盖情况删样本或改标签。

新增实现 `src/bug_localization/rrl_ghrb.py` 独立冻结，不修改历史SWE或Bench4BL入口。每条完成记录保存结果、输入、全部模型调用与日志的SHA256；中断attempt保留，恢复只跳过身份和所有校验和均一致的完成记录。模型失败计零并保留全量分母，源码/索引准备和连接故障停机保留pending。

由统一controller在GPU0、8097启动历史模型服务后运行：

```bash
.venv/bin/python scripts/experiments/run_rrl_ghrb.py --preflight

.venv/bin/python -u scripts/experiments/run_rrl_ghrb.py \
  --selection results/ghrb_external/20261203_v1/smoke_selection.json \
  --output results/ghrb_external/20261203_v1/smoke/rrl

.venv/bin/python -u scripts/experiments/run_rrl_ghrb.py
```

默认全量输出为 `results/ghrb_external/20261203_v1/rrl`；再次执行相同命令自动恢复。`--max-new-samples N`保持134分母，最多新增N个终态。冒烟目录保留全量主selection，实际子集位置在 `run_identity.json.active_positions`，summary分母是3。

每方法完成后使用共同独立审核器核对原dataset身份、报告、完整gold、终态文件hash和保存ranking，复算@5/@10；IGSIL排名不补尾，失败计0：

```bash
.venv/bin/python scripts/analysis/audit_bench4bl_external.py \
  --dataset ghrb_formatted --run results/ghrb_external/20261203_v1 \
  --phase smoke --methods rrl
```

全量改为 `--phase full`；方法可传 `rrl igsil blagent`。结果写各方法目录的 `independent_audit.json` 和对应phase的 `comparison.json`。少于3方法时comparison明确标注partial_methods。旧Bench4BL RRL/BLAgent调用文件没有原始整文件hash，审核只声称验证现有hash并首次封存，不声称能追溯检测首次审核之前未被原始hash覆盖的篡改。

已完成离线全134身份与smoke3预检、真实GHRB源码读取、3项GHRB专属测试和3项审核测试；模型请求由统一controller安排。
