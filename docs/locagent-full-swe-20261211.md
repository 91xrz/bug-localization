# LocAgent 7B：SWE 全量运行

2026-12-11，按用户要求运行项目冻结的 SWE **2,294 条、12 个仓库**，每条两条独立定位轨迹，共4,588条轨迹。使用作者Qwen2.5-Coder-7B-CL的Q4_K_M权重、32k上下文。此次为一轮seed42，不额外复制三个随机种子。原作者Lite274评测与本项目全2294范围不同。

截至2026-12-14 18:40（北京时间）前最后一次清理核对，已有2,261/2,294条终态：1,466成功、795失败、33待处理；position 2262及后续仍可能变化。控制器仍在运行，状态以[实时控制器](../results/locagent/20261211_full_swe/controller_status.json)和[逐例进度](../results/locagent/20261211_full_swe/run/progress.json)为准。未完整审计前不报告全量成绩。

**2026-12-11 11:34（北京时间）已启动后台全量。** 控制器PID为1143842，模型服务PID为1125503；首先处理`astropy__astropy-11693`。当前PID和进度可能随恢复而更新，以状态文件为准。

11:37启动检查：第一例两条轨迹完成且逐例独立审计通过，完整partial审计再次通过，任务已进入第二例。此时进度1/2294、处理成功1、运行失败0，不代表最终定位命中率；[启动复核](../results/locagent/20261211_full_swe/run/audit_partial.json)不发布部分样本作为全量指标。

**2026-12-11 21:58（北京时间）已修复审计问题并恢复。** 原批次在12:36处理第22例`astropy__astropy-13390`时自动停止：作者图包含测试文件，但`RepoEntitySearcher.get_all_nodes_by_type`会排除测试路径；全量独立审计误把全部图文件当作允许的定位输出，导致模型输出包含`astropy/table/tests/test_column.py`时，独立重建排名与作者实际输出不一致。模型服务并未退出。

此次只修正`audit_locagent_full.py`的候选路径过滤，将图覆盖计数与允许的输出文件集合分开，保持作者推理、图算法、模型、提示词和采样不变。50项回归测试通过，前21例重新审计结果完全一致；第22例的两条轨迹本已完成，用原始产物补交终态，没有重新生成或更改预测。恢复起点为第23例，22/2294已处理（14流程成功、8模型失败，均为上下文预算失败），剩余2272条。

为保留冻结身份的历史，已归档旧源码、manifest、终态和审计文件，记录审计版本切换及所有原始证据未变的哈希；终态额外记录实际生成时的旧身份。[迁移记录](../results/locagent/20261211_full_swe/maintenance/20261211-test-file-audit/transition.json)、[恢复前22例独立审计](../results/locagent/20261211_full_swe/maintenance/20261211-test-file-audit/audit_partial_after.json)、[50项测试](../results/locagent/20261211_full_swe/maintenance/20261211-test-file-audit/regression-tests.log)均保留。恢复控制器PID为2055356；后续状态继续以实时文件为准。

## 数据和协议

| 项目 | 固定设置 |
| --- | --- |
| 全量清单 | `configs/experiments/selections/swe_full2294_20261118.json`，SHA256 `59d45872c142bbf250a95c9b4fb2ecbdcdd53ac6dca865e5ce05f8c33d52e539` |
| 报告 | 本地`Partha117/swe_bench_formatted`全部2294行、原顺序，逐字复制`body`，不拼接PR标题 |
| 源码 | 2174个已有修复前快照，每例重新校验清单及实际全部文件哈希 |
| 标签 | 同项目其他SWE2294基线的`updated_files`；存独立gold文件，不进入模型或工具输入 |
| 模型 | 作者`czlll/Qwen2.5-Coder-7B-CL`，revision `28e5a47fc0436a8bd18999262eea7e0464341c23` |
| 量化文件 | Q4_K_M，SHA256 `dfd775b59f90314af78499db0f18e895cdd4a165e473364e8d8148e158fee687` |
| 推理 | 32768上下文，单并发，temperature1.0、top_p0.8、repeat_penalty1.05，每次最多2048输出token |
| 轨迹 | 每例2条，每条最多20次请求；原始工具和提示词，倒数排名融合；两条都产生有效定位才记成功 |
| 随机性 | seed42，按sample/step派生种子，PYTHONHASHSEED=0；不跨问题使用前一问题的历史 |
| 故障 | 上下文、输出预算和未正常结束计模型失败；HTTP、源码、索引、写盘或审计错误停止并保留pending |

本地没有独立的官方全量原始SWE记录，因此这里准确称为formatted body-only协议，不冒称官方`problem_statement`逐字原文。该批数据含历史开发样本，不称为新的盲测集。

共3802个标签文件，其中39条报告的50个目标文件未出现在修复前快照清单中。它们仍保留在标签与分母中，不因不可定位而剔除。沿用作者完整Python图和检索自身的过滤策略；它与其他方法的候选池实现未必完全一致，跨方法比较时需注明。文件级输出不补齐Top10，也不把无排序集合当成排名。

这仍是使用作者权重的本地量化适配，区别于作者BF16、131072上下文的原论文配置。源码、工具说明、提示词、解析和倒数排名融合均沿用[已验收冒烟版本](locagent-full-swe-20261211.md)，旧冒烟代码与产物不修改。

## GPU与长任务恢复

专属服务在GPU1加载29/29层，F16 KV，flash关闭，graph splits=2；真实接口已返回文本。初始化占约6632MiB，加载后GPU1剩约5440MiB。其他实验的服务未停止或修改。证据见[服务清单](../results/locagent/setup-20261211-full/server_manifest.json)和[GPU核验](../results/locagent/setup-20261211-full/gpu_verification.json)。

全量入口为独立模块：逐例fork隔离作者图和检索缓存，每20秒写进度。每例完成后先独立审核完整请求、工具事件、解析与排名，再原子提交`terminal.json`。恢复时验证固定代码、数据、模型与配置，以及已完成案例全部证据哈希；终态不重采样。被中断的案例保留尝试目录，重建相同代码图后回放已完成模型响应，只有未完成请求重新提交。请求内容不一致会停止，不能把旧响应接到新上下文。

每例最长7200秒，单请求最长600秒；超时作为基础设施异常停止，保留未完成案例。单实例需要两条有效轨迹，任一轨迹的模型失败会使该实例在完整分母中计零。工具的可恢复查询错误保留在轨迹中，不删除。全部推理结束后才读取gold计算指标；所有2294行均保留。

写JSON时转义孤立Unicode代理字符，避免大型批次在保存模型响应时因字符编码中断；恢复哈希保持对有效Unicode的原有定义。独立审计使用相同编码约定，旧smoke代码仍保持原文件哈希。

## 启动与查看

```bash
.venv/bin/python scripts/datasets/prepare_locagent_full_swe.py

# 已启动时不重复运行；本脚本不会接管已占用端口。
.venv/bin/python scripts/datasets/prepare_locagent_server.py \
  --start --gpu-layers 29 --context 32768 --visible-gpu 1 --port 8106 \
  --output results/locagent/setup-20261211-full

PYTHONHASHSEED=0 .venv/bin/python -u scripts/experiments/control_locagent_full_swe.py \
  --config configs/experiments/locagent_full_swe_20261211.json \
  --output results/locagent/20261211_full_swe

# 运行中只审核已经提交的案例，不发布全量指标。
.venv/bin/python scripts/analysis/audit_locagent_full.py \
  --run-dir results/locagent/20261211_full_swe/run --partial
```

控制器在后台独立会话执行，PID和启动命令记录在`launcher.json`。正常结束后自动审计并释放本次专属推理服务；基础设施异常会停止控制器并保留服务用于排查和恢复。如果服务重启，使用新的setup目录，再向控制器提供`--server-manifest 新目录/server_manifest.json`。仅启动会话信息可以变化，模型哈希、上下文、GPU策略与推理协议仍须完全一致。

## 验证与结果

启动前 **43项测试通过**，见[测试日志](../results/locagent/20261211_full_swe/startup-tests.log)。覆盖原冒烟验证、数据边界、独立审计、恢复、防缓存混用、故障分类、终态保护及完整分母。全2294数据另作独立核验。

Astropy跨规模预检也已完成：918个Python文件、18164个图节点、132641条边、5083个BM25块，构图与索引约105秒，实际检索及图遍历成功；没有读取标签或调用模型，见[预检记录](../results/locagent/preflight-full-20261211/preflight.json)。最终执行状态与实际计数以控制器产物为准。

结果按完整2294分母计算Hit@1/3/5、all-gold@1/3/5、MRR和AP均值（MAP）。all-gold要求所有gold文件在Top-k，AP分母使用全部gold文件数。完整失败实例计零；不报告“只保留成功案例”的主要成绩。独立审计重建原始工具调用和消息历史并重算文件指标；细粒度函数/模块结果仅为诊断，不在本次验收范围。
