# 外部方法的最小复现

保留 BM25、RRL、CoSIL（上游代码名 IGSIL）、GenLoc、BLAgent、Agentless 与 LocAgent 的本地适配。推理输入不含修复标签，输出文件排名，最终用 `scripts/evaluate.py` 的固定测试划分计分。公开结果属于本地模型与候选适配，不是原论文分数。

```bash
python experiments/baselines/run.py blagent --output artifacts/baselines/blagent
python experiments/baselines/run.py genloc --seed 42 --output artifacts/baselines/genloc42
python experiments/baselines/run.py genloc --seed 43 --output artifacts/baselines/genloc43
python experiments/baselines/run.py agentless --dataset ghrb --output artifacts/baselines/agentless-ghrb
PYTHONHASHSEED=0 python experiments/baselines/run.py locagent --output artifacts/baselines/locagent
```

同名 JSON 保存模型、请求预算、固定清单、端点和上游路径。先准备本地数据、修复前源码、模型服务和各方法独立依赖；`server_manifest` 应指向当前实际服务的模型身份文件，不能沿用另一台机器的服务记录。默认生成产物放在 `artifacts/`。SWE 上游 runner 完成 2,294 条后按固定测试划分投影；GenLoc 使用 42/43 两个种子独立运行。

| 方法 | 实现与依赖 |
|---|---|
| BM25 | `src/hyrer/retrieval/bm25.py`，Elasticsearch 9.5.5，k1=1.2、b=.75 |
| RRL、CoSIL | `.runtime/external-baselines/rrl`、`.runtime/external-baselines/igsil`；上游 revision 与提示词校验值保留在模块内；7B 本地服务 |
| [BLAgent](https://github.com/afifaniks/BLAgent) | `.runtime/external-baselines/blagent-code`；SAS/EAR、AST64、固定恢复预算 |
| [GenLoc](https://github.com/seal-hub/Towards-Explorative-IRBL) | `.runtime/external-baselines/genloc-code`；CodeXEmbed-400M，9 次调用 |
| [Agentless](https://github.com/OpenAutoCoder/Agentless) | `.runtime/external-baselines/agentless-code`；两路各前三、稳定计数融合，最多六文件，不补齐十个 |
| [LocAgent](https://github.com/gersteinlab/LocAgent) | `.runtime/locagent/upstream`；作者 7B-CL Q4_K_M、32K 上下文、两轨迹、每轨迹 20 步；仅 SWE |

上游代码须单独获取，依赖按原仓库与本地适配分别安装到配置指定环境。LocAgent 的图结构是其正式方法的一部分。其数据转换器可用 `PYTHONPATH=src python -m hyrer.baselines.locagent_data --help` 查看；只接受既有修复前快照。与各方法重依赖有关的测试在未准备上游源码时跳过。

保留各方法实际使用的[依赖清单](requirements/)。这些版本属于不同环境，不能全部合并进主环境；例如 `python -m pip install --target .runtime/genloc-deps -r experiments/baselines/requirements/genloc.txt`。CoSIL 加载器同时使用 RRL 依赖。RRL 固定 Pyserini 0.44.0、PyJNIus 1.6.1 和本地 Elasticsearch 9.5.5 配套 JDK。底层 CUDA torch 与系统 Java 需要另行准备。

RRL 上游为 [boatse-query-reformulation](https://github.com/gencau/boatse-query-reformulation)，CoSIL 为 [ZhonghaoJiang/CoSIL](https://github.com/ZhonghaoJiang/CoSIL)。各仓库应检出适配模块中的固定 revision，不能直接混用上游最新提交。

`reference/` 仅保存 Java 迁移所需的模型/服务参照，不包含控制器或历史运行目录。重构后的新运行记录当前实现身份，不能恢复旧实现校验值绑定的未完成任务。

LocAgent 正式测试行已核验；全量轨迹审计状态与测试集核验范围见 [正式实验](../../docs/experiments.md)。原六法配对检验没有因为新增 LocAgent 行而自动扩大比较族。
