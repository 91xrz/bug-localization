# LocAgent 作者 7B 权重本地冒烟

2026-12-09。采用作者发布的 **Qwen2.5-Coder-7B-CL**，保留其针对代码定位训练后的权重。此次目标是验证本地完整调用链，不重新训练模型，也不把少量样本的结果视为论文成绩复现。

## 固定资产

| 资产 | 固定版本 |
| --- | --- |
| [作者代码](https://github.com/gersteinlab/LocAgent) | `4935b557326c154bad8e8dcf3747cc8d32d1f387` |
| [作者 7B-CL 模型](https://huggingface.co/czlll/Qwen2.5-Coder-7B-CL) | `28e5a47fc0436a8bd18999262eea7e0464341c23`，4 个 BF16 权重分片，共 15,231,271,864 字节 |
| [作者 SWE-bench Lite 数据](https://huggingface.co/datasets/czlll/SWE-bench_Lite) | `97f9af8814fe7eb15dcd9b2abaa9010e1eadda63`，`data/test-*`，274 条 |
| 数据文件 SHA256 | `008ac523001de665d3f1e4f4179587dcd68dd7b2f2d5bd878a5385e3e938b59d` |

模型配置为 Qwen2、28 层、hidden size 3584；模型卡正文误写 32B，型号以权重配置及索引为准。原代码为 Apache-2.0，7B 模型卡元数据声明 MIT。所有资产均由 GitHub/Hugging Face 直接获取。

## 本地适配范围

复用作者原始 Python 代码图构建、BM25/EpicSplitter、三个查询工具、工具说明、问题提示词、Qwen 文本工具调用转换、动作解析、定位输出解析及倒数排名融合。推理仅使用原始 `problem_statement` 和修复前源码，不使用 repair patch、test patch、hints 或答案文件列表。

推理服务使用从该作者权重转换的 **Q4_K_M**，上下文 **32,768**，单并发，GPU 1 与 CPU 分担推理（26/29 层 GPU）。原作者使用 BF16 权重、131,072 上下文；量化、缩短上下文及 llama.cpp 后端都属于本地适配差异，不能据此宣称原精度配置复现。完整保留原 tokenizer、chat template 和 RoPE 配置；转换参数、原始文件 SHA256、GGUF SHA256、服务命令及显存放置另存清单。

每个问题保留原默认的 **两条独立轨迹**与 `temperature=1.0, top_p=0.8, repetition_penalty=1.05`。本地设置每次输出最多 2,048 token、每条轨迹最多 20 次模型请求，达到上限明确失败。服务关闭自动上下文滑动；请求前用服务实际模板和 tokenizer 计算预算，溢出不静默截断。调用失败不无限重试，也不以其他模型或纯 BM25 补答案。

原主循环会把工具说明重复追加到已转换的 system message；本地保留未转换的历史，每次请求仅插入一次工具说明。工具执行采用命名函数与 JSON 参数，不执行模型生成的 Python。工具返回文本不再经过 `eval`。这两项都是执行适配，作者图与检索算法未改动。

依赖安装到 `.runtime/locagent/deps`，不会替换共享 `.venv` 的 PyTorch/CUDA/Transformers。旧 tree-sitter、OpenAI/httpx 及 NumPy ABI 兼容项见 [依赖清单](../configs/environment/requirements-locagent.txt)。真实工具调用另做集成核验，不能把单纯 imports 成功当作通过。

## 两条固定样本

选择作者 test split 中最前面的两条 Requests 记录，在推理前固定；源码来自完整、未修改的 `base_commit` 快照。两条均为同一小型 Python 仓库，仅适合功能冒烟。

| instance_id | 作者行号（从 0 起） | base_commit | Python 文件数 |
| --- | ---: | --- | ---: |
| `psf__requests-1963` | 137 | `110048f9837f8441ea536804115e80b69f400277` | 76 |
| `psf__requests-2148` | 138 | `fe693c492242ae532211e0c173324f09ca8cf227` | 83 |

`datasets/locagent_smoke/records.jsonl` 仅含六个允许字段，标签在独立 `gold.jsonl`。准备脚本逐字保留作者报告，验证数据哈希、源码全部文件哈希以及标签文件在修复前确实存在。被测项目代码只用于静态分析，不导入、不执行其测试。

## 运行入口

在项目根目录执行，准备命令固定下载版本并核验已有文件；服务端口 `8106` 被占用时直接停止，不接管其他实验。

```bash
# 作者源码需要位于此处；使用已有干净 checkout 时无需再次 clone。
git clone https://github.com/gersteinlab/LocAgent .runtime/locagent/upstream
git -C .runtime/locagent/upstream checkout 4935b557326c154bad8e8dcf3747cc8d32d1f387

.venv/bin/python scripts/datasets/prepare_locagent_smoke.py
.venv/bin/python -m pip install --target .runtime/locagent/deps --no-deps \
  -r configs/environment/requirements-locagent.txt
.venv/bin/python scripts/datasets/prepare_locagent_server.py \
  --start --context 32768 --gpu-layers 26 \
  --output results/locagent/setup-20261209-32k

.venv/bin/python scripts/retrieval/run_locagent.py \
  --config configs/experiments/locagent_7b_smoke.json \
  --output results/locagent/smoke-20261209-32k

.venv/bin/python scripts/analysis/audit_locagent.py \
  --run-dir results/locagent/smoke-20261209-32k
```

服务准备脚本使用项目已有的固定 llama.cpp 转换器、量化工具和 CUDA server；冷启动到其他机器还需准备相应工具链。每次新运行使用新输出目录，避免混入旧轨迹。

完成本次冒烟与审计后，专属推理服务已停止并释放显存，原始权重和GGUF均保留。重新启动时用新的 `--output`（如 `results/locagent/setup-rerun`），并将实验配置的 `server_manifest` 改为该目录下的 `server_manifest.json`；推理结果同样使用新的目录。

## 验证结果

非模型预检已通过：9 项测试；两个真实快照的原图构建、BM25 持久化/重载、三种代理查询工具及额外图遍历 API 均完成。两个图分别有 752/812 节点、2,414/2,664 条边；用没有实体名精确命中的查询验证了原 BM25 回退确实执行。证据在 [预检汇总](../results/locagent/preflight-20261209/summary.json)、[测试日志](../results/locagent/preflight-20261209/tests.log)及[实际环境](../results/locagent/preflight-20261209/environment.json)。

16k 上下文试跑有 2/4 条轨迹完成，另外两条分别在 `16988+2048` 和 `15902+2048` 超预算时明确停止，没有截断工具返回。每例要求两条有效轨迹，因此该轮成功实例为 0/2，并按完整分母计零；记录保存在 `results/locagent/smoke-20261209-v2`。据此将上下文增加到 32k 后重新运行全部样本，不混用前次成功轨迹。更早的接口预检发现本版 llama.cpp 不接受 `repeat_last_n=-1`，已用实际上下文长度表示全历史重复惩罚范围。

**32k 配置功能冒烟通过：2/2 个实例、4/4 条独立轨迹完成，20 次工具调用，0 工具错误、0 解析错误。** 四条轨迹分别用了 7、6、8、7 次模型请求，共 28 次；纯轨迹耗时合计约 198.7 秒，不含权重下载、转换和建图。最大实际输入 25,432 token，验证了此次 32k 调整的必要性。最终 9 项测试也全部通过，见 [测试日志](../results/locagent/locagent-final-tests.log)。

| 实例 | Gold 文件 | 融合首位文件 | 文件结果 |
| --- | --- | --- | --- |
| `psf__requests-1963` | `requests/sessions.py` | `requests/sessions.py` | Top1 命中 |
| `psf__requests-2148` | `requests/models.py` | `requests/packages/urllib3/response.py` | 最终 6 个文件均未命中 |

完整分母 2：Hit@1/3/5 均为 **0.5**，MRR=0.5，MAP=0.5。该结果证明本地推理调用链可运行，同时保留一次真实定位失败；两条同仓库样本不能估计整体性能，更不能与作者 274 条成绩直接比较。

证据入口：[运行清单](../results/locagent/smoke-20261209-32k/manifest.json)、[汇总](../results/locagent/smoke-20261209-32k/summary.json)、[逐例评估](../results/locagent/smoke-20261209-32k/evaluation.json)、[独立审计](../results/locagent/smoke-20261209-32k/audit.json)。审计从原始模型响应重建工具调用和消息历史、独立解析文件排名与倒数排名融合、重算所有文件指标，并核验作者权重与数据哈希。此处只验收文件级输出；作者细粒度模块/实体输出保留为诊断，不据此报告函数级指标。

全部选择样本均进入评估分母，失败项计零。文件级 Hit@k 表示任一标签文件命中；`all_gold_at_k` 要求全部标签文件命中；AP 用全部标签文件数作分母。原作者评测实现和一般文件 MAP/Hit 的口径存在差异，完整跑分前必须单独对齐。

本次配置只验证 Python/SWE 侧，不能直接用于 Bench4BL/GHRB 的 Java 源码。
