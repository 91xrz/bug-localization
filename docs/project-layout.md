# 项目结构与常用入口

所有命令从仓库根目录执行，相对路径也以仓库根目录为基准。Python包位于`src/bug_localization/`，研究入口位于`scripts/`，配置在`configs/`，自动验证在`tests/`。

| 路径 | 职责 |
|---|---|
| `configs/baselines/` | A+B初排、C阶段及冻结版本注册及 SHA256 身份校验 |
| `configs/retrieval/` | BM25、语义检索、数据集适配和外部方法配置 |
| `configs/experiments/` | 正式/当前实验参数与冻结选择清单 |
| `src/bug_localization/` | 可复用检索、分块、评分、统计、训练和外部适配模块 |
| `scripts/retrieval/` | BM25、Embedding、A+B、Reranker及外部方法入口 |
| `scripts/experiments/` | 冻结实验控制器、训练和配对评价入口 |
| `scripts/analysis/` | 独立审计、统计和结果复算 |
| `scripts/datasets/` | 数据、源码快照及本地模型服务准备 |
| `scripts/figures/` | 论文图表生成 |
| `references/` | 有明确来源和用途的第三方参考材料 |
| `docs/` | 当前方法、正式协议、主要结果及论文复现说明 |
| `results/`、`datasets/`、`models/`、`repos/`、`cache/`、`.runtime/` | 本地实验资产，不由Git管理 |

## 主线入口

| 阶段 | 实现/入口 | 说明 |
|---|---|---|
| A报告检索 | `embeddings.py`、`vector.py`、`scripts/retrieval/run_vector_batch.py` | Qwen embedding、代码块索引与文件聚合 |
| B功能推测 | `report_hypothesis.py`、`scripts/experiments/run_direct_hypothesis.py` | 只从原始报告生成假设，再独立检索 |
| A+B冻结初排 | `lightweight_hypothesis.py`、`scripts/retrieval/run_current_baseline.py` | `ab_structure_v1`；`--check-only`只做身份校验 |
| C评分 | `reranking.py`、`evidence_packets.py`、冻结包内推理器 | 逐块Max、同文件联合评分及初排先验 |
| 当前C执行 | `scripts/experiments/run_current_reranking.py` | 复用冻结包的三组版本，不训练模型 |
| GHRB新实验 | `scripts/experiments/run_bm25_ghrb.py`、`run_hyrer_ghrb.py`、`scripts/retrieval/run_genloc_ghrb.py` | BM25 全量已审计，其他适配进度见 GHRB 协议 |
| 多语言结构 | `structural_matching.py`、`scripts/retrieval/run_structural_matching.py` | `structure_ast_v2`，与历史v1分开登记 |

## 共享工具与复现约束

- `batch.py`、`bm25.py`、`paired_statistics.py`：样本身份、指标、失败分母及配对检验。
- `snapshot.py`、`ghrb_inputs.py`、`bench4bl.py`、`lca.py`：修复前快照和数据标签适配。
- `chunking.py`、`ast_chunking.py`、`languages.py`、`chunk_cache.py`：切块、语言解析及缓存。
- `utils.py`：共享JSON `digest()`，采用ASCII转义和默认JSON分隔符以维持RRL历史哈希合同。
- `rrl_compat.py`：为既有RRL记录验证唯一核准的digest迁移；其他源码差异仍会拒绝。

验证可单模块运行：`PYTHONPATH=src .venv/bin/python -B -m unittest discover -s tests -p 'test_模块名.py' -v`。外部方法依赖Tree-sitter/作者环境版本不同，跨模块全量回归需逐模块独立进程，步骤见[复现材料](paper-materials.md)。冻结文件不可直接改哈希或降低校验条件；方法变更应建立新版本与新输出目录。
