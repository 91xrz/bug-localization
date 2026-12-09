# 不补全报告直接生成功能推测

对跨项目 180 条固定清单，Qwen3-8B 仅接收原始报告，一次生成模块 context、功能 functionality、逻辑 logic，拼接后检索 AST64 代码块，以 Max 得分排序文件。生成提示词仅修改输入说明以去掉 OB／EB／S2R，其他指令保持一致。推测属于假设，不读取仓库知识、源码、标签或排名。

| 方案 | MAP@10 | MRR@10 | Top-1 | Top-5 | Top-10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原文 | 0.4635 | 0.5214 | 35.00% | 74.44% | 84.44% |
| 补全后推测 | 0.5223 | 0.5923 | 44.44% | 82.78% | 87.78% |
| 直接推测 | 0.5525 | 0.6292 | 50.56% | 79.44% | 90.56% |

直接推测相对补全后推测，AP@10 为 49 胜、89 平、42 负；9 项目中 6 个 MAP 提升。四个标注文件不在候选集中，报告保留在评价分母。180 条全部完成，无生成错误；候选、代码块、编码器身份及代码向量缓存与前次对照核对通过。原文 74 条输入被 512-token 限制截断，功能推测没有截断；收益不能全部归因于功能推测内容。

```bash
# 先完成下文“历史180条对照协议”中的准备和对照运行。
.venv/bin/python -B -u scripts/experiments/run_direct_hypothesis_multigpu.py
```

该入口在两张 GPU 上按报告内容散列分片，重复报告落在同一工作进程；生成完成后使用 GPU 1 和先前代码向量做检索。单卡入口为 `CUDA_VISIBLE_DEVICES=1 .venv/bin/python -B -u scripts/experiments/run_direct_hypothesis.py --pipeline`。两者均依赖本机已保存的对照批次和模型缓存；生成与检索产物不纳入 Git。结果位于 `results/direct_report_hypothesis/20261110_113033_098831_retrieval/`。

后续原文与直接推测融合的历史结论见[早期探索汇总](experiment-overview.md#已结束的早期探索)。参数在同一数据上探索，不是独立测试结论。

## 历史180条对照协议

前置对照使用“报告→OB／EB／S2R→功能推测→AST64”。固定清单为 `configs/experiments/selections/crossproject_180_seed20261110.json`，SHA256 为 `ebef98ee78aac9aebae27d7384354b301aa16c02ae93bf106cbfd225806e2824`。从 astropy、django、matplotlib、xarray、pylint、pytest、scikit-learn、sphinx、sympy 九个项目各抽20条，每项目按 `random.Random('20261110:<repository>')` 无放回抽样并按原数据顺序执行。排除 Requests、Seaborn、Flask、此前跨项目多视角实验的11条 pytest 及相同正文；不按成绩、生成质量或标签覆盖选样。这是固定参数跨项目验证，包含历史已观察数据，不是全新盲测。

两阶段均用本地 Qwen3-8B、BF16、greedy、关闭 thinking；输入上限16,384 tokens，超长明确失败，补全／推测输出上限分别1,536／1,024。检索为 Qwen3-Embedding-0.6B、单卡BF16、batch 64、AST64（1,500字符块、64-token前缀、512-token总预算）、Max聚合。共用候选、代码块和向量，比较原文、仅补全、补全后推测及固定融合；融合权重原文1／推测0.25、RRF常数30。空生成和检索失败保留在完整分母，同正文缓存复用不合并评价样本。

```bash
.venv/bin/python -B scripts/experiments/prepare_hypothesis_validation.py
.venv/bin/python -B -u scripts/experiments/run_report_hypothesis.py \
  --config configs/experiments/report_hypothesis_crossproject180.json --gpu 1
```

该入口依次完成补全、推测、检索与审计，记录实际配置、逐例及逐项目结果；历史运行记录在 `results/report_hypothesis/automation/`。上表完成结果来自直接推测对照；旧方案页中的后台启动状态不作为当前进度。
