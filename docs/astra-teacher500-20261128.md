# Astra教师500条蒸馏数据

2026-11-28已完成数据制作和独立复核。共500条记录：499条有效教师排序、1条历史上游失败。按用户要求，本轮仅制作数据，未启动新的学生训练。沿用原固定500条、9项目、新ABC前十、完整原报告与相同代码证据，使用当前配置服务提供的`gpt-6-astra`，请求high推理档位、8192输出预算。

已核验的100条Astra请求、响应和结果逐字匹配后复制复用；其余400条中399条具备有效上游候选，已全部取得有效API排序。第308条Xarray报告存在历史功能推测失败，已恢复并核验真实报告和标签，保留失败标记，没有捏造候选或教师输出。

## 完成情况

| 数据 | 记录数 | 有效教师排序 | 符合当前正负排序损失条件 |
|---|---:|---:|---:|
| 全部 | 500 | 499 | 466 |
| 训练 | 333 | 332 | 312 |
| 开发 | 167 | 167 | 154 |

候选中没有修复文件等记录仍保留；不能为了凑足训练数量把继承尾部或真实标签伪装成教师输出。训练、开发项目及规范化报告正文均无交集。

教师数据的描述性质量对照（失败按零计入500）：

| 方法 | MAP@10 | Top1 | Top10 |
|---|---:|---:|---:|
| 新ABC | 0.691051 | 66.0% | 93.2% |
| 新ABC＋原8B | 0.733931 | 74.4% | 90.4% |
| **新ABC＋Astra** | **0.825965** | **88.2%** | **93.2%** |

新增400条（含1条上游失败）的Astra MAP为0.841222、Top1为89.75%；原100条分别为0.764941、82%。该结果是教师质量，不是已训练学生的成绩，也不是新的盲测结论。

新增399次有效API响应，输入3,409,436、输出173,069 tokens；新增阶段墙钟51.90分钟。曾遇1次429并发限制，自动降到2并发后重试成功，未增加无效教师标签。按官方价的新增名义参考约$42.75，连同原100条累计参考约$52.99；服务商实际账单未知。

复核检查了1500个来源哈希、200个缓存原件、499个API响应和1500组方法—报告指标；JSON/JSONL往返读取、排序映射、失败掩码与333/167划分均通过。凭据扫描通过。

新请求最多4并发，遇到429自动降到2并发。模型输入参数与100条试验一致，调度并发不进入请求内容。最多一次排列纠正；连接、配额、认证和身份错误不会静默记作模型失败。传输重试有单独日志与次数上限。

## 交付格式

结果根目录：`results/astra_reranking/20261128_teacher500_v1/`。

[完整数据包](../results/astra_reranking/20261128_teacher500_v1/astra_teacher500_dataset.zip) · [全部500条JSONL](../results/astra_reranking/20261128_teacher500_v1/distillation_dataset/teacher_records500.jsonl) · [训练数据](../results/astra_reranking/20261128_teacher500_v1/distillation_dataset/data/train.jsonl) · [开发数据](../results/astra_reranking/20261128_teacher500_v1/distillation_dataset/data/validation.jsonl) · [数据清单](../results/astra_reranking/20261128_teacher500_v1/distillation_dataset/manifest.json)

- `distillation_dataset/teacher_records500.jsonl`：500条记录，包含报告、候选代码、教师前十排序、简短解释、真实标签与来源校验信息。
- `distillation_dataset/data/train.json`及`.jsonl`：沿用333条训练报告。
- `distillation_dataset/data/validation.json`及`.jsonl`：沿用167条开发报告，项目与训练集隔离。
- `distillation_dataset/failed_records.jsonl`：无有效教师目标的记录。
- `distillation_dataset/manifest.json`：有效性、可训练数量、项目分布及全部导出文件校验和。
- `cases/`：原始请求、响应与结果；`independent_audit.json`：独立复核。

教师只评价固定前十。继承的第11名及后续名次不作为Astra监督。`teacher_ranks`为对应基线候选顺序的零基位置映射。`teacher.valid`/`teacher_ok`仅表示输出完整且来源通过校验，不保证预测正确；模型简短解释也不等于经过事实核验的修复依据。

真实标签、教师次序和质量标记用于损失或评价，不能拼进模型输入。训练/开发划分不会因教师结果好坏改变。训练报告中有正负候选的数量低于333；派生排序对不当作独立报告。当前500条均有历史观察，不能重新切一份后宣称全新盲测。

## 执行与费用

```bash
.venv/bin/python scripts/experiments/build_astra_teacher500.py prepare
.venv/bin/python scripts/experiments/build_astra_teacher500.py run
.venv/bin/python scripts/analysis/export_astra_teacher500.py
```

`status.json`和`run.log`记录完成状态；`report.md`、`comparison.csv`和`cost.json`给出原100条、新增400条、全500条的教师对照与用量，新请求和复用请求分开核算。官方价格只作名义参考，当前转发服务实际账单未知。
