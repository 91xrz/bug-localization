# RGHR 的冻结 C 回放与增量补算

本轮只改变 B 的文件分数和排序，保留 Q0 的块序。C 使用冻结包 `full_distilled_0p6b_20261204_v1`。两个种子 20261203、20261204 的 Max 和 Joint 一一配对，分别打分后对指标取算术平均。训练集结果只用于核对流程，开发集曾参与两阶段选模。探索阶段只接受 `pilot`、`train`、`validation`。确认阶段另需外部冻结锁及独立摘要。

## 输入、计算与隔离

从 `results/rghr/v1/rankings/<run>/<position>.json` 读取 B、AB 文件列表及初排先验。每个报告用四位位置编号。先将 B0 的 AB 顺序和文件先验与冻结输入逐项比较，先验最大允许绝对差为 1e−12。候选增删后仍保留原预算。脚本只接收上游已通过 B/AB 审计的排名，不重复计算 E。C 的查询直接沿用冻结包保存的原报告可见文本。模型输入中没有生成文本、检索分数和标签。

1. 先校验注册定义、冻结包清单、包内运行代码和模型、所选划分、实际读取的每份输入与预测的 SHA256。逐块分来自同种子 `max_only`，联合分来自 `full_distilled`。核验原 Max 批次顺序、Joint 包摘要、重放名次和各项原指标。不读基座 Joint 分缓存。
2. 同一批候选沿用原选块。新文件从同一快照的 S0、H0 排名取 A 最优块，按 Q0 顺序去重补到最多三块。检查 AST64 的路径、字节范围、父节点和文本构成的块摘要。联合文档仍由冻结函数按块 ID 排序生成。
3. 为控制 BF16 批次与填充影响，保留留存块的物理位置。将新增块依新 AB 顺序填入空位，溢出的块放在尾部，剩余空位从尾部移入留存块填补。物理位置只控制推理组批。Max 按原始 logit 差的最大值排序，同分保留新 AB 顺序。
4. Max 每批 16 块，Joint 每批 8 个文件。仅当模型、种子、报告、同位置整批代码内容与顺序一致时复用。任一成员变更则整批重算，包括同批未改动的成员。Joint 重新按各自的 Max 前十生成批次。补算时延迟加载冻结 BF16、SDPA 学生，进程内常驻。Max 与 Joint 上限分别为 1536 和 4096 tokens。
5. 对新 Max 前十重算 `0.75 z + 0.25 u + 4 p`，同分沿用 Max 顺序，第 11 名起保留 Max 尾部。每种子的失败计零，指标按全部修复文件作分母。超长输入记录为对应阶段的失败。缓存错配、显存不足、供数中断等保留待处理记录，不出具全量成绩。开发和训练的冻结上游均成功。确认阶段的已知上游生成失败保留空候选，两种子均记零。共同成功样本另计。

## 已执行的基线核验

以下命令在仓库根目录运行。首次先对开发集前三条做链路检查，再跑全量。复跑保留已有逐例及原耗时。审计重建输入，复核保存分数的批次来源、每个文件与块的对应关系、名次、指标和汇总。对新增学生分，审计只复算评分公式，不加载 GPU 重做数值推理。

```bash
.venv/bin/python -B scripts/experiments/rghr_rerank.py --split validation --limit 3
for split in validation train pilot; do
  .venv/bin/python -B scripts/experiments/rghr_rerank.py --split "$split"
  .venv/bin/python -B scripts/experiments/rghr_rerank.py --split "$split" --audit
done
.venv/bin/python -B -m unittest discover -s tests -p 'test_rghr_rerank.py' -v
```

| 范围 | 例数 | ABC MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Top50 | MeanRecall@10 | MeanRecall@50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 训练分层子样本 | 96 | .788764 | .881045 | .838542 | .927083 | .963542 | .989583 | .885417 | .944792 |
| 训练 | 600 | .740882 | .820583 | .741667 | .925000 | .958333 | .981667 | .883260 | .945247 |
| 开发 | 400 | .691302 | .769191 | .680000 | .885000 | .920000 | .967500 | .845870 | .921846 |

开发集分种子 MAP 为 .692155 和 .690448。400 条报告共回放 109,630 份逐块分和 8,000 份联合分，训练集分别为 163,856 和 12,000 份。两组逐例排序与冻结结果一致，指标最大绝对残差为 0。三个范围均无失败，无新增模型推理。首次全量命令墙钟耗时依次约 8.5、8.1 和 3.0 秒，开发集前 3 例已预跑。该耗时反映当前机器的回放与写盘成本。每例记录的 `cost.seconds` 不含进程级清单及模型校验、结果落盘和汇总。历史复用 tokens 与新推理 tokens 分开计数。

## 新方案复现接口

在上游生成对应排名后，对每个实际入围方法传入 `RUN`、`METHOD` 和设备号。默认 `--device replay` 只允许精确回放。遇到缺失批次会保留进度并停止，换用 CUDA 后可从同一位置继续。若需确认预跑前若干条，指定 `--limit N`，仅生成带 `firstN` 后缀的汇总。

```bash
.venv/bin/python -B scripts/experiments/rghr_rerank.py --run "$RUN" --method "$METHOD" --split validation --device cuda:1
.venv/bin/python -B scripts/experiments/rghr_rerank.py --run "$RUN" --method "$METHOD" --split validation --audit
```

各次结果在 `results/rghr/v1/rerank/<run>/<method>/<split>/`。B0 回放位于 `frozen/B0` 下。每个 `cases/NNNN.json` 保存 `seeds["20261203"]` 和 `seeds["20261204"]`，内含 `ABC`、`Max`、`chunk_scores`、`joint_scores`、`metrics` 和 `cost`。外层指标为双种子平均。每条结果有 SHA256 封印，断点复用时核对上游文件、划分和冻结清单。配对分析将双种子平均差作为一个报告观测。汇总见 `summary.json` 和 `audit.json`。失败及待处理原因分开记录。

## 已执行的新增方案与成本

训练子样本的 `roles2/R_path@0.5` 改变 72/96 个 AB 文件集合，双种子平均 ABC MAP@10 为 .792962，比 B0 高 .004198。6 例提高，90 例持平，0 例下降。Top1 从 .838542 升至 .848958，Top10、Top50 及两个 Recall 均持平。共补算 3,454 个 Max 块和 248 个 Joint 包。总墙钟 252.24 秒，含首次装载的推理耗时 76.40 秒，峰值已分配显存 5,078 MiB。该子样本用于探索。8 个 AP 发生变化的报告与种子组合中，有 7 个的 Max 头十顺序及对应学生分完全相同，可以将这些组合的变化归于先验项。

开发集的 `roles2/R_path@0.5` 改变 280/400 个 AB 文件集合。双种子平均 ABC MAP@10 .703251，比冻结 B0 高 .011949，Top1 .6975，Top10 .92，Top50 .9675，MeanRecall@50 .922263。逐报告 49 胜、348 平、3 负。项目内分层配对 95% 区间为 [.007113, .017695]。补算 13,070 个 Max 块和 690 个 Joint 包，推理含载入 285.38 秒，峰值已分配显存 5,064 MiB。共 630/800 个报告与种子组合保持相同 Max 头十顺序、逐文件 Max 与 Joint 原始分，这些组合对总体 MAP@10 增量贡献 .009478。其余组合有多项因素同时改变，包括重组批次可能引起的 BF16 数值差异，不将其归为单一因素。

```bash
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python -B -u scripts/experiments/rghr_rerank.py --run roles2 --method R_path@0.5 --split pilot --device cuda:0
.venv/bin/python -B -u scripts/experiments/rghr_rerank.py --run roles2 --method R_path@0.5 --split pilot --audit
.venv/bin/python -B -u scripts/experiments/rghr_prefetch.py --run roles2 --method R_path@0.5 --split validation --workers 3
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python -B -u scripts/experiments/rghr_rerank.py --run roles2 --method R_path@0.5 --split validation --device cuda:0
.venv/bin/python -B -u scripts/experiments/rghr_rerank.py --run roles2 --method R_path@0.5 --split validation --audit
```

开发首次运行时，预取进程在 GPU 进程之后才启动。二者写入 0901 同一新增块缓存的请求重合，防覆盖检查使 GPU 作业停止。两个文件 SHA256 均为 `9167abe47c2e01649d70cd4d98a930d38f537b6b58aea22cba5d1e9cb903748e`。已保留异常记录，从第 155 条续跑并核验全部 400 条，失败数为零。上述复现命令已按先预取、后补算排列。并行预取允许与 B 排名同时运行，GPU 调度等到 `prefetch.json` 全部写出再启动。

后续的 `controlled1` 开发对照使用 `NoF` 和 `P90`。前者固定 B50 集合，用测试文件角色和调用入边上的逻辑信号调整分数。后者只用测试角色降权。二者分别改变 392 和 357 个 AB 集合。预取 1,544 和 1,201 个新文件，三进程墙钟分别为 192.52 和 97.16 秒。新增文档缓存由检索结果身份、候选路径和块选择策略共同标识。新学生批次缓存按整个冻结包摘要、学生配置、种子、阶段、完整报告查询及有序批次计算 SHA256，`mode` 为 `cached`。所有新旧候选均按同样的组批及评分规则处理。

```bash
for method in NoF P90; do
  .venv/bin/python -B -u scripts/experiments/rghr_prefetch.py --run controlled1 --method "$method" --split validation --workers 3
  CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python -B -u scripts/experiments/rghr_rerank.py --run controlled1 --method "$method" --split validation --device cuda:0
  .venv/bin/python -B -u scripts/experiments/rghr_rerank.py --run controlled1 --method "$method" --split validation --audit
done
.venv/bin/python -B scripts/analysis/rghr_c_attribution.py
```

实际使用第二张同型号卡加速，P90 预取结束后，在 NoF 主进程运行期间另用 `CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 .venv/bin/python -B -u scripts/experiments/rghr_follow.py` 逐例跟随已封印的 NoF 记录。主进程随后复核 P90 进度并完成余下样本。上述串行命令不要求第二张卡。

## 确认阶段的保护

确认阶段 `--split test` 只接受 `--lock` 和 `--lock-sha256` 指向的单一方案与冻结 B0，禁止子集、部分汇总和方法扫描。需核对包内原划分、源码身份、方法、上游排名协议、清单和每条记录。CPU 预取可随上游逐例结果完成而推进。独立调度脚本 `rghr_dual.py` 等待完整预取，按报告分组，同一查询固定到同一卡，每条报告仍在该卡独立完成两种子。它使用空闲显存至少 8,192 MiB 的设备，只有一张满足时自动单卡，两张均不足时等待。所有逐例结果按原清单顺序重放汇总及审计。使用 `--check-only` 可在 CPU 检查预取身份及现有进度。预取和调度均不会自行冻结方法。

## 三组开发对照的最终结果

B0、路径降权 50%（R_path）、路径降权 90%（P90）、路径降权 90% 加逻辑与入边支持（NoF）在相同 400 条开发报告上各使用同一对冻结学生。四组均无失败。每个新方案预取的报告身份、输入摘要和候选文件与实际评分逐例核对一致，冻结分数回放最大残差为 0。

| 方案 | MAP@10 | MRR@10 | Top1 | Top5 | Top10 | Top50 | MeanRecall@10 | MeanRecall@50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | .691302 | .769191 | .680000 | .885000 | .920000 | .967500 | .845870 | .921846 |
| R_path@0.5 | .703251 | .781001 | .697500 | .890000 | .920000 | .967500 | .846000 | .922263 |
| P90 | .711623 | .788102 | .706250 | .892500 | .921250 | .967500 | .846070 | .922419 |
| NoF | .710087 | .786169 | .702500 | .895000 | .920000 | .970000 | .845454 | .927090 |

NoF 相对 B0 的 MAP@10 增量为 .018785，项目宏平均增量 .023352，去掉最大正收益后增量 .017579。Max 头十顺序及其逐文件 z、u 完全相同的观测贡献 .011513。P90 的这一部分贡献 .012701。开发集 ABC 的点估计以 P90 较高，P90 比 NoF 高 .001536，区间跨零。NoF 在候选覆盖上占优，MeanRecall@50 比 P90 高 .004671。现有结果支持测试文件角色降权这一对照的重要性，无法证明额外的逻辑与入边支持提高了最终 ABC 排序，也无法证明两者等效。

以下六个 MAP@10 对照为同一 Holm 校正族，按报告平均两种子的 AP 后作差，以种子 20261215 做 20,000 次项目内分层配对 Bootstrap 和双侧配对随机化检验。开发集反复使用，所有区间和检验均为探索性结果，未涵盖全部上游方法搜索。原始分解与区间见 `results/rghr/v1/rerank/validation_contrasts.json`。

| 前者减后者 | ΔMAP@10 | 项目内配对 95% 区间 | Holm p | 胜／平／负 |
|---|---:|---:|---:|---:|
| R_path − B0 | +.011949 | [.007113, .017695] | .000300 | 49／348／3 |
| NoF − B0 | +.018785 | [.011768, .026775] | .000300 | 64／326／10 |
| P90 − B0 | +.020321 | [.013545, .028146] | .000300 | 62／334／4 |
| NoF − R_path | +.006836 | [.002625, .011642] | .003700 | 39／351／10 |
| P90 − R_path | +.008372 | [.004703, .012843] | .000300 | 35／364／1 |
| P90 − NoF | +.001536 | [−.000055, .003650] | .116344 | 14／376／10 |

| 方法 | 新补 Max 块 | 新补 Joint 包 | 跨方法命中 Max／Joint | 新输入 tokens 共计 | 推理及装载秒数 | 峰值已分配 MiB |
|---|---:|---:|---:|---:|---:|---:|
| R_path@0.5 | 13,070 | 690 | 0／0 | 9,082,141 | 285.38 | 5,064 |
| NoF | 32,268 | 1,664 | 1,228／352 | 21,994,822 | 585.96 | 5,062 |
| P90 | 20,032 | 426 | 7,604／1,350 | 12,787,257 | 367.02 | 5,062 |

补算成本依赖执行顺序。P90 可复用 NoF 和早先方案中完全相同的学生批次，不能直接用表中差值估计两种算法从头在线运行的成本。每次完整 C 的逻辑预算不变。按两个种子计算每轮均约 11 万份 Max 块分和 8,000 份 Joint 文件分。
