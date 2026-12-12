# IGSIL 文件级 Java 适配：Bench4BL 9459 条

**当前范围：按用户最新要求只做冒烟，不启动全量。** 真实模型已完成CSV、CODEC、Spring AMQP各1条，共3／3成功；原始查询、源码候选、完整标签和@5／@10指标独立复算通过。模型服务已退出；详情见[本轮记录](bench4bl-external-20261203.md)。

本轮复用既有 IGSIL/CoSIL 的作者文件级流程和本地模型，独立适配 Bench4BL。配置为 `configs/experiments/igsil_full_bench4bl_20261203.json`，入口为 `scripts/retrieval/run_igsil_bench4bl.py`，实现为 `src/bug_localization/igsil_bench4bl.py`。原 SWE 实现、配置和作者源码没有改动。准备时尚未调用真实模型；GPU 服务及正式运行由共同调度器负责。

## 固定协议

- 范围：`bench4bl_formatted/test` 全部 9,459 条、46 项目，原数据行顺序；共同清单为 `results/bench4bl_external/20261203_v1/selection.json`，SHA256 `8113db18ec3d0e763f15040b6758e1b65eff6d476263b3b19b255989719a21c1`。
- 查询：原始标题、换行、正文；候选使用共同 Java 文件与排除规则，保留测试文件。全部原始标签保留，不因源码中无法映射而删除报告或标签。
- 源码：Bench4BL 作者发布版本，沿用 `bench4bl_release` 本地提供器；`before_fix_sha` 在此代表发布提交，不能称为逐缺陷修复前快照。
- 作者版本：`0568e423735b399d5b089996961fea9ae142e4c7`，`CoSIL.file_localize_with_g` 文件级候选选择、格式修复、导入关系反思及排序顺序保持不变。不执行函数级搜索，因此称“文件级 Java 适配”，不能称作者完整端到端原样复现。
- 模型：此前 SWE 运行的 Qwen2.5-Coder-7B-Instruct Q4_K_M，GGUF SHA256 `46caa6175bbef0b12ffe552f702fb3949cb72c11acc29fdc935e10640b57f5a9`；32,768 上下文，最多输出 2,048 token，seed 42，沿用作者此阶段温度 0。服务默认参数、单 slot、类型、构建信息与此前运行比对；模型及 tokenizer 校验。
- 输出：作者有序前五文件，不补第六至第十项，同时保存 @5、@10。失败仍计入全量分母，pending 存在时不产生全量主成绩。上下文溢出或输出截断按失败记录，不偷偷截断提示。

## Java 适配的具体边界

原作者代码只展示 Python 文件，只接受 `.py` 答案，三处文件提示中的示例也是 Python。独立适配层在进程中复制文件级方法的全局变量，使目录展示保留 Java 文件及含点目录，答案解析接受 `.java`，三处提示只更换示例路径和后缀。其他提示内容和流程不变，作者源码磁盘文件不修改。

文件级方法只用路径和 import，不需要类或方法定位；结构中的 `classes/functions` 为空，源码文本完整保留。使用本项目已有 Tree-sitter Java 语法提取原始 import 声明，包括缩进、static、多行写法，排除注释与字符串中的伪 import；不引入依赖图推断或额外候选检索。

作者原反思提示中的 “Do not include test files” 保留，因此模型仍有不推荐测试文件的偏好。共同候选仍含测试文件，此偏好是既有方法提示的一部分，不按标签改变候选。模型量化/本地后端及作者许可边界仍见 [既有 IGSIL 说明](igsil-baseline.md)。

## 调度与恢复

根调度器先在 GPU 1 启动原 llama.cpp 构建、原 GGUF、端口 8098、别名 `igsil-qwen25-coder-7b`、32,768 上下文和单 slot。客户端只连接本机服务，不启动 GPU、不访问外部模型 API。

```bash
# 共用三项目冒烟清单，CSV、CODEC、Spring AMQP 各首条。
CUDA_VISIBLE_DEVICES='' .venv/bin/python -u scripts/retrieval/run_igsil_bench4bl.py \
  --selection results/bench4bl_external/20261203_v1/smoke_selection.json \
  --output results/bench4bl_external/20261203_v1/smoke/igsil

# 正式全量；同一命令再次执行即校验后续跑。
CUDA_VISIBLE_DEVICES='' .venv/bin/python -u scripts/retrieval/run_igsil_bench4bl.py \
  --output results/bench4bl_external/20261203_v1/igsil
```

`protocol.json` 冻结清单、候选/查询配置、模型、tokenizer、服务参数、相关实现校验值和 Java 解析器版本。恢复时协议必须完全一致，逐条核对已保存身份及调用/结果文件校验值；已完成成功或方法失败均原样保留。中断未完成的报告会创建新的 `attempt_*`，旧调用不覆盖。`completed.json` 保存完成记录，`samples.json` 与 `summary.json` 可重建。

源码、候选、结构或完整性校验错误，以及连接失败、HTTP 5xx 等服务故障，均停止运行并保留本条为 pending；只记录 `infrastructure_error.json`，不写 `completed.json`，不污染失败分母。仅明确上下文超限、生成长度截断、空/非法排名或超过五项等已完成的方法行为失败计零。HTTP 400 也只有响应明确表示上下文超限时才计为方法失败，其余请求错误停止并保留 pending。

准备验证：11 项既有及新增测试通过，包含实际作者文件级两阶段流程配合模拟回复、Java import 反思、候选与答案顺序、失败分母和恢复校验；模拟源码、候选、结构、连接及 HTTP 503 故障，确认本条均保持 pending。实际共同清单核对为 9,459 条/46 项目；三条冒烟源码中 Java 候选分别为 25、39、196 个，解析到 import 声明 236、105、1,589 条。此处是离线兼容性检查，真实模型结果以调度产生的各输出目录为准。
