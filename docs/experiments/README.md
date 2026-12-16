# CS336 Assignment 1 · 任务位置、正确性与实验结果

[项目首页](../../README.md) · [课程任务与 PDF 对照](../pdf_interfaces.md) · [训练配置](../../configs/README.md) · [M4 报告](m4/report.md) · [M5 报告](m5/report.md)

代码沿用课程起点 `3b96687` 的接口。M1–M4 的 28 个必做计算任务在 `34a8e34` 完成。下表中的行号指向实现所在的函数或计算段。M1 文件位于 `tokenizer_lab_code/`，M2 位于 `transformer_lab_code/`，M3 和 M4 的训练部分位于 `training_lab_code/`，生成部分位于 `generation_lab_code/`。M5 使用已有模型和训练开关，分别比较精度与归一化。全部测试由[课程验收入口](../../lab_tools/check.py)收集。

| 阶段 | 本阶段新增测试 | 累计通过 | 主要验证内容 |
|---|---:|---:|---|
| [M1](#m1) | 49 | 49/49 | 字节级 BPE、编解码与文件接口 |
| [M2](#m2) | 19 | 68/68 | 参考数值、形状、因果性与反向传播 |
| [M3](#m3) | 9 | 77/77 | 交叉熵梯度、AdamW、日程与裁剪 |
| [M4](#m4) | 9 | 86/86 | 训练、采样、断点恢复与生成 |
| [M5](#m5) | 5 | 91/91 | 四种模型开关的梯度及拒绝未完成运行 |

## M1

**字节级 BPE** · [课程要求](../m1_tokenizer.md) · [训练测试](../../tokenizer_lab_tests/test_naive.py) · [编解码测试](../../tokenizer_lab_tests/test_tokenizer.py)

| 任务 | 实现位置 | 正确性证据 |
|---|---|---|
| A1 加权计数 | [naive.py L7–21](../../tokenizer_lab_code/naive.py#L7-L21) · `count_pairs` | `aaa` 有两个重叠位置，出现 3 次时对 `aa` 贡献 6 |
| A2 选择字节对 | [naive.py L25–32](../../tokenizer_lab_code/naive.py#L25-L32) · `select_pair` | 频次相同按 bytes 元组取较大者，交换插入顺序结果一致 |
| A3 非重叠合并 | [naive.py L35–53](../../tokenizer_lab_code/naive.py#L35-L53) · `merge_sequence` | 从左向右合并，`aaa → (aa,a)`，`aaaa → (aa,aa)` |
| A4 登记合并 | [naive.py L56–63](../../tokenizer_lab_code/naive.py#L56-L63) · `record_merge` | 已有词条复用 ID，规则仍按轮次追加 |
| C1 编码 | [tokenizer.py L55–71](../../tokenizer_lab_code/tokenizer.py#L55-L71) · `Tokenizer.encode_pretoken` | 交换 `ab` 与 `bc` 的训练排名后，`abc` 分别得到 `[256,99]` 和 `[97,257]` |
| C2 解码 | [tokenizer.py L84–92](../../tokenizer_lab_code/tokenizer.py#L84-L92) · `Tokenizer.decode` | 先拼接字节再解码，分成 4 个字节的 `🙂` 能完整还原 |

在 [tiny.txt](../../tokenizer_lab_data/tiny.txt) 上得到 31 种预分词片段。首轮合并 `h + e`，频次 10。最终词表由 256 个单字节、1 个特殊标记和 23 个新词条组成。9 条样例均可往返。`he` 的正确编码为 `[257]`，直接输出 `[104,101]` 也能还原原文，因此需要另测编码顺序。B1–B3 增量训练为选做，未实现。

## M2

**Transformer** · [课程要求](../m2_transformer.md) · [数值对照](../../tests/test_model.py) · [行为验证](../../milestone_tests/test_m2.py) · [公开接口](../../milestone_tests/test_pdf_m2.py)

| 任务 | 实现位置 | 正确性证据 |
|---|---|---|
| T1 Linear | [layers.py L32–34](../../transformer_lab_code/layers.py#L32-L34) · `Linear.forward` | 无偏置投影保留前导维度，`[2,3,8] → [2,3,4]` |
| T2 Embedding | [layers.py L55–57](../../transformer_lab_code/layers.py#L55-L57) · `Embedding.forward` | 用整数 ID 查表，`[2,3] → [2,3,8]` |
| T3 RMSNorm | [layers.py L69–81](../../transformer_lab_code/layers.py#L69-L81) · `RMSNorm.forward` | 在 FP32 计算均方，输入全为 300 时返回有限的 FP16 输出 |
| T4 SiLU | [layers.py L84–88](../../transformer_lab_code/layers.py#L84-L88) · `silu` | 逐元素计算 `x·σ(x)`，通过 PyTorch 参考值对照 |
| T5 SwiGLU | [layers.py L104–111](../../transformer_lab_code/layers.py#L104-L111) · `SwiGLU.forward` | 两路上投影做门控乘法，下投影恢复模型宽度，通过数值快照 |
| T6 Softmax | [layers.py L114–126](../../transformer_lab_code/layers.py#L114-L126) · `softmax` | 沿指定轴减最大值，轴 0、1、−1 上均通过稳定性检查 |
| T7 缩放点积注意力 | [attention.py L14–26](../../transformer_lab_code/attention.py#L14-L26) · `scaled_dot_product_attention` | Q、K 全零时只在可见位置取均值，第三行得到 `(4,6)` |
| T8 RoPE | [attention.py L40–55](../../transformer_lab_code/attention.py#L40-L55) · `RotaryPositionalEmbedding.forward` | 位置 0 的误差为 0，平方范数最大绝对差约 9.54 × 10⁻⁷ |
| T9 因果掩码 | [attention.py L58–65](../../transformer_lab_code/attention.py#L58-L65) · `causal_mask` | 允许当前位置及过去位置，长度 3 的下三角掩码逐项匹配 |
| T10 Transformer Block | [model.py L70–80](../../transformer_lab_code/model.py#L70-L80) · `TransformerBlock.forward` | 两段 pre-norm 残差依次更新，输出通过 block 数值对照 |
| T11 Transformer LM | [model.py L108–121](../../transformer_lab_code/model.py#L108-L121) · `TransformerLM.forward` | 输出未归一化分数，完整、截短两种输入均通过测试 |

种子 17 的微型模型有 6,224 个参数。把两条长度 8 的输入各自最后 3 个 ID 加 1 后对 32 取模，前 5 个位置的 logits 最大绝对差为 **0**，后 3 个位置为 2.87302。前缀单独运行时最大绝对差为 5.96 × 10⁻⁷。对 logits 的平方均值反传后，21/21 个参数张量的梯度均存在且有限。

课程默认模型参数量为 `2VD + L(4D² + 3DF + 2D) + D = 8,333,568`，与参数枚举结果一致。微批量 8、上下文 256 时，四个 block 与输出层一次前向的主要矩阵乘法约为 25.79 GFLOPs。

## M3

**损失与优化** · [课程要求](../m3_optimization.md) · [边界测试](../../milestone_tests/test_m3.py) · [优化器对照](../../tests/test_optimizer.py) · [CPU 实验](../../lab_tools/toy_optimization.py)

| 任务 | 实现位置 | 正确性证据 |
|---|---|---|
| O1 稳定交叉熵 | [losses.py L6–28](../../training_lab_code/losses.py#L6-L28) · `cross_entropy` | 在量级 10,000 的正负 logits 上，损失 1.40760589，梯度相对参考实现的最大绝对差为 2.98 × 10⁻⁸ |
| O2 一阶矩与二阶矩 | [optimizer.py L40–45](../../training_lab_code/optimizer.py#L40-L45) · `AdamW.step` | 初始矩为 0、梯度为 2、β 为 0.9 和 0.99 时，第一步得到 0.2 和 0.04 |
| O3 AdamW 参数更新 | [optimizer.py L46–52](../../training_lab_code/optimizer.py#L46-L52) · `AdamW.step` | 学习率 0.1、ε 为 0.01、衰减 0.2 时，参数从 1 更新至 0.88476193，手算为 0.88476190 |
| O4 预热与余弦衰减 | [optimizer.py L56–70](../../training_lab_code/optimizer.py#L56-L70) · `cosine_schedule` | 步号 0、10、55、100 分别得到 0、0.001、0.00055、0.0001，零预热时直接取峰值 |
| O5 全局梯度裁剪 | [optimizer.py L74–102](../../training_lab_code/optimizer.py#L74-L102) · `clip_gradients` | `[3,4]` 的全局范数从 5 降至 2.49999952，方向余弦为 1 |

种子 0 的 SGD 实验使用 `mean(W²)` 与步长 `η₀/√k`。初始学习率 1、10、100、1,000 的第 10 条损失分别为 21.739874、3.530750、2.314 × 10⁻²³ 和 2.435 × 10¹⁸。学习率 100 在这道二次目标上第 4 次更新的理论缩放系数恰为 0。另一个 AdamW 目标在 100 条记录间从 6.243297 降至 0.003997。两个实验均在每次更新前记录损失。

## M4

**训练与生成** · [课程要求](../m4_training.md) · [端到端测试](../../milestone_tests/test_m4.py) · [过拟合与恢复数据](m4/verification.json) · [完整报告与生成原文](m4/report.md)

| 任务 | 实现位置 | 正确性证据 |
|---|---|---|
| S1 输入与目标 | [data.py L11–40](../../training_lab_code/data.py#L11-L40) · `get_batch` | 起点为 0、长度为 3 时，整数序列的输入为 `[0,1,2]`，目标为 `[1,2,3]` |
| S2 梯度累积与更新 | [student.py L16–37](../../training_lab_code/student.py#L16-L37) · `train_step` | 同初值整批与两次等大微批次累积，连续两次更新后最大参数绝对差为 1.49 × 10⁻⁸ |
| S3 验证加权 | [student.py L39–50](../../training_lab_code/student.py#L39-L50) · `weighted_validation_loss` | 两批平均损失为 2、8，目标数为 6、2 时得到 3.5 |
| G1 最后位置分数 | [sampling.py L8–10](../../generation_lab_code/sampling.py#L8-L10) · `last_logits` | 对形状 `[2,3,4]` 的输入只取最后一个位置，得到 `[2,4]` |
| G2 温度缩放 | [sampling.py L13–21](../../generation_lab_code/sampling.py#L13-L21) · `temperature_probabilities` | 分数 `[0,2,-2]` 在温度 2 时得到 `[0.2447,0.6652,0.0900]`，与参考 softmax 一致 |
| G3 核采样 | [sampling.py L24–34](../../generation_lab_code/sampling.py#L24-L34) · `nucleus_keep` | `[0.60,0.25,0.15]` 在 top-p 为 0.7 时保留前两项，0.6 时只保留第一项 |

固定批次过拟合 100 步，损失从 9.225723 降至 0.000894。连续更新 6 步和第 3 步保存后恢复再更新 3 步，后三步损失逐项一致，最终参数最大绝对差为 0。[验证脚本](../../lab_tools/verify_training.py)和[生成循环](../../generation_lab_code/sampling.py#L52-L70)均为课程框架提供。

[短训练配置](../../configs/m4_pilot.json)在 Mac CPU 以 FP32 运行，10 步暂停后恢复至 500 步，共处理 4,096,000 个训练 token。验证交叉熵从 9.2222 降至 2.7962，末次困惑度 16.38，累计 311.73 秒。用 `Once upon a time` 生成 128 个新 token，出现人物切换和情节跳跃，达到上限时未生成 EOS。

![M4 验证损失随累计训练量下降](m4/curve.svg)

## M5

**优化研究** · [课程要求](../m5_experiments.md) · [配置索引](../../configs/README.md) · [开关与清单测试](../../milestone_tests/test_m5.py) · [综合报告及四段生成原文](m5/report.md)

| 研究问题 | 基线与候选 | 框架入口与控制条件 |
|---|---|---|
| BF16 能否改善效率 | [FP32](../../configs/m5_baseline.json) → [BF16](../../configs/m5_bf16.json) | [student.py L8–13](../../training_lab_code/student.py#L8-L13) · `forward_loss`，只变更 `training.precision`，每次 5,000 步 |
| 移除 RMSNorm 的影响 | [保留](../../configs/m5_rmsnorm_3500.json) → [关闭](../../configs/m5_no_norm_3500.json) | [每层两处](../../transformer_lab_code/model.py#L65-L66)与[最终归一化](../../transformer_lab_code/model.py#L102)，只变更 `model.use_norm`，每次 3,500 步 |

两组都在同一台 RTX 4090 上运行。种子为 42，每步 8,192 个训练 token，每 100 步验证 131,072 个目标。预热 100 步，学习率日程保持 5,000 步。下表比较同一组内相同训练量的终点，耗时包含初始化、验证和保存。显存为 PyTorch 峰值分配量。

| 运行 | 参数量 | 训练 token | 末步训练损失 | 验证损失 | 困惑度 | 秒 | tokens/s | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 8,333,568 | 40,960,000 | 1.74932 | 1.92347 | 6.8447 | 546.25 | 74,984 | 754.55 |
| BF16 | 8,333,568 | 40,960,000 | 1.75120 | 1.92389 | 6.8475 | 613.77 | 66,735 | 723.47 |
| 保留 RMSNorm | 8,333,568 | 28,672,000 | 1.87891 | 1.96764 | 7.1538 | 371.81 | 77,114 | 754.55 |
| 移除 RMSNorm | 8,331,264 | 28,672,000 | 1.91773 | 2.03723 | 7.6694 | 290.61 | 98,663 | 718.20 |

**混合精度**　BF16 节省 31.08 MiB，吞吐量下降 11.00%，验证损失增加 0.00042。两组评估前向也使用各自精度。单个种子无法证明质量等效。[训练量曲线](m5/curve.svg) · [时间曲线](m5/time_curve.svg) · [各验证点差值](m5/difference.svg) · [配置与权重核验](m5/audit.json)

**归一化**　去掉 9 处 RMSNorm 后，吞吐量提高 27.94%，验证困惑度上升 7.21%。从第 300 步起到第 3,500 步，连续 33 个验证点的损失都高于基线。[时间曲线](m5/norm3500/time_curve.svg) · [差值曲线](m5/norm3500/difference.svg) · [配置与权重核验](m5/norm3500/audit.json)

![保留和移除 RMSNorm 的验证损失随累计训练量变化](m5/norm3500/curve.svg)

**失败记录**　[首次关闭 RMSNorm](../../configs/m5_no_norm.json)的运行原定 5,000 步，完成 3,583 次更新后，下一步触发[非有限梯度保护](rmsnorm/failure.json)。依据最后可用的 checkpoint，事后选定 3,500 步作为补跑预算。两组均从头初始化，保存的前缀损失与原运行一致。此次复核无法证明更长训练稳定。[原始中断分析](rmsnorm/report.md) · [补跑计划](m5/norm3500/plan.md)

M4、M5 使用自制 TinyStoriesV2-GPT4 子集和 10K 分词器。课程是否接受该替代方案仍待确认。数据标识与评估范围详见[数据清单](m5/manifest.json)和[实验报告](m5/report.md)。

## 实验产物验收

在依赖已安装的项目根目录运行。第一个命令检查累计代码测试，后三个命令复核本次实际运行的清单，需要原始运行目录、日志与权重。

```sh
uv run --no-sync python -m lab_tools.check m5
uv run --no-sync python -m lab_tools.check m4 --submission var/m4_local/m4_submission/submission.json
uv run --no-sync python -m lab_tools.check m5 --submission var/m5_formal_20261216_0928/m5_submission/submission.json
uv run --no-sync python -m lab_tools.check m5 --submission var/m5_norm3500_20261216_1012/m5_submission/submission.json
```

两份 M5 清单各自包含一组完整的基线与候选。100 步试跑与中止运行单独保留。两次 91 项测试使用同一套用例，不重复累计。
