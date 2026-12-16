# M4 实验记录 · TinyStories 本地短训练

使用自制 TinyStoriesV2-GPT4 子集完成 500 次更新，累计 4,096,000 个训练 Token。固定验证窗口上的交叉熵从 9.2222 降至 2.7962，最终困惑度为 16.38。这是单次 CPU FP32 实验，课程是否允许这套备用数据仍待确认。未使用平台统一词表，结果仅在本数据与评估协议下解释。

## 运行条件

- 代码版本为 `34a8e34e312954b0366f728ba09a213813eff75f`，复用现有 M1–M4 实现。训练代码 SHA-256 为 `3f62e9b28a37ecaa67c67d6b1110bf4fff55521bb747f77c7529cfe578af2a6f`。
- Apple M5，16 GiB，macOS ARM64，Python 3.12.16，PyTorch 2.11.0，CPU 4 线程，随机种子 42。CUDA 峰值显存不适用。
- 按 `configs/m4_pilot.json` 运行，保持课程短训练示例的 500 步日程。Transformer 共 8,333,568 个参数，4 层、8 头，宽度 256，前馈维度 704，上下文长度 256。使用 RoPE、RMSNorm、SwiGLU，输入嵌入与输出权重独立。
- AdamW 的 β 为 0.9、0.95，ε 为 1e−8，权重衰减 0.01，全局梯度裁剪上限为 1。前 20 步预热，随后余弦衰减，学习率上下限为 0.001 和 0.0001。日程从步号 0 开始，首步学习率为 0。
- [训练语料](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStoriesV2-GPT4-train.txt)取前 40,940 篇完整故事，8,157,994 个 Token。前 10,110 篇用于 naive BPE，词表 10,000 项。[独立验证语料](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStoriesV2-GPT4-valid.txt)取 2,580 篇完整故事，510,852 个 Token。
- 数据标识为 `64b4559b6b153861628de94055b92b6a88b6e1ee30ed15d5a1af75cf4619712c`，分词器 SHA-256 为 `47ccf9b8072d7295dd501f41a69223361a0c99d41f24826a4cc1298f0e655a62`。

## 数据排查与正确性

原始验证文件从半句话开始。核对原文件哈希后，对照训练文件末尾的 “Yo” 和验证文件开头的 “u don't” 发现同篇故事跨越文件边界。抽样时跳过验证文件首个结束标记及此前的片段，每篇均以 `<|endoftext|>` 结束。对子集逐篇解码后拼接，所得 SHA-256 与各自源文本一致。去除首尾空白后无完全相同的跨集故事。按文件顺序抽样可能受排序影响，未检查近似重复。

训练数组开头的实际八位输入为 `[10, 433, 438, 259, 399, 401, 283, 259]`，目标为 `[433, 438, 259, 399, 401, 283, 259, 392]`。每个位置预测后一个 Token。每步累积 4 个等大的 8 × 256 微批次。各微批次的平均损失除以 4 后反传，最后统一裁剪梯度并更新一次。这样每步有 8,192 个预测目标。课程的梯度累积测试在同一初始模型上比较连续两次整批更新与拆成两个等大微批次的更新，检查损失和参数。

在同一份数据上另用小模型固定批次训练 100 步，损失从 9.225723 降至 0.000894。CPU 连续训练与第 3 步恢复后的三步损失一致，最大参数绝对差为 0。详见 [检查记录](verification.json)。

## 训练与验证

第 10 步主动暂停并验证。恢复模型参数、AdamW 状态、Python、NumPy 与 PyTorch 随机状态，以及已有历史。保持 500 步日程，在新目录续跑至第 500 步。完整日志开头与暂停记录逐字节一致，最终 checkpoint 内的历史与日志一致，各参数的优化器步数均为 500。

| 步 | 累计训练 Tokens | 累计秒数 | 训练 Loss | 验证 Loss | 验证 PPL |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 3.74 | — | 9.2222 | 10,118.98 |
| 10 | 81,920 | 12.63 | 8.5989 | 8.4391 | 4,624.51 |
| 100 | 819,200 | 66.17 | 3.7754 | 3.7140 | 41.02 |
| 200 | 1,638,400 | 126.36 | 3.1126 | 3.1739 | 23.90 |
| 300 | 2,457,600 | 186.89 | 3.0244 | 2.9468 | 19.05 |
| 400 | 3,276,800 | 247.51 | 2.9776 | 2.8404 | 17.12 |
| 500 | 4,096,000 | 311.49 | 2.6921 | 2.7962 | 16.38 |

每次验证固定取前 512 个不重叠的 256 Token 输入窗口，共 131,072 个目标。验证时关闭梯度并按目标数量加权。训练损失取当步更新前的微批次均值，验证损失在更新后计算。PPL 为验证损失的自然指数。前 100 步验证损失下降 5.5082，余下 400 步共下降 0.9178。随机训练窗口可能重复，不能仅凭累计 Token 数判断覆盖范围。

框架累计耗时 311.73 秒，端到端吞吐量 13,139.57 tokens/s。累计时间含初始化、训练、验证和保存相关开销，恢复计时从 checkpoint 中的值继续，不包含停机等待。末次验证后的保存使汇总耗时略高于表中末行。两条曲线对应同一次训练。

![验证损失与累计 Token 数](curve.svg)

![验证损失与累计时间](time_curve.svg)

## 文本生成

第 500 步的 checkpoint 使用提示词 `Once upon a time`、种子 42、temperature 1.0、top-p 0.9，最多生成 128 个 Token，实际生成 128 个。完整输出保留原始拼写及标点。

```text
Once upon a time, there was a little girl named Lily. She liked to eat bees but could break something strange. She would feed Amy and play outside. Lily had a great day that she found a frown in her toy water. But she listened to Tom and asked, "Go away! I found a dark hat. I'm stuck in the backyard."
Lily was sad, but she wanted to help her family. The mouse said, "Tim, you can play with me?" Tom smiled and said, "No, we can make the bike with the bee!" The three year, Tom, and the book went to each other.
Tom was
```

每次取最后位置的 logits 预测下一个 Token，按温度缩放并保留达到 0.9 累计概率的最短前缀，重新归一化后采样。遇到 EOS 或生成上限停止。若上下文超过 256 个 Token，模型只读取最近的 256 个位置。本次提示与生成均在窗口内。

开头自然引出 Lily，后面出现引号、问句与人物对话。Amy、Tom、老鼠与 Tim 相继出现，人物切换缺乏铺垫，帽子、自行车和蜜蜂之间也没有连贯的因果关系。生成到 “Tom was” 时已达到 128 个新 Token 的上限，没有采到 EOS。验证损失下降说明在固定窗口上预测下一个 Token 的能力有所改善，单条样本无法证明长故事的连贯性。

## 本地验收

本次 M4 的 86 个累计代码测试和实验产物一致性检查均通过。自动检查不核准数据替代资格。
