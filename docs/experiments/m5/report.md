# M5 实验记录 · RTX 4090 上的 FP32 与 BF16 训练

在这次 RTX 4090 单卡对照中，BF16 的端到端吞吐量比 FP32 低 11.00%，峰值分配显存低 4.12%。处理相同数量的 Token 后，BF16 的验证损失高 0.00042。 这次结果支持显存节省的假设，没有观察到吞吐量提升。

**数据适用范围**　实验使用自行抽取的 TinyStoriesV2-GPT4 子集和本人 M1 实现训练的分词器。尚未确认课程是否允许替代统一发放的数据。本记录只比较这套数据上的两组运行。

## 1　研究设计

固定模型、数据、预算与评估窗口后，BF16 混合精度可能提高端到端训练吞吐量、降低峰值 CUDA 分配显存，并保持相近的验证交叉熵。 按相同训练 Token 数比较。两组从同一种子各自初始化，均更新 5000 步，每步 8192 个 Token。使用同一份数据及分词器，每 100 步取相同的验证窗口。以终点验证损失比较质量，另报累计吞吐量和峰值分配显存。

[运行前计划](plan.md)列出了假设、停止条件和生成协议。试跑与正式运行均采用 5,000 步日程。两组正式训练从头开始，未加载 M4 或试跑的权重。训练代码版本为 `34a8e34e312954b0366f728ba09a213813eff75f`。本地和服务器的训练源文件哈希一致。

| 条件 | 两组共同设置 |
|---|---|
| 硬件与软件 | NVIDIA GeForce RTX 4090 24 GB，驱动 550.142，PyTorch 2.11.0+cu126，CUDA 12.6，Python 3.12.16 |
| 结构 | 4 层、8 头、宽度 256、前馈维度 704、上下文 256、词表 10,000，RoPE、RMSNorm、SwiGLU，嵌入和输出层不共享 |
| 采样与更新 | 种子 42，每个微批次 8 条，每步累积 4 个微批次，每步 8 × 256 × 4 = 8,192 个目标 |
| 优化器 | AdamW，β₁ = 0.9，β₂ = 0.95，ε = 1e−8，权重衰减 0.01，梯度范数上限 1 |
| 学习率 | 预热 100 步，随后余弦衰减，最高 0.001，最低 0.0001，总日程 5,000 步 |
| 评估与保存 | 第 0 步及随后每 100 步验证。每次为前 512 个不重叠输入窗口，64 × 8 × 256 = 131,072 个目标。每 100 步保存 |
| 运行顺序 | FP32 开始于 2026-12-16T09:29:14+08:00，BF16 开始于 2026-12-16T09:38:22+08:00 |

[基线配置](fp32.json)和[候选配置](bf16.json)经框架解析后，仅 training.precision 不同。FP32 矩阵精度设置为 highest。BF16 组在 forward_loss 中启用 CUDA autocast，保留 FP32 模型参数和优化器状态，交叉熵将 logits 转为 FP32。评估前向也沿用组内精度。

### 数据与一致性

取[训练文件](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStoriesV2-GPT4-train.txt)中约 32 MiB 的 40,940 篇完整故事，只用其中前 10,110 篇（约 8 MiB）训练 naive BPE。取[独立验证文件](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/TinyStoriesV2-GPT4-valid.txt)中约 2 MiB 的 2,580 篇故事，跳过开头残段。保留文档结束标记，去掉首尾空白后没有跨集完全相同的故事。采用顺序前缀抽样，可能有排序偏差，未做语义近似去重。

训练和验证数组分别含 8,157,994 与 510,852 个 Token。每组累计训练量约为训练数组长度的 5.02 倍，随机窗口允许重复。每次评估仅取固定的前部窗口。两组分词器和数据身份均已核对。

- [数据清单](manifest.json)的 SHA-256 为 `64b4559b6b153861628de94055b92b6a88b6e1ee30ed15d5a1af75cf4619712c`。
- 分词器 SHA-256 为 `47ccf9b8072d7295dd501f41a69223361a0c99d41f24826a4cc1298f0e655a62`。
- 训练代码 SHA-256 为 `3f62e9b28a37ecaa67c67d6b1110bf4fff55521bb747f77c7529cfe578af2a6f`。

## 2　正式结果

| 指标 | FP32 | BF16 | BF16 − FP32 |
|---|---:|---:|---:|
| 训练步数 | 5,000 | 5,000 | 0 |
| 参数量 | 8,333,568 | 8,333,568 | 0 |
| 训练 Token 数 | 40,960,000 | 40,960,000 | 0 |
| 初始验证损失 | 9.23632 | 9.23630 | -0.00002 |
| 末步训练损失 | 1.74932 | 1.75120 | +0.00188 |
| 末 100 步平均训练损失 | 1.75556 | 1.75621 | +0.00065 |
| 末次验证损失 | 1.92347 | 1.92389 | +0.00042 |
| 末次验证困惑度 | 6.8447 | 6.8475 | +0.0029 |
| 累计时间（秒） | 546.25 | 613.77 | +67.52 |
| 端到端吞吐量（tokens/s） | 74,983.90 | 66,735.05 | -8,248.84 |
| 普通训练步吞吐量（tokens/s） | 80,286.67 | 71,285.32 | -9,001.35 |
| 普通步均时（毫秒） | 102.034 | 114.918 | +12.884 |
| 峰值 CUDA 分配显存（MiB） | 754.55 | 723.47 | -31.08 |

每组均记录 5,000 次更新和 51 个验证点。训练损失是当步参数更新前的微批次均值，末次验证损失在更新后计算。困惑度按 exp(验证损失) 计算。累计时间来自 summary.json，涵盖数据读取、初始化、训练、验证和保存，排除解释器启动前后的外部操作、后续生成及传输。两组正式运行合计 1160.02 秒。吞吐量按 40,960,000 除以各自累计时间计算。

每个百步区间的第 1 步时间差可能计入上次保存，末步包含验证。补充指标“普通训练步”只统计每区间的第 2 至 99 步，共 4,900 个时间差，以这些步的总 Token 数除以用时之和。显存为各进程重置峰值后记录的 torch.cuda.max_memory_allocated，按 2²⁰ 字节折算为 MiB，不包括全部驱动及缓存占用。

### 验证曲线

![验证损失随训练量变化](curve.svg)

![验证损失随框架累计时间变化](time_curve.svg)

比较预先约定的第 5,000 步终点，FP32 的验证损失为 1.92347，BF16 为 1.92389。第 4,100 至 5,000 步的十个验证点上，BF16 减 FP32 的平均差为 +0.00045。这些点来自同一条训练轨迹，不能视为十次独立实验。 同一时刻两组的训练进度可能不同，横轴为时间的曲线只连接各自实测点。

![相同训练量的验证损失差值](difference.svg)

[放大第 500 步之后的曲线](detail.svg) · [全部验证点](validation.csv)

## 3　试跑、耗时与环境

两次试跑都主动暂停在第 100 步，各处理 819,200 个训练 Token，状态为 paused。它们没有作为正式运行提交。两次试跑的框架计时共 28.96 秒。合并两次正式训练后，四个进程的框架计时总和为 19.82 分钟，未涵盖实例空闲时间或平台额外计费。

| 100 步试跑 | 耗时（秒） | 验证损失 | 端到端 tokens/s | 峰值 allocated（MiB） |
|---|---:|---:|---:|---:|
| FP32 | 15.44 | 4.05636 | 53,064 | 754.55 |
| BF16 | 13.52 | 4.05722 | 60,585 | 723.47 |

100 步试跑时，BF16 的端到端吞吐量高 14.17%，但到初始验证结束，FP32 已经多耗时 2.26 秒。剔除首次更新和最终验证，试跑的 BF16 普通步吞吐量低 4.82%。完整训练中，按相同规则比较各百步区间的普通训练步，BF16 吞吐量低 11.21%。短试跑中的一次性开销会影响速度判断。

| 训练阶段 | 环境采样次数 | 温度范围（°C） | 利用率范围（%） | SM 时钟范围（MHz） |
|---|---:|---:|---:|---:|
| FP32 | 25 | 34–44 | 30–46 | 2520–2775 |
| BF16 | 28 | 36–39 | 23–31 | 2520–2520 |

环境值来自约每 22 秒一次的 nvidia-smi 采样。表中只列训练时间段内观测到的范围，不能代表全程极值。[原始环境采样](gpu_observations.csv)按顺序记录时间、温度、GPU 利用率、SM 时钟、功率和设备已用显存。峰值分配显存取自训练框架。

## 4　同条件生成

两个最终 checkpoint 都由实验框架加载，以 FP32 权重生成。提示词为 `Once upon a time`，最多 128 个新 Token，种子 42，temperature 1.0，top-p 0.9，遇 EOS 停止。以下为各组第一次输出，含提示词。

### FP32 · 128 个新 Token，达到生成上限

```text
Once upon a time, there was a big bunny. The bunny was very interesting. He had lots of fur and warm eyes. He wanted to find something special to do.
One day, a little bird came to the meadow. The bird wanted to be friends with the bunny. The bunny said, "Hi, little bunny! Let's play together!" The bunny and the bunny played all day. They laughed and had fun.
After some time, the bunny and the bunny played all day. They had lots of fun and became best friends. The little bunny learned that helping others is important too. From that day on, the bunny and the bunny
```

### BF16 · 128 个新 Token，达到生成上限

```text
Once upon a time, there was a big bunny. The bunny was very playful and fast. The bunny lived in a pond. The bunny was very good at its home. The bunny liked to play with the bunny and keep him happy.
One day, the bunny saw a big pile of junk. He wanted to play with it. The bunny tried to cross the wreck, but it was too heavy. The bunny got tired and tried to take a nap.
The bunny slept very well. Then, he waited for his friends to catch the bunny. But, he did not sleep. His friends were worried. The bunny tried to hide, but he
```

两段文本都从一只大兔子开始，句子基本成形，但叙事的指代和因果关系仍不稳定。FP32 开头引入小鸟，随后连续使用 “the bunny and the bunny”，弱化了两个角色的区别。BF16 写兔子睡得很好，随后又写它没有睡，缺少解释这一转变的情节。两个样本都在达到 128 个新 Token 时中断，均未生成 EOS。仅凭这两个样本无法给两组的生成质量排序。

## 5　解释与局限

BF16 比 FP32 多用 67.52 秒。剔除易受验证与保存影响的区间后，BF16 每个普通训练步仍多用约 12.88 毫秒，说明时间差也存在于训练步骤中。模型宽度 256，微批次只有 8 条，手写的注意力和激活函数包含多次独立算子调用。较小矩阵、精度转换与调度开销可能抵消低精度矩阵乘法的收益。本次没有逐算子计时，无法确定主因。模型参数和 AdamW 状态仍保持 FP32，交叉熵也转回 FP32，因而只有部分张量受益于较低的存储精度。实测峰值节省 31.08 MiB。

只有一个随机种子，且固定先跑 FP32，后跑 BF16。缓存、温度、时钟频率及系统负载可能影响速度。验证前向沿用各自的训练精度，因此验证差异也包含推理计算的舍入影响。没有预先设定质量等效界限，不能据此宣称两者等效。 单个提示词也不足以评价生成质量。若后续预算允许，建议优先交换两组运行顺序并增加随机种子，检验速度差是否稳定，同时用统一评估精度检查验证差异。这里没有追加其他消融或训练。

## 6　核验与复查

两个最终 checkpoint 对应第 5,000 步，权重有限，优化器状态及完整训练历史与日志一致。两组训练结束时的 NumPy 采样器状态相同。提交清单只引用两条完整运行。详见[校验记录](audit.json)与[运行前检查](preflight.json)。

原项目中可从仓库根目录复查。需要保留两组 last.pt。

```sh
.venv/bin/python -m lab_tools.check m5 --submission var/m5_formal_20261216_0928/m5_submission/submission.json
```
