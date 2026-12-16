# M5 实验报告 · RTX 4090 上的混合精度与 RMSNorm

在同一台 RTX 4090 上分别研究两个问题。第一组只改变训练精度，第二组在 FP32 下只改变归一化开关。每组内部使用相同的训练量、种子、分词器和验证窗口。两组预算不同，以下变化量均相对各自的基线。

| 对照 | 每次训练量 | 验证损失（基线 → 候选） | 吞吐量变化 | 峰值分配显存变化 |
|---|---:|---:|---:|---:|
| FP32 → BF16 | 5,000 步 · 40,960,000 tokens | 1.92347 → 1.92389 | −11.00% | −31.08 MiB |
| 保留 → 移除 RMSNorm | 3,500 步 · 28,672,000 tokens | 1.96764 → 2.03723 | +27.94% | −36.36 MiB |

**两次对照中，保留 RMSNorm 的 FP32 基线的验证损失均低于相应候选组。** BF16 节省了显存，端到端训练却更慢。去掉 RMSNorm 能加快训练，但验证困惑度上升 7.21%，且最初的长训练在第 3,584 步中止。第 6 节给出失败记录和重新训练的结果。

**数据适用范围**　实验使用自行抽取的 TinyStoriesV2-GPT4 子集和本人 M1 实现训练的分词器。尚未确认课程是否允许替代统一发放的数据。本记录只比较这套数据上的两组运行。

## 1　混合精度实验与共同设置

固定模型、数据、预算与评估窗口后，BF16 混合精度可能提高端到端训练吞吐量、降低峰值 CUDA 分配显存，并保持相近的验证交叉熵。按相同训练 Token 数比较。两组从同一种子各自初始化，均更新 5000 步，每步 8192 个 Token。使用同一份数据及分词器，每 100 步取相同的验证窗口。以终点验证损失比较质量，另报累计吞吐量和峰值分配显存。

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

## 2　混合精度实验结果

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

比较预先约定的第 5,000 步终点，FP32 的验证损失为 1.92347，BF16 为 1.92389。第 4,100 至 5,000 步的十个验证点上，BF16 减 FP32 的平均差为 +0.00045。这些点来自同一条训练轨迹，不能视为十次独立实验。同一时刻两组的训练进度可能不同，横轴为时间的曲线只连接各自实测点。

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

只有一个随机种子，且固定先跑 FP32，后跑 BF16。缓存、温度、时钟频率及系统负载可能影响速度。验证前向沿用各自的训练精度，因此验证差异也包含推理计算的舍入影响。没有预先设定质量等效界限，不能据此宣称两者等效。单个提示词也不足以评价生成质量。若后续预算允许，建议优先交换两组运行顺序并增加随机种子，检验速度差是否稳定，同时用统一评估精度检查验证差异。

## 6　RMSNorm 消融

### 首次运行与停止原因

假设去掉归一化可能节省计算，但会使优化更困难。在同一学习率下，首次无归一化试跑 100 步的验证损失为 3.94040，低于基线的 4.05636。随后按 5,000 步预算从头训练。第 3,584 步裁剪梯度时检测到非有限梯度范数，框架在更新参数前停止。共完成 3,583 次更新，最后一个有效 checkpoint 在第 3,500 步。

[原始 failure.json](../rmsnorm/failure.json)和[中断前共同区间分析](../rmsnorm/report.md)单独保留。只保存到第 3,500 步的逐步日志无法定位第一个异常算子。失败运行没有完整的终点损失和峰值显存记录，未列入完整运行的对照清单。

### 两组从头补跑的设计

依据上一次最后一个有效 checkpoint，**事后选择 3,500 步作为新预算**。按照[补跑计划](norm3500/plan.md)，两组各自重新初始化，均未从旧 checkpoint 续训。使用版本 `6a21c94` 中的训练实现，训练代码的 SHA-256 与第 1 节相同。保持最大和最小学习率为 0.001、0.0001，预热 100 步，学习率日程仍为 5,000 步。因此比较的是相同日程的前 3,500 步，各处理 28,672,000 个 Token。

[保留 RMSNorm](../../../configs/m5_rmsnorm_3500.json) 与 [关闭 RMSNorm](../../../configs/m5_no_norm_3500.json) 均用 FP32，模型和训练配置只在 `model.use_norm` 上不同。关闭时，4 个块各自的注意力前、前馈层前和模型输出前合计 9 处 RMSNorm 被恒等映射替换。每处少 256 个增益参数，共减少 2,304 个。CPU 初始化检查中，其余同名权重在同种子下完全相同。

### 同等训练量下的完整结果

| 指标 | RMSNorm | 无 RMSNorm | 无 RMSNorm 减基线 |
|---|---:|---:|---:|
| 参数量 | 8,333,568 | 8,331,264 | -2,304 |
| 训练 Token 数 | 28,672,000 | 28,672,000 | 0 |
| 初始验证损失 | 9.23632 | 12.58104 | +3.34472 |
| 末步训练损失 | 1.87891 | 1.91773 | +0.03882 |
| 末 100 步平均训练损失 | 1.83089 | 1.87584 | +0.04495 |
| 最终验证损失 | 1.96764 | 2.03723 | +0.06959 |
| 最终验证困惑度 | 7.1538 | 7.6694 | +0.5156 |
| 累计时间（秒） | 371.81 | 290.61 | -81.21 |
| 端到端吞吐量（tokens/s） | 77,114.05 | 98,662.57 | +21,548.52 |
| 普通训练步吞吐量（tokens/s） | 82,819.64 | 107,707.69 | +24,888.05 |
| 峰值 CUDA allocated（MiB） | 754.55 | 718.20 | -36.36 |

去掉 RMSNorm 使累计训练时间减少 81.21 秒，端到端吞吐量提高 27.94%。按第 2 节的规则取 3,430 个普通训练步，吞吐量提高 30.05%。归一化所需的归约和缩放运算减少，可能解释一部分时间差。运行顺序、缓存和 GPU 时钟也可能影响耗时，未进行逐算子计时。

质量上的变化在预热结束后出现。第 100 和 200 步，无归一化组验证损失较低。从第 300 步到第 3,500 步，连续 33 个验证点均高于基线，最终差值为 +0.06959。只看短试跑会漏掉这一反转。

![RMSNorm 补跑按训练量比较](norm3500/curve.svg)

![RMSNorm 补跑按时间比较](norm3500/time_curve.svg)

![RMSNorm 补跑验证损失差值](norm3500/difference.svg)

[36 个验证点](norm3500/validation.csv) · [性能汇总](norm3500/summary.csv) · [权重与日志核验](norm3500/audit.json)

### 同条件文本生成

两组都从最终 checkpoint 读取权重，用 `Once upon a time` 作为提示，设置 temperature 为 1.0，top-p 为 0.9，种子 42，最多生成 128 个新 Token。原始文本含提示词。

### RMSNorm · 生成 128 个新 Token，达到长度上限

```text
Once upon a time, there was a big hospital. The ghost was very interesting. He did not like this nice monster, so he had to go home.
One day, a little girl came to the hospital. She wanted to go to the people at the my house. The Sarah was very sad. She looked and looked, but she could not find her mom.
Then, a nice girl named Sally had her room. She put her toys in the closet and smiled. She said, "Let's keep my room clean and nice and clean toys." Sally felt better and cleaned her room.
As they walked, they saw a pretty rainbow in
```

### 无 RMSNorm · 生成 128 个新 Token，达到长度上限

```text
Once upon a time, there was a big screen. Tom was very bright and liked to drive a lot. He loved to ride his red bike and rode all day long. He rode his bike around the yard, laughing and barking.
One day, Tom saw a little girl named Sue. Sue was a bit careless. Tom wanted to ride his bike so he could go up and down in the street. So Tom was scared to go to a little boy who was also alone. He walked up to Sue and said, "Please, Tom, let me go." Sue was not scared anymore. She and Tom were safe and happy.
The moral of
```

保留 RMSNorm 的样本从医院转向整理房间，人物从 Sarah 换到 Sally，衔接较弱。无归一化的样本围绕 Tom 骑车展开，但让 Tom 对 Sue 说出 “Please, Tom, let me go.”，说话人与称呼不一致。两段都因达到长度上限而中断。单条样本不足以判定整体生成质量。

### 结论边界

相同种子下重跑相同日程的前缀不能视作新的独立随机重复。3,500 步均正常结束也无法推翻第 3,584 步的失败记录。本次只检验固定学习率下同时移除 9 处 RMSNorm 的影响，无法区分各个位置的作用，也无法判断重新调参后是否仍会发散。

## 7　核验与复查

两组对照各有一份 `submission.json`，每份只列一条基线和一条完整的候选运行。原始试跑和中断记录单独存档。[精度实验核验](audit.json)与[补跑核验](norm3500/audit.json)均确认最终权重有限、训练历史与日志一致。完整记录与训练 checkpoint 保留在原项目的 `var/` 目录中。

在保留 checkpoint 的原项目根目录运行以下命令。

```sh
.venv/bin/python -m lab_tools.check m5 --submission var/m5_formal_20261216_0928/m5_submission/submission.json
.venv/bin/python -m lab_tools.check m5 --submission var/m5_norm3500_20261216_1012/m5_submission/submission.json
```
