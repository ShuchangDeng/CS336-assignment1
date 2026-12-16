# M5 优化研究报告 · RTX 4090 上的混合精度与 RMSNorm

[课程要求](../docs/m5_experiments.md) · [原始空白模板](https://github.com/ShuchangDeng/CS336-assignment1/blob/3faad8e65e19915c2faed2b2622e54e543349a13/templates/m5_report.md) · [任务位置与测试](../docs/experiments/README.md#m5)

在同一台 RTX 4090 上分别研究两个问题。第一组只改变训练精度，第二组在 FP32 下只改变归一化开关。每组内部使用相同的训练量、种子、分词器和验证窗口。两组预算不同，以下变化量均相对各自的基线。

**BF16 节省了 31.08 MiB 峰值分配显存，但吞吐量下降 11.00%，验证损失仅相差 0.00042。** 去掉 RMSNorm 能加快训练，但验证困惑度上升 7.21%，且最初的长训练在第 3,584 步中止。第 3.4 节给出失败记录和重新训练的结果。

**数据适用范围**　实验使用自行抽取的 TinyStoriesV2-GPT4 子集和本人 M1 实现训练的分词器。尚未确认课程是否允许替代统一发放的数据。本记录只比较这套数据上的两组实验。

## 1　实现与版本

沿用 M4 的模型和训练代码。精度实验使用 [`34a8e34`](https://github.com/ShuchangDeng/CS336-assignment1/commit/34a8e34e312954b0366f728ba09a213813eff75f) 的实现，通过 [forward_loss](../training_lab_code/student.py) 控制自动混合精度。归一化实验通过 [Transformer 模型](../transformer_lab_code/model.py)的 `use_norm` 开关控制子层前与输出前的 RMSNorm。首次消融使用 `8d49de9`，两组补跑使用 `6a21c94`。两组补跑配置收录于 `c4be60e`，训练实现保持一致。

- 训练代码 SHA-256 为 `3f62e9b28a37ecaa67c67d6b1110bf4fff55521bb747f77c7529cfe578af2a6f`。

两组对照各有一份 `submission.json`，每份只列一条基线和一条完整的候选运行。原始试跑和中断记录单独存档。[精度实验核验](../docs/experiments/m5/audit.json)与[补跑核验](../docs/experiments/m5/norm3500/audit.json)均确认最终权重有限、训练历史与日志一致。完整记录与训练 checkpoint 保留在原项目的 `var/` 目录中。

复核版本为 `c4be60e`。[混合精度验收日志](../docs/experiments/m5/precision_check.txt)与[RMSNorm 验收日志](../docs/experiments/m5/norm_check.txt)分别通过 91 项累计代码测试和实验产物检查。每次包含 86 项 M1–M4 回归及 5 项 M5 检查。抽查时需使用保留 checkpoint 的原项目目录。训练数据替代许可及研究结论的评定由授课方确认。

## 2　假设与计划

训练资源有限时，节省显存、缩短时间和保持验证质量可能对应不同的配置。我把训练量固定，在相同数据与评估范围下检验以下两个假设。

**实验一 · 混合精度。** 假设 BF16 能加快矩阵乘法，降低中间张量的存储开销，同时保持相近的模型质量。固定训练量，以末次验证交叉熵衡量质量、端到端 tokens/s 衡量速度，同时记录峰值 CUDA 分配显存与困惑度。只改变 `training.precision`，每次从头训练 5,000 步。

**实验二 · RMSNorm。** 假设移除归一化可减少计算，但可能使优化困难、验证损失升高。按[最初计划](../docs/experiments/rmsnorm/plan.md)复用实验一的 FP32 基线，仅关闭 `model.use_norm`，其余设置不变。首次中止后，按[补跑计划](../docs/experiments/m5/norm3500/plan.md)分别重新训练至 3,500 步。主指标为相同训练量下的验证交叉熵，速度与显存为辅助指标。

各组先检查数值和短程表现，达到计划步数后停止。若出现非有限值，保留已记录的日志并中止。试跑、提前中止和两组完整对照分别列示，不跨训练预算比较终点。

[运行前计划](../docs/experiments/m5/plan.md)列出了假设、停止条件和生成协议。试跑与正式运行均采用 5,000 步日程。精度实验的两组正式训练从头开始，未加载 M4 或试跑的权重。训练代码版本为 `34a8e34e312954b0366f728ba09a213813eff75f`。本地和服务器的训练源文件哈希一致。

## 3　配置与结果

### 3.1　共同设置、数据与验证范围

| 条件 | 两项实验的共同设置 |
|---|---|
| 硬件与软件 | NVIDIA GeForce RTX 4090 24 GB，驱动 550.142，PyTorch 2.11.0+cu126，CUDA 12.6，Python 3.12.16 |
| 结构 | 4 层、8 头、宽度 256、前馈维度 704、上下文 256、词表 10,000，RoPE、RMSNorm、SwiGLU，嵌入和输出层不共享 |
| 采样与更新 | 种子 42，每个微批次 8 条，每步累积 4 个微批次，每步 8 × 256 × 4 = 8,192 个目标 |
| 优化器 | AdamW，β₁ = 0.9，β₂ = 0.95，ε = 1e−8，权重衰减 0.01，梯度范数上限 1 |
| 学习率 | 预热 100 步，随后余弦衰减，最高 0.001，最低 0.0001，总日程 5,000 步 |
| 评估与保存 | 第 0 步及随后每 100 步验证。每次为前 512 个不重叠输入窗口，64 × 8 × 256 = 131,072 个目标。每 100 步保存 |

取[训练文件](../docs/experiments/m4/report.md)中约 32 MiB 的 40,940 篇完整故事，只用其中前 10,110 篇（约 8 MiB）训练 naive BPE。取[独立验证文件](../docs/experiments/m4/report.md)中约 2 MiB 的 2,580 篇故事，跳过开头残段。保留文档结束标记，去掉首尾空白后没有跨集完全相同的故事。采用顺序前缀抽样，可能有排序偏差，未做语义近似去重。

训练和验证数组分别含 8,157,994 与 510,852 个 Token。每个 5,000 步运行的累计训练量约为训练数组长度的 5.02 倍，3,500 步运行则约为 3.51 倍，随机窗口允许重复。每次评估仅取固定的前部窗口。四个完整运行的分词器和数据身份均已核对，两组对照各自的最终 NumPy 采样器状态也一致。

- [数据清单](../docs/experiments/m5/manifest.json)对应训练时的原文件，原文件 SHA-256 为 `64b4559b6b153861628de94055b92b6a88b6e1ee30ed15d5a1af75cf4619712c`。仓库中的清单副本在文件末尾多一个换行符，复核数据标识时需去掉该换行。
- 分词器 SHA-256 为 `47ccf9b8072d7295dd501f41a69223361a0c99d41f24826a4cc1298f0e655a62`。

### 3.2　成对比较结果

每组只比较本组基线与候选。时间是框架累计耗时，峰值显存是 PyTorch 记录的 CUDA 峰值分配量。

| 运行 | 改动 | 参数量 | 训练 tokens | 时间（秒） | 验证 loss | 吞吐（tokens/s） | 峰值显存（MiB） |
|---|---|---:|---:|---:|---:|---:|---:|
| 精度 · 基线 | FP32 | 8,333,568 | 40,960,000 | 546.25 | 1.92347 | 74,983.90 | 754.55 |
| 精度 · 候选 | BF16 混合精度 | 8,333,568 | 40,960,000 | 613.77 | 1.92389 | 66,735.05 | 723.47 |
| 归一化 · 基线 | 保留 RMSNorm | 8,333,568 | 28,672,000 | 371.81 | 1.96764 | 77,114.05 | 754.55 |
| 归一化 · 候选 | 移除 RMSNorm | 8,331,264 | 28,672,000 | 290.61 | 2.03723 | 98,662.57 | 718.20 |

### 3.3　FP32 与 BF16 的训练和验证

[基线配置](../docs/experiments/m5/fp32.json)和[候选配置](../docs/experiments/m5/bf16.json)经框架解析后，仅 training.precision 不同。FP32 矩阵精度设置为 highest。BF16 组在 forward_loss 中启用 CUDA autocast，保留 FP32 模型参数和优化器状态，交叉熵将 logits 转为 FP32。评估前向也沿用组内精度。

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

[精度对照汇总](../docs/experiments/m5/summary.csv) · [精度试跑记录](../docs/experiments/m5/trials.csv)

每组均记录 5,000 次更新和 51 个验证点。训练损失是当步参数更新前的微批次均值，末次验证损失在更新后计算。困惑度按 exp(验证损失) 计算。累计时间来自 summary.json，涵盖数据读取、初始化、训练、验证和保存，排除解释器启动前后的外部操作、后续生成及传输。两组正式运行合计 1160.02 秒。吞吐量按 40,960,000 除以各自累计时间计算。

每个百步区间的第 1 步时间差可能计入上次保存，末步包含验证。补充指标“普通训练步”只统计每区间的第 2 至 99 步，共 4,900 个时间差，以这些步的总 Token 数除以用时之和。显存为各进程重置峰值后记录的 torch.cuda.max_memory_allocated，按 2²⁰ 字节折算为 MiB，不包括全部驱动及缓存占用。

#### 两张验证曲线分别回答什么问题？

按训练 token 数对齐，可以比较两组处理相同数量的预测目标后，哪一组的验证损失更低。按累计时间看，可以比较两组在相近耗时内达到的验证损失，吞吐量也会影响曲线位置。本实验按训练量确定终点，时间曲线用于解释实际耗时。

![验证损失随训练量变化](../docs/experiments/m5/curve.svg)

![验证损失随框架累计时间变化](../docs/experiments/m5/time_curve.svg)

比较预先约定的第 5,000 步终点，FP32 的验证损失为 1.92347，BF16 为 1.92389。第 4,100 至 5,000 步的十个验证点上，BF16 减 FP32 的平均差为 +0.00045。这些点来自同一条训练轨迹，不能视为十次独立实验。同一时刻两组的训练进度可能不同，横轴为时间的曲线只连接各自实测点。

![相同训练量的验证损失差值](../docs/experiments/m5/difference.svg)

[放大第 500 步之后的曲线](../docs/experiments/m5/detail.svg) · [全部验证点](../docs/experiments/m5/validation.csv)

### 3.4　RMSNorm 首次中止记录与等预算补跑

首次实验使用版本 `8d49de9` 中的训练实现，沿用 5,000 步日程。无归一化组先[试跑 100 步](../docs/experiments/m5/no_norm_trial.json)，处理 819,200 个训练 token，耗时 10.93 秒，验证损失为 3.94040，低于基线的 4.05636。随后按 5,000 步预算从头训练。第 3,584 步裁剪梯度时检测到非有限梯度范数，框架在更新参数前停止。共完成 3,583 次更新，最后一个有效 checkpoint 在第 3,500 步。

[原始 failure.json](../docs/experiments/rmsnorm/failure.json)和[中断前共同区间分析](../docs/experiments/rmsnorm/report.md)单独保留。逐步日志只保存到第 3,500 步，缺少第 3,501–3,583 步的逐步损失。失败运行没有完整的终点损失和峰值显存记录，未列入完整运行的对照表。

#### 两组从头补跑的设计

依据上一次最后一个有效 checkpoint，**事后选择 3,500 步作为新预算**。按照[补跑计划](../docs/experiments/m5/norm3500/plan.md)，两组各自重新初始化，均未从旧 checkpoint 续训。使用版本 `6a21c94` 中的训练实现，训练代码的 SHA-256 与第 1 节相同。保持最大和最小学习率为 0.001、0.0001，预热 100 步，学习率日程仍为 5,000 步。因此比较的是相同日程的前 3,500 步，各处理 28,672,000 个 Token。

[保留 RMSNorm](../configs/m5_rmsnorm_3500.json) 与 [关闭 RMSNorm](../configs/m5_no_norm_3500.json) 均用 FP32，模型和训练配置只在 `model.use_norm` 上不同。关闭时，4 个块各自的注意力前、前馈层前和模型输出前合计 9 处 RMSNorm 被恒等映射替换。每处少 256 个增益参数，共减少 2,304 个。CPU 初始化检查中，其余同名权重在同种子下完全相同。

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

去掉 RMSNorm 使累计训练时间减少 81.21 秒，端到端吞吐量提高 27.94%。按第 3.3 节的规则取 3,430 个普通训练步，吞吐量提高 30.05%。归一化所需的归约和缩放运算减少，可能解释一部分时间差。运行顺序、缓存和 GPU 时钟也可能影响耗时，未进行逐算子计时。

质量上的变化在预热结束后出现。第 100 和 200 步，无归一化组验证损失较低。从第 300 步到第 3,500 步，连续 33 个验证点均高于基线，最终差值为 +0.06959。只看短试跑会漏掉这一反转。

![RMSNorm 补跑按训练量比较](../docs/experiments/m5/norm3500/curve.svg)

![RMSNorm 补跑按时间比较](../docs/experiments/m5/norm3500/time_curve.svg)

![RMSNorm 补跑验证损失差值](../docs/experiments/m5/norm3500/difference.svg)

[36 个验证点](../docs/experiments/m5/norm3500/validation.csv) · [性能汇总](../docs/experiments/m5/norm3500/summary.csv) · [权重与日志核验](../docs/experiments/m5/norm3500/audit.json)

### 3.5　试跑、运行环境与资源成本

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

环境值来自约每 22 秒一次的 nvidia-smi 采样。表中只列训练时间段内观测到的范围，不能代表全程极值。[原始环境采样](../docs/experiments/m5/gpu_observations.csv)按顺序记录时间、温度、GPU 利用率、SM 时钟、功率和设备已用显存。峰值分配显存取自训练框架。

| 项目 | 计时范围 | 框架累计时间（秒） |
|---|---|---:|
| FP32、BF16 和无 RMSNorm 三次试跑 | 每次 100 步 | 39.89 |
| 混合精度正式对照 | 两组各 5,000 步 | 1,160.02 |
| 首次无 RMSNorm 运行 | 仅统计到第 3,500 步的已保存日志 | 326.87（下限近似值） |
| RMSNorm 补跑 | 两组各 3,500 步 | 662.42 |

按未舍入的时间相加，已记录的运行时间下限约为 **2,189.20 秒（36.49 分钟）**。首次消融复用了 FP32 基线，只计一次。失败运行最后 83 次完成更新及报错所耗时间无完整记录。总计不含实例空闲、环境配置、生成与下载时间，不能直接换算为平台账单。

## 4　生成比较

### 4.1　精度对照

两个最终 checkpoint 都由实验框架加载，以 FP32 权重生成。提示词为 `Once upon a time`，最多 128 个新 Token，种子 42，temperature 1.0，top-p 0.9，遇 EOS 停止。以下为各组第一次输出，含提示词。

#### FP32 · 128 个新 Token，达到生成上限

```text
Once upon a time, there was a big bunny. The bunny was very interesting. He had lots of fur and warm eyes. He wanted to find something special to do.
One day, a little bird came to the meadow. The bird wanted to be friends with the bunny. The bunny said, "Hi, little bunny! Let's play together!" The bunny and the bunny played all day. They laughed and had fun.
After some time, the bunny and the bunny played all day. They had lots of fun and became best friends. The little bunny learned that helping others is important too. From that day on, the bunny and the bunny
```

#### BF16 · 128 个新 Token，达到生成上限

```text
Once upon a time, there was a big bunny. The bunny was very playful and fast. The bunny lived in a pond. The bunny was very good at its home. The bunny liked to play with the bunny and keep him happy.
One day, the bunny saw a big pile of junk. He wanted to play with it. The bunny tried to cross the wreck, but it was too heavy. The bunny got tired and tried to take a nap.
The bunny slept very well. Then, he waited for his friends to catch the bunny. But, he did not sleep. His friends were worried. The bunny tried to hide, but he
```

两段文本都从一只大兔子开始，句子基本成形，但叙事的指代和因果关系仍不稳定。FP32 开头引入小鸟，随后连续使用 “the bunny and the bunny”，弱化了两个角色的区别。BF16 写兔子睡得很好，随后又写它没有睡，缺少解释这一转变的情节。两个样本都在达到 128 个新 Token 时中断，均未生成 EOS。仅凭这两个样本无法给两组的生成质量排序。

### 4.2　归一化对照

两组都从最终 checkpoint 读取权重，用 `Once upon a time` 作为提示，设置 temperature 为 1.0，top-p 为 0.9，种子 42，最多生成 128 个新 Token。原始文本含提示词。

#### RMSNorm · 生成 128 个新 Token，达到长度上限

```text
Once upon a time, there was a big hospital. The ghost was very interesting. He did not like this nice monster, so he had to go home.
One day, a little girl came to the hospital. She wanted to go to the people at the my house. The Sarah was very sad. She looked and looked, but she could not find her mom.
Then, a nice girl named Sally had her room. She put her toys in the closet and smiled. She said, "Let's keep my room clean and nice and clean toys." Sally felt better and cleaned her room.
As they walked, they saw a pretty rainbow in
```

#### 无 RMSNorm · 生成 128 个新 Token，达到长度上限

```text
Once upon a time, there was a big screen. Tom was very bright and liked to drive a lot. He loved to ride his red bike and rode all day long. He rode his bike around the yard, laughing and barking.
One day, Tom saw a little girl named Sue. Sue was a bit careless. Tom wanted to ride his bike so he could go up and down in the street. So Tom was scared to go to a little boy who was also alone. He walked up to Sue and said, "Please, Tom, let me go." Sue was not scared anymore. She and Tom were safe and happy.
The moral of
```

保留 RMSNorm 的样本从医院转向整理房间，人物从 Sarah 换到 Sally，衔接较弱。无归一化的样本围绕 Tom 骑车展开，但让 Tom 对 Sue 说出 “Please, Tom, let me go.”，说话人与称呼不一致。两段都因达到长度上限而中断。单条样本不足以判定整体生成质量。

原始生成记录含完整 ID 和采样配置，分别为 [FP32](../docs/experiments/m5/samples/fp32.json)、[BF16](../docs/experiments/m5/samples/bf16.json)、[RMSNorm](../docs/experiments/m5/samples/rmsnorm.json) 和[无 RMSNorm](../docs/experiments/m5/samples/no_norm.json)。

## 5　解释与局限

### 5.1　混合精度是否支持假设？

**精度假设得到多大程度的支持？** BF16 的峰值分配显存降低了 31.08 MiB，端到端吞吐量却下降了 11.00%。验证损失增加 0.00042。三项预期中，显存节省得到了支持，提速没有得到支持，模型质量是否等效仍缺少证据。

**为什么没有观察到提速？** BF16 比 FP32 多用 67.52 秒。剔除易受验证与保存影响的区间后，BF16 每个普通训练步仍多用约 12.88 毫秒，说明时间差也存在于训练步骤中。模型宽度 256，微批次只有 8 条，手写的注意力和激活函数包含多次独立算子调用。较小矩阵、精度转换与调度开销可能抵消低精度矩阵乘法的收益。本次没有逐算子计时，无法确定主因。

**为什么显存没有减半？** 混合精度只让部分中间张量使用 BF16。模型参数和 AdamW 状态仍保持 FP32，交叉熵也转回 FP32。降低部分张量的存储精度，只影响了总分配量中的一部分。

**哪些因素限制了结论？** 只有一个随机种子，且固定先跑 FP32，后跑 BF16。缓存、温度、时钟频率及系统负载可能影响速度。验证前向沿用各自的训练精度，因此验证差异也包含推理计算的舍入影响。没有预先设定质量等效界限，不能据此宣称两者等效。单个提示词也不足以评价生成质量。若后续预算允许，建议优先交换两组运行顺序并增加随机种子，检验速度差是否稳定，同时用统一评估精度检查验证差异。

### 5.2　移除 RMSNorm 的收益和风险

RMSNorm 根据每个位置隐藏向量的均方根缩放输入。移除它后，子层输入的尺度会更直接地受残差累积影响，可能让优化对步长更敏感。第 3,584 步检测到非有限梯度范数，能确定的是异常发生时的检查环节。由于缺少故障前的逐步梯度记录，无法定位最先出现异常的算子，也无法证明具体成因。

逐步对比原运行和补跑，在各自前 3,500 步中，每一步训练损失、学习率及所有共同验证点的损失差均为 0。补跑复现了这一种子下的轨迹，不能作为独立随机重复。原运行在第 3,500 步验证点的累计吞吐量差为 16.73%，补跑按完整汇总时间为 27.94%。前者未包含末次保存，两次运行的系统负载也可能不同，不能把某一次的加速比例当成固定收益。两组均在触发异常的步数之前停止，因此本次补跑无法验证更长训练的稳定性。本次只检验学习率日程相同、同时移除 9 处 RMSNorm 的影响，无法区分各个位置的作用，也无法判断重新调参后是否仍会发散。

在本次配置下，移除归一化能提高吞吐量，同时验证困惑度上升 7.21%，符合预先提出的效率与质量权衡。若有后续预算，优先在预先固定的 5,000 步预算下用新种子重复两组，记录每步裁剪前梯度范数，检查非有限值能否复现。

## 附录　复现与验收

仅回归代码时执行 `python -m lab_tools.check m5`。下列完整验收命令还需要本地的训练记录、清单和 checkpoint。

```sh
.venv/bin/python -m lab_tools.check m5 --submission var/m5_formal_20261216_0928/m5_submission/submission.json
.venv/bin/python -m lab_tools.check m5 --submission var/m5_norm3500_20261216_1012/m5_submission/submission.json
```
