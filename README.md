# CS336 Assignment 1 · 从字节到语言模型

基于 [Stanford CS336](https://github.com/stanford-cs336/assignment1-basics) 的[课程改编版](https://github.com/JLiu-1/CS336-assignment1)，实现字节级 BPE、Transformer、AdamW、可恢复训练和文本采样，并且在 RTX 4090 上比较了混合精度与 RMSNorm 对速度、显存及验证损失的影响。

**[逐项代码位置与正确性证据](docs/experiments/README.md)** · [配置索引](configs/README.md) · [课程原说明](docs/README.md)

**课程报告**　[M1 分词器](templates/m1_report.md) · [M2 Transformer](templates/m2_report.md) · [M3 优化](templates/m3_report.md) · [M4 训练与生成](templates/m4_report.md) · [M5 两组对照实验](templates/m5_report.md)

## M1–M5 完成情况

每行最后一列是截至该阶段的累计测试数。点击阶段可定位到具体任务、函数和行号。

| 阶段 | 完成内容 | 验证结果 | 累计通过 |
|---|---|---|---:|
| [M1](docs/experiments/README.md#m1) | A1–A4、C1–C2 · BPE 与编解码 | 280 项词表，23 轮合并，9 个样例往返一致 | 49/49 |
| [M2](docs/experiments/README.md#m2) | T1–T11 · Transformer 前向与反向传播 | 修改未来输入后前缀最大差为 0，21 个参数张量均有有限梯度 | 68/68 |
| [M3](docs/experiments/README.md#m3) | O1–O5 · 损失、优化器、调度与裁剪 | AdamW 小规模实验损失从 6.2433 降至 0.0040 | 77/77 |
| [M4](docs/experiments/README.md#m4) | S1–S3、G1–G3 · 训练、恢复与生成 | CPU 训练 500 步，验证损失从 9.2222 降至 2.7962 | 86/86 |
| [M5](docs/experiments/README.md#m5) | 精度与归一化两组独立对照 | 各组清单分别通过实验产物检查 | 91/91 |

M1 采用朴素 BPE，增量版为未实现的选做项。

M4、M5 使用自制 TinyStoriesV2-GPT4 子集和 10K 词表。

## RTX 4090 实验结果

各组内部固定种子 42、训练 token 数和验证窗口。每次评估覆盖 131,072 个目标。显存指 PyTorch 峰值分配量。

| 对照 | 步数 | 验证损失 | 吞吐量（tokens/s） | 峰值显存（MiB） |
|---|---:|---:|---:|---:|
| [FP32 → BF16](docs/experiments/m5/summary.csv) | 5,000 | 1.92347 → 1.92389 | 74,984 → 66,735 | 754.55 → 723.47 |
| [保留 → 移除 RMSNorm](docs/experiments/m5/norm3500/summary.csv) | 3,500 | 1.96764 → 2.03723 | 77,114 → 98,663 | 754.55 → 718.20 |

BF16 节省 31.08 MiB，吞吐量下降 11.00%。移除 RMSNorm 后吞吐量提高 27.94%，验证困惑度上升 7.21%。首次无归一化运行在第 3,584 步[因梯度范数非有限而停止](docs/experiments/rmsnorm/report.md)。随后才选定 3,500 步预算，从头补跑两组。结果仅覆盖单个种子和该预算。

![RMSNorm 对照中验证损失随训练量的变化](docs/experiments/m5/norm3500/curve.svg)

[精度对照曲线](docs/experiments/m5/curve.svg) · [按时间比较精度](docs/experiments/m5/time_curve.svg) · [按时间比较归一化](docs/experiments/m5/norm3500/time_curve.svg) · [首次失败记录](docs/experiments/rmsnorm/failure.json)

## 相对课程仓库的文件变更

以课程起点 [`3b96687`](https://github.com/JLiu-1/CS336-assignment1/tree/3b966875aabed4e4996b805ea4b40194c7da9978) 为基准。算法实现集中在 [`34a8e34`](https://github.com/ShuchangDeng/CS336-assignment1/commit/34a8e34e312954b0366f728ba09a213813eff75f)。课程测试、适配器和训练框架入口保持原样。

| 类别 | 文件与用途 |
|---|---|
| 修改 · M1 | [逐项报告](templates/m1_report.md)与[验收记录](docs/experiments/m1)，[naive.py](tokenizer_lab_code/naive.py) 训练 BPE，[tokenizer.py](tokenizer_lab_code/tokenizer.py) 编码和解码 |
| 修改 · M2 | [layers.py](transformer_lab_code/layers.py) 基础层，[attention.py](transformer_lab_code/attention.py) 注意力与 RoPE，[model.py](transformer_lab_code/model.py) 残差与完整前向 |
| 修改 · M3 | [losses.py](training_lab_code/losses.py) 交叉熵，[optimizer.py](training_lab_code/optimizer.py) AdamW、调度和裁剪 |
| 修改 · M4 | [data.py](training_lab_code/data.py) 采样，[student.py](training_lab_code/student.py) 训练与验证，[sampling.py](generation_lab_code/sampling.py) 生成 |
| 新增 · M5 | [BF16](configs/m5_bf16.json)、[首次关闭归一化](configs/m5_no_norm.json)、[补跑基线](configs/m5_rmsnorm_3500.json)、[补跑候选](configs/m5_no_norm_3500.json) 四份配置，复用课程开关 |
| 新增 · 证据 | [实验目录](docs/experiments/README.md)收录任务索引、[M4](docs/experiments/m4)、[M5](docs/experiments/m5) 和[中止运行](docs/experiments/rmsnorm)的报告、曲线与轻量核验记录 |
| 课程报告 | 填写 [M1–M5 报告](templates/)，附 [M2 测量记录](docs/experiments/m2)和 [M3 优化实验](docs/experiments/m3) |
| 文档与本地文件 | 更新本页和 [.gitignore](.gitignore)，新增[课程入口](docs/README.md)和[配置索引](configs/README.md) |

## 复核入口

从项目根目录运行。已配置好依赖的环境使用 `--no-sync`，避免改动当前 PyTorch 环境。环境准备见[课程指南](docs/course_guide.md)。

```sh
uv run --no-sync python -m lab_tools.check m5
```

将 `m5` 替换为 `m1` 至 `m4` 可检查前序阶段。上面的命令只运行代码测试。[实验产物验收](docs/experiments/README.md#实验产物验收)还需要本地 `var/` 记录和原 checkpoint。仓库不包含原始语料、训练权重或个人提交包。

[课程指南](docs/course_guide.md) · [PDF 接口对照](docs/pdf_interfaces.md) · [中文讲义](cs336_assignment1_basics_zh_cn.pdf) · [英文讲义](cs336_assignment1_basics.pdf) · [许可证](LICENSE)
