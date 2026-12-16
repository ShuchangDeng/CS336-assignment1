# 训练配置

[返回项目首页](../README.md) · [课程资源说明](../docs/resources.md) · [实际实验结果](../docs/experiments/README.md)

`total_steps` 决定本次目标步数，`schedule_steps` 决定学习率日程。一个优化器更新处理的 token 数等于微批量大小 × 累积次数 × 上下文长度。

| 用途 | 配置 | 目标步数 / 日程 | 本项目中的使用方式 |
|---|---|---:|---|
| CPU 连通性检查 | [debug.json](debug.json) | 40 / 40 | 小模型，暂停和恢复验证 |
| M4 短训练 | [m4_pilot.json](m4_pilot.json) | 500 / 500 | 第 10 步暂停，恢复后共 500 步 |
| 精度基线 | [m5_baseline.json](m5_baseline.json) | 5,000 / 5,000 | FP32，保留 RMSNorm |
| 精度候选 | [m5_bf16.json](m5_bf16.json) | 5,000 / 5,000 | 只改 `training.precision` |
| 首次消融 | [m5_no_norm.json](m5_no_norm.json) | 5,000 / 5,000 | [完成 3,583 次更新后中止](../docs/experiments/rmsnorm/failure.json) |
| 消融补跑基线 | [m5_rmsnorm_3500.json](m5_rmsnorm_3500.json) | 3,500 / 5,000 | FP32，保留 RMSNorm |
| 消融补跑候选 | [m5_no_norm_3500.json](m5_no_norm_3500.json) | 3,500 / 5,000 | 只改 `model.use_norm`，两次补跑都从头初始化 |

实际 M5 试跑在对应的 5,000 步配置下于第 100 步主动暂停。试跑不计入正式对照，补跑预算在首次消融失败后选定。

另保留三个课程示例：[500 步试跑](m5_trial.json)、[关闭 RoPE](m5_no_rope.json)和[原规模选做](original_optional.json)。它们未作为本次 M5 正式运行提交。
