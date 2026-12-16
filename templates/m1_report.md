# M1 报告 · 字节级 BPE 分词器

[课程要求](../docs/m1_tokenizer.md) · [原始空白模板](https://github.com/ShuchangDeng/CS336-assignment1/blob/c5cbf11ea21a73704b873a8e71450c8febfd5213/templates/m1_report.md) · [任务位置与测试](../docs/experiments/README.md#m1)

## 1　代码版本与实验环境

- 实现提交为 `34a8e34`。[`naive.py`](../tokenizer_lab_code/naive.py) 完成 A1–A4，[`tokenizer.py`](../tokenizer_lab_code/tokenizer.py) 完成 C1–C2。
- 2026 年 12 月 16 日在 `c4be60e` 上复核，两个实现文件与实现提交及[仓库当前实现](../tokenizer_lab_code/)一致。复核环境为 macOS 27.2.1、ARM64、CPU、Python 3.12.16、regex 2026.3.32、pytest 9.0.2。

## 2　验收命令与结果

在项目根目录激活虚拟环境后执行 `python -m lab_tools.check m1`，结果为 **49 项全部通过**。其中基础设施 25 项、朴素训练 10 项、编解码 10 项、文件读写 3 项、PDF 接口 1 项。[验收日志](../docs/experiments/m1/check_m1.txt)末行记录如下。

```text
============================== 49 passed in 0.20s ==============================
```

复核时重新生成的预分词计数、词表、合并规则和逐轮记录均与原结果一致。[复核数据](../docs/experiments/m1/checks.json)

## 3　语料、目标/实际词表大小、前几轮合并

使用课程小语料 [`tokenizer_lab_data/tiny.txt`](../tokenizer_lab_data/tiny.txt)，共 264 字节。以 `<|endoftext|>` 为文档边界，单进程预分词得到 31 种普通片段，共出现 58 次。**目标词表 280 项，实际词表 280 项**，由 256 个单字节、1 个特殊标记和 23 次合并产生的新词条组成。

每轮在片段内部统计相邻对，按片段出现次数加权，选出频次最高的相邻对，从左到右执行非重叠合并。前六轮如下，␠ 表示一个空格。表中轮次从 1 开始，[原始记录](../docs/experiments/m1/trace.json)的 `step` 从 0 开始。

| 轮次 | 左项 | 右项 | 加权频次 | 合并结果 | 新 ID |
|---:|:---|:---|---:|:---|---:|
| 1 | h | e | 10 | he | 257 |
| 2 | t | he | 7 | the | 258 |
| 3 | a | n | 7 | an | 259 |
| 4 | a | t | 6 | at | 260 |
| 5 | a | a | 6 | aa | 261 |
| 6 | ␠ | the | 5 | ␠the | 262 |

## 4　`aaa` 的统计与合并为何不同

统计时要数出所有相邻位置。`aaa` 中第 1–2 位和第 2–3 位各有一个 `aa`，所以一次出现贡献 2 次计数。若该片段出现 3 次，加权频次为 6。

合并时一个位置只能使用一次。从左向右合并第一个 `aa` 后，中间的 `a` 已经用过，结果只能是 `(aa, a)`。用本次词表编码 `aaa` 得到 `[261, 97]`。

## 5　tie-break 与编码 merge rank 的含义

**tie-break 用于训练时的同频选择。** 频次相同时，比较左右两个字节串组成的元组，取字典序较大者。第 2 轮中，`(t, he)` 与 `(a, n)` 的频次都是 7。首项 `t` 大于 `a`，因此先合并得到 `the`。

**merge rank 用于编码时的规则选择。** 每条合并规则在训练中都有固定的先后顺序。编码新文本时，在当前片段能匹配的规则中，优先应用排名最小的一条。每轮合并后重新查找，直到没有可用规则。新文本中的局部频次不会改变已经学到的优先级。

## 6　中文、emoji、特殊 token 的编码解码记录

以下按“原文 → token ID → 解码结果”列出[全部 9 条样例](../docs/experiments/m1/roundtrip.json)，均逐字符还原。

1. `你好` → `[278]` → `你好`
2. `🙂` → `[240, 159, 153, 130]` → `🙂`
3. `你好，hello world!🙂` → `[278, 273, 266, 270, 111, 279, 100, 33, 240, 159, 153, 130]` → `你好，hello world!🙂`
4. `he` → `[257]` → `he`
5. `h<|endoftext|>e` → `[104, 256, 101]` → `h<|endoftext|>e`
6. `你好<|endoftext|>🙂` → `[278, 256, 240, 159, 153, 130]` → `你好<|endoftext|>🙂`
7. `<|endoftext|><|endoftext|>` → `[256, 256]` → `<|endoftext|><|endoftext|>`
8. `aaa` → `[261, 97]` → `aaa`
9. `hello` → `[266]` → `hello`

`你好` 经多次合并成为一个词条，`🙂` 则对应四个单字节词条。解码时先拼接全部字节，再统一按 UTF-8 解码，否则可能把一个字符拆开。对比第 4、5 条，特殊标记独占 ID 256，左右两侧的 `h` 和 `e` 不能跨越该标记合并。

## 7　为什么 roundtrip 不能独立证明编码正确

往返验证只检查 `decode(encode(text)) == text`。例如 `[104, 101]` 和 `[257]` 都能解码为 `he`。直接逐字节输出也能还原原文，却跳过了训练得到的第一条合并规则。

还需检查具体 ID 和合并顺序。在[单独构造的测试词表](../docs/experiments/m1/checks.json)中，`abc` 在 `ab` 优先时编码为 `[256, 99]`，在 `bc` 优先时编码为 `[97, 257]`。两者都能还原原文，只有比对规则和 ID 才能区分优先级是否正确。

## 8　选做 B 版 · 两版一致性、重复计时、资源条件与解释

未实现增量 BPE。本次只验收朴素版本，没有两版逐轮一致性或重复计时结果。

## 9　选做原规模训练 · TinyStories 10K / OWT 32K 的数据来源与实际规模、缓存校验和、训练版本、模型文件路径、目标/实际词表大小

未开展全量 TinyStories 或 OWT 词表训练。M4、M5 使用的 10,000 项词表来自[自行抽取的 TinyStories 子集](../docs/experiments/m4/report.md)，与本报告第 3 项的课程小词表分开记录。

## 10　选做原规模训练 · 预分词/缓存读取/BPE 训练/整条命令耗时、峰值内存及测量方法、实际 CPU 型号与预分词进程数

未运行上述原规模实验，因此没有对应的分项耗时、峰值内存或并行资源测量。第 2 项的耗时仅对应课程测试。

## 11　选做语料分析 · 最长普通 token（bytes 长度及解释）、两种词表差异、验证文档压缩率与跨语料表现

未做两种原规模词表的对照分析。第 6 项验证了小词表的编码和解码，不能据此推断跨语料压缩效果。

## 附录 A　完整合并记录与词表

ID 0–255 分别对应数值相同的单字节，ID 256 对应 `<|endoftext|>`。下表按训练顺序列出其余 23 个词条。左右两项以十六进制表示，直接拼接即可得到新词条的完整字节序列。␠ 表示空格，尚未构成完整 UTF-8 字符的字节用 `\x` 转义显示。

| 轮次 | 左项（hex） | 右项（hex） | 加权频次 | 新 ID | 词条 |
|---:|:---|:---|---:|---:|:---|
| 1 | `68` | `65` | 10 | 257 | `he` |
| 2 | `74` | `6865` | 7 | 258 | `the` |
| 3 | `61` | `6e` | 7 | 259 | `an` |
| 4 | `61` | `74` | 6 | 260 | `at` |
| 5 | `61` | `61` | 6 | 261 | `aa` |
| 6 | `20` | `746865` | 5 | 262 | `␠the` |
| 7 | `ef` | `bc` | 3 | 263 | `\xef\xbc` |
| 8 | `6c` | `6f` | 3 | 264 | `lo` |
| 9 | `6c` | `6c6f` | 3 | 265 | `llo` |
| 10 | `6865` | `6c6c6f` | 3 | 266 | `hello` |
| 11 | `63` | `6174` | 3 | 267 | `cat` |
| 12 | `62` | `616e` | 3 | 268 | `ban` |
| 13 | `616e` | `61` | 3 | 269 | `ana` |
| 14 | `20` | `77` | 3 | 270 | `␠w` |
| 15 | `20` | `636174` | 3 | 271 | `␠cat` |
| 16 | `20` | `62616e` | 3 | 272 | `␠ban` |
| 17 | `efbc` | `8c` | 2 | 273 | `，` |
| 18 | `e5` | `a5` | 2 | 274 | `\xe5\xa5` |
| 19 | `e5a5` | `bd` | 2 | 275 | `好` |
| 20 | `e4` | `bd` | 2 | 276 | `\xe4\xbd` |
| 21 | `e4bd` | `a0` | 2 | 277 | `你` |
| 22 | `e4bda0` | `e5a5bd` | 2 | 278 | `你好` |
| 23 | `72` | `6c` | 2 | 279 | `rl` |

## 附录 B　复现实验

在项目根目录激活虚拟环境后，使用新的输出目录复现小词表实验。

```sh
python -m tokenizer_lab_code.cli pretokenize --input tokenizer_lab_data/tiny.txt --output var/m1_repro/counts.json
python -m tokenizer_lab_code.cli train --cache var/m1_repro/counts.json --variant naive --vocab-size 280 --trace --output var/m1_repro/tokenizer.json
python -m tokenizer_lab_code.cli encode --model var/m1_repro/tokenizer.json --text "你好，hello world!🙂"
python -m lab_tools.check m1
```

[验收日志](../docs/experiments/m1/check_m1.txt) · [小词表](../docs/experiments/m1/tokenizer.json) · [逐轮合并记录](../docs/experiments/m1/trace.json) · [编解码记录](../docs/experiments/m1/roundtrip.json) · [小语料](../tokenizer_lab_data/tiny.txt)
