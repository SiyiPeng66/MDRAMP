# MDRAMP

[English](README.md) | [简体中文](README-Zh.md)

用于抗菌肽公开数据预训练、迭代校准、MIC 预测与候选序列生成。

## 安装

安装 [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 或 Conda，在项目根目录执行：

```bash
conda env create -f environment.yml
conda activate mdramp
python main.py --help
```

项目不提供默认模型。每次运行 `calibrate`、`predict` 或 `generate` 都需要通过 `--model` 指定兼容的本地 `.json` 或 `.pt` 文件。

## 子命令说明

以下公共参数适用于 `calibrate`、`predict` 和 `generate`。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model FILE` | 必填 | 本地模型配置文件（`.json`）或检查点（`.pt`）。 |
| `--output-dir DIR` | `runs/` 下自动生成的时间戳目录 | 输出目录，不能已经存在。 |
| `--device {cpu,cuda}` | `cpu` | 计算设备；CUDA 需要 NVIDIA 驱动和支持 CUDA 的 PyTorch。 |
| `--threads N` | `2` | CPU 线程数。 |
| `--seed N` | `11` | 随机种子。 |
| `--help` | — | 查看对应命令的帮助。 |

### 迭代校准：`calibrate`

使用实验观测更新 MIC 预测头，编码器和专家保持冻结。

**输入：** CSV或者TSV格式文件，每行一条观测，列名区分大小写。输入文件的每一列的内容和定义如下：

| 列名 | 必需 | 说明 |
|---|---|---|
| `sequence` | 是 | 氨基酸序列。 |
| `mic` | 是 | 原始尺度 MIC，单位 μg/mL，例如 `8` 或 `>128`。 |
| `id` | 否 | 多肽编号。 |
| `strain` | 否 | 实验菌株，用于追溯。 |
| `round` | 否 | 实验轮次。 |

输入示例见 [`demo/experiments.csv`](demo/experiments.csv)。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input FILE` | 必填 | 实验数据表。 |
| `--epochs N` | `100` | 校准轮数。 |
| `--batch-size N` | `32` | 校准批大小。 |
| `--learning-rate X` | `0.0001` | 校准学习率。 |

### 活性预测：`predict`

使用训练的模型，为每条肽输出一个 MIC。

**输入：** FASTA、CSV、TSV。如果是表格，则必需包括 `sequence` 列。

```csv
id,sequence
Test1,FLRRLVKWLKKM
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input FILE` | 必填 | 序列文件。 |
| `--details` | 关闭 | 额外将专家分数写入 `details.csv`。 |

**输出：** `predictions.csv`，包含 `id`、`sequence`、`predicted_mic`（μg/mL）。输入示例见 [`demo/`](demo/)。

### 候选生成：`generate`

从预训练生成器采样，经筛选、去重并通过 `--exclude FILE` 排除所提供的已测序列后，按所选模型预测的 MIC 从低到高排序。

默认只生成 13 aa 的序列。也可指定其他固定长度或长度范围，两端均包含在内，允许范围为 10–50 aa。

只有预测 MIC **小于或等于 64 μg/mL** 的候选参与排序。可用 `--max-mic` 修改阈值；数量不足时继续采样至 `--max-proposals`，不会放宽阈值。

| 参数 | 默认值 | 原理与作用 | 取值范围 | 调整效果 |
|---|---|---|---|---|
| `--count N` | `100` | 返回预测 MIC 最低的 N 条，按 MIC 升序编号。全精度 MIC 相同时按序列字母顺序排列。 | 整数，`N ≥ 1`，且不超过 `max-proposals`。 | 增大返回数量，同时按比例扩大目标候选池，通常增加采样与评分耗时；不代表平均活性更高。 |
| `--pool-multiplier N` | `3` | 将目标合格候选池大小设为 `count × N`，再从中选出 `count` 条。 | 整数，`N ≥ 1`；采样受 `max-proposals` 限制。 | 增大可扩大排序选择范围，通常增加计算量；最终得分不保证单调提高。达到候选池目标时停止采样，批次可能使实际数量略超目标。 |
| `--max-proposals N` | `20000` | 限制过滤和去重之前允许采样的序列总数。 | 整数，`N ≥ count`。 | 增大可在重复或不合格序列较多时提高凑足候选的机会，但可能延长运行；已达到目标候选池时不会继续用满额度。 |
| `--temperature X` | `1.0` | 每一步将生成器 logits 除以 X，再转换为采样概率。 | 有限实数，`X > 0`。 | 越大，概率分布越平坦，通常更多样、更随机，也可能增加不合格序列；越小，越偏向高概率氨基酸，通常更集中、易重复。`1` 保持原始 logits 尺度。 |
| `--top-p X` | `0.95` | 每一步保留按概率从高到低累计达到 X 的最小词元集合，再从中采样。 | 实数，`0 < X ≤ 1`。 | 越大，允许更多低概率选择，通常增加多样性；越小，采样更集中、可能更易重复。`1` 不进行概率尾部截断，序列长度和词元限制仍生效。 |
| `--exclude FILE` | 不设置 | 精确排除文件中列出的序列。 | FASTA、CSV、TSV 或 XLSX；表格含 `sequence` 列。 | 提供更多排除序列会缩小可用候选范围，可能需要增大采样上限；不自动排除相似序列。 |
| `--details` | 关闭 | 将专家分数及综合分数 `R_t` 另存为 `details.csv`。 | 开关参数，无需赋值。 | 开启后增加输出字段，不改变生成、MIC 或排序。 |

例如，`--count 100 --pool-multiplier 3` 表示目标是先收集 300 条合格且不重复的序列，再返回预测 MIC 最低的 100 条。若达到采样上限时只有 100–299 条合格序列，仍返回其中前 100 条；不足 100 条则报错。

温度和 `top-p` 共同控制采样：先用温度调整概率，再执行 `top-p` 截断。提高多样性不等于提高抗菌活性，最终结果仍需模型评分和实验确认。

**输出：** `candidates.csv`（`rank`、`id`、`sequence`、`predicted_mic`、`R_t`，MIC 单位 μg/mL）、`candidates.fasta` 和 `run.json`。合格候选不足时，可增加 `--max-proposals`。

使用 NVIDIA GPU 时，请按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 在 Conda 环境中安装与驱动匹配的 CUDA 版本。
