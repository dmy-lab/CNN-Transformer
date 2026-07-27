# CNN-Transformer

> A few-shot CNN–Transformer framework for gas recognition under sensor drift.

## 项目简介

气体传感器在长期使用过程中会受到老化、环境变化和器件差异的影响，导致不同采集批次之间出现明显的数据分布偏移，即**传感器漂移（sensor drift）**。在目标批次标注样本有限的情况下，传统监督学习模型通常难以保持稳定的识别性能。

本项目结合 CNN、Transformer 和原型小样本学习，研究少量目标域标注样本条件下的跨批次气体识别问题。CNN 用于提取局部响应特征，Transformer 用于建模全局依赖，类别原型和多头注意力相似度用于完成少样本分类。

代码包含两组实验：

- **Experiment 1：闭集跨批次识别。** 源域和目标域具有相同的类别集合。
- **Experiment 2：新类别小样本适应。** 源域训练时移除一个类别，目标域使用少量标注样本学习包括新类别在内的类别原型。

仓库同时提供 UCI Gas Sensor Array Drift Dataset 和 CQU 数据格式的实现。UCI 数据已包含在仓库中；CQU 数据未公开，需要使用者自行准备。

## 方法概述

模型的主要流程如下：

1. 对每条传感器样本进行标准化；
2. 从每个类别采样支持集（support set）和查询集（query set）；
3. 对支持集加入高斯噪声进行数据增强；
4. 使用并行 CNN–Transformer 编码器提取 256 维特征；
5. 对同类支持样本取均值，得到类别原型；
6. 使用多头注意力计算查询样本与各类别原型的相似度；
7. 在目标批次上使用少量标注样本微调特征编码器。

```mermaid
flowchart LR
    A["传感器样本"] --> B["标准化与任务采样"]
    B --> C["CNN–Transformer 编码器"]
    C --> D["类别原型"]
    C --> E["查询特征"]
    D --> F["多头注意力相似度"]
    E --> F
    F --> G["类别预测"]
```

默认实验采用 4-shot 支持集和每类 8 个查询样本。编码器由 6 个 CNN–Transformer 并行模块组成，最终输出 256 维嵌入；相似度模块使用 8 个注意力头。

## 目录结构

> 项目目录沿用原始名称 `experment1` 和 `experment2`，运行命令时请保持该拼写。

```text
CNN-Transformer/
├── README.md                         # 项目说明与复现指南
├── requirements.txt                 # Python 依赖
├── .gitignore                       # Git 忽略规则
├── .idea/                           # PyCharm 工程配置，与实验方法无关
│
├── experment1/                      # 实验一：闭集跨批次识别
│   ├── data/
│   │   ├── batch1.csv               # UCI 源域训练数据
│   │   └── batch2.csv ... batch10.csv
│   │                                # UCI 目标批次数据
│   ├── models/.gitkeep              # 模型权重保存目录
│   ├── logs/.gitkeep                # TensorBoard 日志目录
│   ├── src_cnn_transformer_uci/     # UCI 数据实现，输入形状为 [N, 8, 16]
│   └── src_cnn_transformer_cqu/     # CQU 数据实现，输入形状为 [N, 32, 1]
│
└── experment2/                      # 实验二：新类别小样本适应
    ├── data/
    │   ├── batch1.csv               # UCI 源域数据
    │   └── batch2.csv ... batch10.csv
    │                                # UCI 目标批次数据
    ├── models/.gitkeep              # 预训练及微调权重目录
    ├── logs/.gitkeep                # TensorBoard 日志目录
    ├── src_cnn_transformer_uci/     # UCI 新类别适应实现
    └── src_cnn_transformer_cqu/     # CQU 新类别适应实现
```

### 源码文件说明

两个数据路径中的同名文件功能一致，区别主要在输入维度和标签处理方式。

| 文件 | 作用 |
|---|---|
| `config.py` | 数据路径、设备选择和训练超参数 |
| `process.py` | 数据读取、标准化、少样本任务采样和高斯增强 |
| `model.py` | 主 CNN–Transformer 特征编码器 |
| `new_model.py` | CQU 路径中的探索性通道注意力模型 |
| `attention_similarly.py` | 主多头注意力原型相似度模块 |
| `attention_similarly_removeV_softmax.py` | 注意力结构消融模块 |
| `attention_similarly_total.py` | 完整注意力对照模块 |
| `model_base_residual.py` | 基础 CNN 残差对照模型 |
| `model_remove_cnn.py` | 历史命名的模型消融文件，以源码实现为准 |
| `model_remove_transformer.py` | 移除 Transformer 的纯 CNN 模型 |
| `train.py` | 在源域数据上进行 episodic 预训练 |
| `finetune.py` | 使用目标批次少量标注样本微调 |
| `evaluate.py` | 重复采样并统计目标批次准确率 |
| `train_no_aug.py` / `finetune_no_aug.py` / `evaluate_no_aug.py` | 无数据增强实验 |
| `*_base_residual.py` | 基础残差消融实验 |
| `*_remove_cnn.py` | 与历史 `model_remove_cnn.py` 配套的实验 |
| `*_remove_transformer.py` | 无 Transformer 消融实验 |
| `*_attention_removeV_softmax.py` | 注意力结构消融实验 |
| `*_total.py` | 完整注意力对照实验 |
| `test_similarly*.py` | 相似度模块的前向计算测试 |

`__pycache__/` 和 `*.pyc` 为 Python 自动生成的缓存文件，不属于实验代码。

## 数据集

### UCI Gas Sensor Array Drift Dataset

UCI 数据集包含 13,910 条气体传感器测量记录，共 10 个时间批次、6 种气体、16 个传感器，每条样本包含 128 个特征。

- 官方页面：[UCI Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset)
- 数据格式：首列为标签，后续 128 列为特征；
- 模型输入：将 128 维特征重排为 `[N, 8, 16]`；
- `batch1.csv` 用作源域，其余批次用于微调和测试。

### CQU 数据

CQU 脚本需要以下文件：

```text
data/s1.csv    # 源域数据
data/s2.csv    # 目标域数据
data/s3.csv    # 目标域数据
```

每条样本的首列为标签，后续为 32 维特征，模型输入形状为 `[N, 32, 1]`。这些数据未包含在当前公开仓库中。

## 环境安装

推荐使用 Python 3.11。程序会自动检测 CUDA；没有可用 GPU 时将使用 CPU。

```bash
git clone https://github.com/dmy-lab/CNN-Transformer.git
cd CNN-Transformer

python -m venv .venv
pip install -r requirements.txt
pip install tensorboard
```

`requirements.txt` 中的 PyTorch 版本对应特定 CUDA 环境。如果安装失败，请根据本机环境参考 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)。

## 运行方法

以下命令均在仓库根目录执行。

### Experiment 1：UCI 闭集实验

```bash
# 源域预训练
python experment1/src_cnn_transformer_uci/train.py

# 目标批次微调
python experment1/src_cnn_transformer_uci/finetune.py

# 目标批次评估
python experment1/src_cnn_transformer_uci/evaluate.py
```

生成的模型保存在 `experment1/models/`，训练日志保存在 `experment1/logs/`。

### Experiment 1：CQU 闭集实验

准备 `s1.csv`–`s3.csv` 后运行：

```bash
python experment1/src_cnn_transformer_cqu/train.py
python experment1/src_cnn_transformer_cqu/finetune.py
python experment1/src_cnn_transformer_cqu/evaluate.py
```

### Experiment 2：新类别小样本适应

Experiment 2 没有单独的预训练脚本。运行前，需要在 `experment2/models/` 中准备与当前模型兼容的源域预训练权重。

```bash
# UCI
python experment2/src_cnn_transformer_uci/finetune.py
python experment2/src_cnn_transformer_uci/evaluate.py

# CQU
python experment2/src_cnn_transformer_cqu/finetune.py
python experment2/src_cnn_transformer_cqu/evaluate.py
```

各脚本中的目标批次范围由 `range(...)` 设置。如需复现特定批次，请检查对应的 `finetune.py` 和 `evaluate.py`。

### 消融实验

Experiment 1 提供无数据增强、基础残差、无 Transformer 和不同注意力结构等消融实验。每组实验均按照以下顺序运行：

```bash
python experment1/src_cnn_transformer_uci/train_<variant>.py
python experment1/src_cnn_transformer_uci/finetune_<variant>.py
python experment1/src_cnn_transformer_uci/evaluate_<variant>.py
```

其中 `<variant>` 可替换为：

```text
no_aug
base_residual
remove_cnn
remove_transformer
attention_removeV_softmax
total
```

## 实验结果

以下结果来自评估脚本末尾保存的实验记录，本次 README 更新未重新训练模型。

| 实验 | 数据集 | 评估批次 | 平均准确率 |
|---|---|---|---:|
| Experiment 1 | UCI | Batch 2–10 | 93.98% |
| Experiment 1 | CQU | Split 2–3 | 74.59% |
| Experiment 2 | UCI | 已记录批次 | 91.10% |
| Experiment 2 | CQU | Split 2–3 | 78.22% |

Experiment 1 的主要消融结果如下：

| 方法 | UCI 平均准确率 | CQU 平均准确率 |
|---|---:|---:|
| CNN–Transformer（主模型） | **93.98%** | **74.59%** |
| 无数据增强 | 85.98% | 60.62% |
| 基础残差模型 | 87.10% | 54.00% |
| 无 Transformer | 86.43% | 26.08% |
| 无 V 注意力变体 | 85.90% | 67.24% |
| 完整注意力变体 | 83.53% | 74.35% |

由于任务采样具有随机性，重新运行得到的结果可能存在小幅波动。

## 复现说明

- 当前仓库未提交训练好的模型权重；
- CQU 数据未公开，相关实验需要自行准备数据；
- 代码未统一设置随机种子；
- 部分批次范围和检查点名称直接写在脚本中，运行前请核对；
- Experiment 1 UCI 的部分评估脚本使用了不同的 `AVG_EPOCH`/`AVG_EPOCHS` 配置名称；
- Experiment 2 UCI 的微调和评估脚本使用了不同的 `batch`/`s` 检查点命名方式。

上述内容是对当前公开代码状态的说明，未对原有实验代码进行修改。

## Citation

论文公开后，请将以下信息替换为正式的论文引用：

```bibtex
@article{YOUR_CITATION_KEY,
  title   = {YOUR_PAPER_TITLE},
  author  = {YOUR_AUTHOR_LIST},
  journal = {YOUR_JOURNAL_OR_CONFERENCE},
  year    = {YOUR_PUBLICATION_YEAR},
  doi     = {YOUR_DOI}
}
```

使用 UCI 数据时，请同时引用：

```bibtex
@misc{vergara2012gas,
  author       = {Vergara, Alexander},
  title        = {Gas Sensor Array Drift Dataset},
  year         = {2012},
  howpublished = {UCI Machine Learning Repository},
  doi          = {10.24432/C5RP6W}
}
```

## English Summary

This repository presents a few-shot CNN–Transformer framework for gas recognition under sensor drift. Local and global sensor-response features are extracted by parallel CNN and Transformer branches. Class prototypes are computed from a small labeled support set, and multi-head attention is used to classify query samples according to their similarity to those prototypes.

Two settings are evaluated: closed-set cross-batch recognition and few-shot adaptation to an additional class. Implementations are provided for the public UCI Gas Sensor Array Drift Dataset and an unreleased CQU-format dataset. Please refer to the sections above for data preparation, training, fine-tuning, evaluation, and ablation commands.
