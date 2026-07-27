<div align="center">

# Hybrid CNN-Transformer Metric Learning for Few-Shot Drift Compensation of Electronic Noses

**基于混合 CNN-Transformer 度量学习的电子鼻小样本漂移补偿**

Mengyang Dong · Jie Sun

</div>

## 摘要

长期运行中的传感器老化、环境变化和设备差异会引起电子鼻响应分布偏移，并降低跨批次气体识别的稳定性。针对目标域标注样本有限的问题，本研究提出一种融合并行 CNN-Transformer 特征嵌入与纯缩放多头注意力度量的小样本漂移补偿方法。CNN 分支提取局部传感器响应，Transformer 分支建模全局传感器依赖，度量模块利用 Query-Key 缩放点积计算查询样本与类别原型的相似度。该方法在类别对称和类别非对称漂移场景下均可利用少量目标域标注样本完成跨批次适应。

*This work presents a few-shot drift compensation method that combines parallel CNN-Transformer embedding with a pure-scaled multi-head attention metric. The framework jointly models local sensor responses and global inter-sensor dependencies, enabling cross-batch adaptation with limited labeled target samples.*

**Keywords:** Electronic nose; Sensor drift compensation; Few-shot learning; CNN-Transformer; Metric learning

### 主要贡献

- **并行残差 CNN-Transformer 嵌入**：在同一特征层级联合建模局部响应模式和全局传感器依赖。
- **维度感知特征重排**：根据传感器拓扑与特征语义组织输入，以适配不同的电子鼻数据结构。
- **纯缩放多头注意力度量**：移除 Value 聚合和 Softmax，直接使用 Query-Key 缩放点积进行轻量且具有判别性的相似度估计。

## 整体框架

<p align="center">
  <img src="https://private-user-images.githubusercontent.com/217921859/626939337-66031e34-5da9-4a06-952c-04018d58395f.png?jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJnaXRodWIuY29tIiwiYXVkIjoicmF3LmdpdGh1YnVzZXJjb250ZW50LmNvbSIsImtleSI6ImtleTUiLCJleHAiOjE3ODUxMzE2MTksIm5iZiI6MTc4NTEzMTMxOSwicGF0aCI6Ii8yMTc5MjE4NTkvNjI2OTM5MzM3LTY2MDMxZTM0LTVkYTktNGEwNi05NTJjLTA0MDE4ZDU4Mzk1Zi5wbmc_WC1BbXotQWxnb3JpdGhtPUFXUzQtSE1BQy1TSEEyNTYmWC1BbXotQ3JlZGVudGlhbD1BS0lBVkNPRFlMU0E1M1BRSzRaQSUyRjIwMjYwNzI3JTJGdXMtZWFzdC0xJTJGczMlMkZhd3M0X3JlcXVlc3QmWC1BbXotRGF0ZT0yMDI2MDcyN1QwNTQ4MzlaJlgtQW16LUV4cGlyZXM9MzAwJlgtQW16LVNpZ25hdHVyZT0yYjI0MDc0OWY2N2ZmMjJlM2IwODEyYjFkM2M0ZTVmY2VjMDBjN2I1MDkyYzI3MzZkNWIwNjU0MDE0YzBlNTVkJlgtQW16LVNpZ25lZEhlYWRlcnM9aG9zdCZyZXNwb25zZS1jb250ZW50LXR5cGU9aW1hZ2UlMkZwbmcifQ.hUZBWo8_woNHi5WKbWvIRLu47r9Nx5cmKeohQ5CrxaA" alt="Overall framework" width="100%">
</p>

<p align="center"><em>Figure 1. Few-shot electronic nose drift compensation framework based on parallel CNN-Transformer embedding and lightweight pure-scaled multi-head attention metric.</em></p>

该框架包含训练、微调和测试三个阶段。训练阶段在源域中构造 N-way K-shot 任务，并联合优化嵌入模块与度量模块；微调阶段同时使用源域任务和目标域参考样本，冻结度量模块并以较小学习率更新嵌入模块；测试阶段根据少量目标域支持样本构造类别原型，并按照最大相似度准则完成分类。

## 模型设计

### CNN-Transformer 嵌入模块

<p align="center">
  <img src="https://private-user-images.githubusercontent.com/217921859/626943059-04f9802f-b8f1-45cd-9495-b2daeda209c1.png?jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJnaXRodWIuY29tIiwiYXVkIjoicmF3LmdpdGh1YnVzZXJjb250ZW50LmNvbSIsImtleSI6ImtleTUiLCJleHAiOjE3ODUxMzE3OTgsIm5iZiI6MTc4NTEzMTQ5OCwicGF0aCI6Ii8yMTc5MjE4NTkvNjI2OTQzMDU5LTA0Zjk4MDJmLWI4ZjEtNDVjZC05NDk1LWIyZGFlZGEyMDljMS5wbmc_WC1BbXotQWxnb3JpdGhtPUFXUzQtSE1BQy1TSEEyNTYmWC1BbXotQ3JlZGVudGlhbD1BS0lBVkNPRFlMU0E1M1BRSzRaQSUyRjIwMjYwNzI3JTJGdXMtZWFzdC0xJTJGczMlMkZhd3M0X3JlcXVlc3QmWC1BbXotRGF0ZT0yMDI2MDcyN1QwNTUxMzhaJlgtQW16LUV4cGlyZXM9MzAwJlgtQW16LVNpZ25hdHVyZT1mZDU0ZjdmYzczNTJiNTJiNjk1NTg0N2Y1YWUzOGNhNjE2MzEzMTIzMmJiMDIzNzk0MjJjMTMzZWEwZGNmN2Y0JlgtQW16LVNpZ25lZEhlYWRlcnM9aG9zdCZyZXNwb25zZS1jb250ZW50LXR5cGU9aW1hZ2UlMkZwbmcifQ.DKzHUfYu3Ijxb-zVyKlBpltLcRvR1BIqRersCvi5u6M" alt="CNN-Transformer embedding module" width="820">
</p>

<p align="center"><em>Figure 2. Parallel residual CNN-Transformer feature embedding module.</em></p>

嵌入模块由 6 个 `OneLayer` 模块堆叠构成。每个模块包含两个并行分支：

- CNN 分支采用 `Conv1d + BatchNorm1d + ReLU` 提取局部响应特征；
- Transformer 分支首先通过线性映射对齐特征维度，再使用单层、4 头 Transformer Encoder 建模全局依赖；
- 两个分支通过残差相加进行融合，最终经全局平均池化得到 256 维特征表示。

对于 UCI 数据，128 维特征被重排为 `16 × 8` 的传感器-特征表示；对于 Mixed Gas Dataset，模型沿 32 个传感器维度提取特征。

### 纯缩放多头注意力度量模块

<p align="center">
  <img src="https://private-user-images.githubusercontent.com/217921859/626943940-f3d06aa2-8b5a-48ac-9221-73ea930a5f23.png?jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJnaXRodWIuY29tIiwiYXVkIjoicmF3LmdpdGh1YnVzZXJjb250ZW50LmNvbSIsImtleSI6ImtleTUiLCJleHAiOjE3ODUxMzE4MjAsIm5iZiI6MTc4NTEzMTUyMCwicGF0aCI6Ii8yMTc5MjE4NTkvNjI2OTQzOTQwLWYzZDA2YWEyLThiNWEtNDhhYy05MjIxLTczZWE5MzBhNWYyMy5wbmc_WC1BbXotQWxnb3JpdGhtPUFXUzQtSE1BQy1TSEEyNTYmWC1BbXotQ3JlZGVudGlhbD1BS0lBVkNPRFlMU0E1M1BRSzRaQSUyRjIwMjYwNzI3JTJGdXMtZWFzdC0xJTJGczMlMkZhd3M0X3JlcXVlc3QmWC1BbXotRGF0ZT0yMDI2MDcyN1QwNTUyMDBaJlgtQW16LUV4cGlyZXM9MzAwJlgtQW16LVNpZ25hdHVyZT1mZjAyZjUxOTc0NDVlNWZkNzEwMGRjYTE3ZWI4M2QzZTI5MjQ4YjQ4NmRkZGRiZjM1ZjI3MjE0ZmJiNTEzYzk0JlgtQW16LVNpZ25lZEhlYWRlcnM9aG9zdCZyZXNwb25zZS1jb250ZW50LXR5cGU9aW1hZ2UlMkZwbmcifQ.HOAbyAvWbirruEpd3TZN68YR_U2e2L_Sx56t6mJfr_k" alt="Pure-scaled multi-head attention metric module" width="100%">
</p>

<p align="center"><em>Figure 3. Pure-scaled multi-head attention metric module.</em></p>

查询特征和类别原型分别经过 Q、K 线性映射，并划分至 8 个注意力头。各注意力头独立计算缩放点积，所有得分的平均值作为最终相似度。与标准注意力不同，该模块不引入 Value 聚合和 Softmax，从而减少特征混合并保留细粒度相似性差异。

## 实验协议

论文设置了类别对称和类别非对称两种漂移场景。所有结果均由 10 次独立实验统计得到。

| 实验场景 | 数据集 | 源域 | 目标域 | Few-shot 设置 | 类别空间 |
|---|---|---|---|---|---|
| Class-Symmetric | UCI Gas Drift | B1 | B2-B10 | 5-way 4-shot | 源域与目标域均移除 Toluene |
| Class-Symmetric | Mixed Gas | S1 | S2-S3 | 6-way 4-shot | 源域与目标域均移除 Black Tea |
| Class-Asymmetric | UCI Gas Drift | B1 | B2、B6-B10 | 6-way 4-shot | 目标域加入 Toluene |
| Class-Asymmetric | Mixed Gas | S1 | S2-S3 | 7-way 4-shot | 目标域加入 Black Tea |

Class-Symmetric 场景用于评估相同标签空间下的跨批次稳定性；Class-Asymmetric 场景用于评估目标域出现新气体类别时的适应能力。

## 项目结构

> 仓库沿用原始目录名 `experment1` 和 `experment2`，运行命令时请保持该拼写。

```text
CNN-Transformer/
├── assets/                          # README 中使用的论文模型图
├── experment1/                      # Class-symmetric drift setting
│   ├── data/                        # UCI batch1-batch10
│   ├── models/                      # 模型权重
│   ├── logs/                        # TensorBoard 日志
│   ├── src_cnn_transformer_uci/     # UCI 实验与消融代码
│   └── src_cnn_transformer_cqu/     # Mixed Gas Dataset 实验与消融代码
├── experment2/                      # Class-asymmetric drift setting
│   ├── data/
│   ├── models/
│   ├── logs/
│   ├── src_cnn_transformer_uci/
│   └── src_cnn_transformer_cqu/
├── requirements.txt
└── README.md
```

### 主要源码

| 文件 | 功能 |
|---|---|
| `config.py` | 数据路径、设备和实验超参数 |
| `process.py` | 数据读取、标准化、任务采样与高斯增强 |
| `model.py` | 并行残差 CNN-Transformer 嵌入模块 |
| `attention_similarly.py` | 纯缩放多头注意力度量模块 |
| `train.py` | 源域 episodic 训练 |
| `finetune.py` | 少量目标域样本微调 |
| `evaluate.py` | 重复采样评估 |
| `train_*.py` / `finetune_*.py` / `evaluate_*.py` | 对应的消融实验 |

## 数据集

### UCI Gas Sensor Array Drift Dataset

[UCI Gas Sensor Array Drift Dataset](https://archive.ics.uci.edu/dataset/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset) 包含 13,910 条测量记录、6 种纯气体和 16 个金属氧化物传感器。数据按采集时间划分为 10 个批次，每条样本包含 128 维特征，用于评估长期传感器漂移。

### Mixed Gas Dataset

Mixed Gas Dataset 由 32 传感器电子鼻系统采集，包含 Beer、Wine、Liquor、Black Tea、Green Tea、Pu-erh Tea 和 Oolong Tea 7 类混合气体。数据按时间划分为 3 个批次，共 441 条 32 维样本。该数据未随当前公开仓库发布。

CQU 实验脚本预期在相应 `data/` 目录中读取：

```text
s1.csv    # 源域
s2.csv    # 目标域
s3.csv    # 目标域
```

## 环境安装

```bash
git clone https://github.com/dmy-lab/CNN-Transformer.git
cd CNN-Transformer

python -m venv .venv
pip install -r requirements.txt
pip install tensorboard
```

程序会自动检测 CUDA；没有可用 GPU 时使用 CPU。若 `requirements.txt` 中的 CUDA 版本与本机环境不匹配，请参考 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)。

## 运行方法

以下命令均在仓库根目录执行。

### Experiment 1

```bash
# UCI
python experment1/src_cnn_transformer_uci/train.py
python experment1/src_cnn_transformer_uci/finetune.py
python experment1/src_cnn_transformer_uci/evaluate.py

# Mixed Gas Dataset
python experment1/src_cnn_transformer_cqu/train.py
python experment1/src_cnn_transformer_cqu/finetune.py
python experment1/src_cnn_transformer_cqu/evaluate.py
```

### Experiment 2

Experiment 2 使用与 `model.py` 兼容的源域预训练权重进行微调：

```bash
# UCI
python experment2/src_cnn_transformer_uci/finetune.py
python experment2/src_cnn_transformer_uci/evaluate.py

# Mixed Gas Dataset
python experment2/src_cnn_transformer_cqu/finetune.py
python experment2/src_cnn_transformer_cqu/evaluate.py
```

## 实验结果

表中结果为 10 次独立实验的平均分类准确率。完整的逐批次结果及标准差见论文正文。

| 实验场景 | UCI 平均准确率 | Mixed Gas 平均准确率 | 总体平均准确率 |
|---|---:|---:|---:|
| Class-Symmetric | 93.98% | 74.59% | **90.47%** |
| Class-Asymmetric | 91.10% | 74.22% | **86.88%** |

### 消融实验

| 方法 | 总体平均准确率 |
|---|---:|
| NoAug | 81.36% |
| NoTransformer | 75.45% |
| NoCNN | 64.41% |
| BaseResidual | 81.09% |
| AddSoftmax | 82.51% |
| TotalAttention | 81.82% |
| **Ours** | **90.47%** |

## 复现说明

- 当前仓库未提交训练好的模型权重；
- Mixed Gas Dataset 未公开，需要使用者自行准备；
- 实验采用随机少样本任务，重复运行可能产生小幅波动；
- 各脚本的目标批次范围和检查点名称由对应入口文件指定。

<details>
<summary>Implementation notes</summary>

- Experiment 1 UCI 的部分评估脚本使用不同的 `AVG_EPOCH` / `AVG_EPOCHS` 配置名称；
- Experiment 2 UCI 的微调与评估脚本使用不同的 `batch` / `s` 检查点命名模板。

</details>
