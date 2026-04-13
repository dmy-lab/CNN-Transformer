# CNN-Transformer

## 项目描述

这是一个使用CNN和Transformer混合架构的项目，包含两个实验（experment1和experment2），分别使用不同的数据集和模型配置。

## 目录结构

- `experment1/` - 第一个实验
  - `data/` - 数据集（未上传）
  - `src_cnn_transformer_cqu/` - 针对CQU数据集的模型实现
  - `src_cnn_transformer_uci/` - 针对UCI数据集的模型实现
- `experment2/` - 第二个实验
  - `data/` - 数据集（未上传）
  - `src_cnn_transformer_cqu/` - 针对CQU数据集的模型实现
  - `src_cnn_transformer_uci/` - 针对UCI数据集的模型实现
- `requirements.txt` - 项目依赖

## 依赖

使用以下命令安装项目依赖：

```bash
pip install -r requirements.txt
```

## 数据集说明

因为混合数据集网络上未公开，所以我的数据中也没有上传。

## 使用方法

1. 准备数据集并放入对应的数据目录
2. 运行训练脚本：
   ```bash
   python experment1/src_cnn_transformer_cqu/train.py
   ```
3. 运行微调脚本：
   ```bash
   python experment1/src_cnn_transformer_cqu/finetune.py
   ```
4. 运行评估脚本：
   ```bash
   python experment1/src_cnn_transformer_cqu/evaluate.py
   ```

## 模型结构

项目实现了以下模型变体：
- 基础CNN-Transformer模型
- 带残差连接的基础模型
- 移除Transformer的模型
- 其他实验模型

## 实验结果

实验结果将存储在相应的目录中，包括模型权重、评估指标等。