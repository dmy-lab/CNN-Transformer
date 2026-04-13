from pathlib import Path

import torch

ROOT_DIR = Path(__file__).parent.parent   # 项目的根目录
DATA_RAW_DIR = ROOT_DIR / 'data'   # 原始数据目录
MODELS_DIR = ROOT_DIR / 'models'
LOGS_DIR = ROOT_DIR / 'logs'

K_SHOT = 4  # 每个类被4个样本
Q_QUERY = 8   # 每个类别的查询集样本数
EPOCHS = 100   # 总训练轮数
EPOCH_TASKS = 100   # 每个轮次有100个子任务
LEARNING_RATE = 5e-5   # 学习率
FINETUNE_EPOCHS = 30  # 微调的轮数
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
AVG_EPOCHS = 10