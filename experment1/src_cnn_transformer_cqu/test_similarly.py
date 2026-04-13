import torch
from numpy import argmax

# 你自己的模型
from attention_similarly import MultiHeadAttentionSimilarity
from model import MyModel

# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型
gru_model = MyModel().to(device)
attention_sim = MultiHeadAttentionSimilarity(feat_dim=64,num_heads=2).to(device)

# 模拟数据
batch_size = 8
num_classes = 6
gru_input = torch.randn(batch_size, 32, 1).to(device)  # [32,8,16]
prototypes = torch.randn(num_classes, 64).to(device)  # [5,256]
labels = torch.randint(0, num_classes, (batch_size,), dtype=torch.long).to(device)  # [32]

# ===================== 前向传播 =====================
with torch.no_grad():
    sample_embeds = gru_model(gru_input)  # [32, 256]
    similarity = attention_sim(sample_embeds, prototypes)  # [32, 5]

# ===================== 1. 标签 → 转独热编码 ONE-HOT =====================
one_hot = torch.zeros(batch_size, num_classes).to(device)  # [32,5] 全0
one_hot.scatter_(1, labels.unsqueeze(1), 1.0)  # 在正确类别位置填1

# ===================== 2. 使用 MSE 损失 =====================
loss_fn = torch.nn.MSELoss()
loss = loss_fn(similarity, one_hot)

# ===================== 输出结果 =====================
print("=== 维度验证 ===")
print(f"样本特征: {sample_embeds.shape}")    # [32,256]
print(f"相似度输出: {similarity.shape}")    # [32,6]
print(f"原始标签: {labels.shape}")          # [32]
print(f"独热标签: {one_hot.shape}")         # [32,6]
print(f"MSE 损失: {loss.item():.4f}")

# 预测
pred = torch.argmax(similarity, axis=1)
print(f"预测标签: {pred}")
print(f"真实标签: {labels}")
print(f"相似度输出: {similarity}")
acc = (pred == labels).sum() / len(labels)
print(f"\n准确率: {acc:.4f}")