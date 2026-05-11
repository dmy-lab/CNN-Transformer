import torch
from numpy import argmax

# 你自己的模型
from attention_similarly_total import MultiHeadAttentionSimilarity
from model import MyModel

# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型
gru_model = MyModel().to(device)
attention_sim = MultiHeadAttentionSimilarity().to(device)

# 模拟数据
batch_size = 32
num_classes = 5
gru_input = torch.randn(batch_size, 8, 16).to(device)  # [32,8,16]
prototypes = torch.randn(num_classes, 256).to(device)  # [5,256]
labels = torch.randint(0, num_classes, (batch_size,), dtype=torch.long).to(device)  # [32]

# ===================== 前向传播 =====================
with torch.no_grad():
    sample_embeds = gru_model(gru_input)  # [32, 256]
    similarity = attention_sim(sample_embeds, prototypes)  # [32, 5]

# ===================== 1. 标签 → 转独热编码 ONE-HOT =====================
one_hot = torch.zeros(batch_size, num_classes).to(device)  # [32,5] 全0
print(one_hot)
one_hot.scatter_(1, labels.unsqueeze(1), 1.0)  # 在正确类别位置填1
print(one_hot)

# ===================== 2. 使用 MSE 损失 =====================
loss_fn = torch.nn.MSELoss()
loss = loss_fn(similarity, one_hot)

# ===================== 输出结果 =====================
print("=== 维度验证 ===")
print(f"样本特征: {sample_embeds.shape}")    # [32,256]
print(f"相似度输出: {similarity.shape}")    # [32,5]
print(f"原始标签: {labels.shape}")          # [32]
print(f"独热标签: {one_hot.shape}")         # [32,5]
print(f"MSE 损失: {loss.item():.4f}")

# 预测
pred = argmax(similarity.cpu().numpy(), axis=1)
acc = (pred == labels.cpu().numpy()).sum() / len(labels)
print(f"\n准确率: {acc:.4f}")

# ===================== 统计度量模块参数 & 计算复杂度 =====================
# 1. 总参数量 & 可训练参数量
total_params = sum(p.numel() for p in attention_sim.parameters())
trainable_params = sum(p.numel() for p in attention_sim.parameters() if p.requires_grad)

# 2. 逐层打印参数（清晰看到 Q/K 线性层参数）
print("\n=== 度量模块参数统计 ===")
for name, param in attention_sim.named_parameters():
    print(f"{name}: {param.shape} | 参数量: {param.numel()}")

print(f"\n总参数量: {total_params:,}")
print(f"可训练参数量: {trainable_params:,}")

# 3. 计算复杂度（FLOPs）近似值
# B, H, D, C = batch_size, attention_sim.num_heads, attention_sim.head_dim, num_classes
# # Q/K 投影 + 多头切分 + 缩放点积 + 多头融合
# flops = 2 * B * attention_sim.feat_dim * attention_sim.feat_dim  # Q/K 线性层
# flops += B * H * 1 * C * D  # 点积注意力
# print(f"近似 FLOPs: {flops:,}")
# ===================== 正确计算 FLOPs =====================
B = batch_size
C = num_classes
H = attention_sim.num_heads
D = attention_sim.head_dim
feat_dim = attention_sim.feat_dim

flops_qkv = 3 * B * feat_dim * feat_dim
flops_attn = B * H * 1 * C * D
flops_weighted_v = B * H * 1 * D * C
flops_out = B * 1 * feat_dim * feat_dim

total_flops = flops_qkv + flops_attn + flops_weighted_v + flops_out
print(f"正确总 FLOPs: {total_flops:,}")

"""
总参数量: 263,168
可训练参数量: 263,168
正确总 FLOPs: 8,470,528
"""
