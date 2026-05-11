import torch
import torch.nn as nn
import torch.nn.functional as F
# 验证消融实验，保留softmax，不带V矩阵
class MultiHeadAttentionSimilarity(nn.Module):
    """
    多头注意力直接计算【样本 ↔ 类别原型】相似度
    输出：[batch_size, num_classes] 相似度分数
    """

    def __init__(self, feat_dim=256, num_heads=8, dropout_rate=0.1):
        super().__init__()
        assert feat_dim % num_heads == 0, f"feat_dim({feat_dim}) 需能被num_heads({num_heads})整除"

        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.head_dim = feat_dim // num_heads

        # Q/K 投影
        self.q_linear = nn.Linear(feat_dim, feat_dim)
        self.k_linear = nn.Linear(feat_dim, feat_dim)

        self.dropout = nn.Dropout(dropout_rate)
        self.softmax = nn.Softmax(dim=-1)

    def _split_heads(self, x):
        batch_size = x.shape[0]
        x = x.view(batch_size, -1, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # [B, heads, len, dim]

    def forward(self, query, prototypes):
        # ========== 维度校验 ==========
        assert len(query.shape) == 2, f"query需为2维[batch, feat_dim]，当前{query.shape}"
        assert len(prototypes.shape) == 2, f"prototypes需为2维[num_classes, feat_dim]，当前{prototypes.shape}"
        batch_size = query.shape[0]
        num_classes = prototypes.shape[0]

        # ========== 维度扩展 ==========
        q = query.unsqueeze(1)  # [B, 1, 256]
        k = prototypes.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, 5, 256]

        # ========== 线性投影 ==========
        q = self.q_linear(q)
        k = self.k_linear(k)

        # ========== 拆多头 ==========
        q = self._split_heads(q)  # [B, 8, 1, 32]
        k = self._split_heads(k)  # [B, 8, 5, 32]

        # ========== 缩放点积 ==========
        scores = torch.matmul(q, k.transpose(-1, -2))  # [B, 8, 1, 5]
        scores = scores / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32, device=scores.device))

        # ====================== 这里加上 softmax ======================
        scores = self.softmax(scores)
        scores = self.dropout(scores)

        # ========== 多头平均融合，得到最终相似度 ==========
        similarity = scores.mean(dim=1).squeeze(1)  # [B, 5]

        return similarity