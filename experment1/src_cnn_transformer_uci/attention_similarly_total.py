import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttentionSimilarity(nn.Module):
    """
    完整标准多头注意力计算【样本 ↔ 类别原型】相似度
    输入：query[batch_size, feat_dim] 样本特征
         prototypes[num_classes, feat_dim] 类别原型
    输出：[batch_size, num_classes] 相似度分数
    """

    def __init__(self, feat_dim=256, num_heads=8, dropout_rate=0.1):
        super().__init__()
        assert feat_dim % num_heads == 0, f"feat_dim({feat_dim}) 需能被num_heads({num_heads})整除"

        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.head_dim = feat_dim // num_heads

        # 标准多头注意力：Q/K/V 三个投影矩阵
        self.q_linear = nn.Linear(feat_dim, feat_dim)
        self.k_linear = nn.Linear(feat_dim, feat_dim)
        self.v_linear = nn.Linear(feat_dim, feat_dim)  # 新增V投影

        # 输出投影层 + dropout
        self.out_proj = nn.Linear(feat_dim, feat_dim)
        self.dropout = nn.Dropout(dropout_rate)

    def _split_heads(self, x):
        """拆分多头：[batch, len, dim] -> [batch, heads, len, head_dim]"""
        batch_size = x.shape[0]
        x = x.view(batch_size, -1, self.num_heads, self.head_dim)
        return x.transpose(1, 2)

    def _concat_heads(self, x):
        """拼接多头：[batch, heads, len, head_dim] -> [batch, len, dim]"""
        batch_size = x.shape[0]
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, -1, self.feat_dim)

    def forward(self, query, prototypes):
        # ========== 维度校验 ==========
        assert len(query.shape) == 2, f"query需为2维[batch, feat_dim]，当前{query.shape}"
        assert len(prototypes.shape) == 2, f"prototypes需为2维[num_classes, feat_dim]，当前{prototypes.shape}"
        batch_size = query.shape[0]
        num_classes = prototypes.shape[0]

        # ========== 维度扩展 ==========
        q = query.unsqueeze(1)  # [B, 1, feat_dim] 样本特征
        k = prototypes.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, num_classes, feat_dim] 类别原型
        v = k.clone()  # Value矩阵 = 类别原型特征

        # ========== 线性投影 ==========
        q = self.q_linear(q)
        k = self.k_linear(k)
        v = self.v_linear(v)  # V投影

        # ========== 拆多头 ==========
        q = self._split_heads(q)  # [B, heads, 1, head_dim]
        k = self._split_heads(k)  # [B, heads, num_classes, head_dim]
        v = self._split_heads(v)  # [B, heads, num_classes, head_dim]

        # ========== 缩放点积注意力 ==========
        attn_scores = torch.matmul(q, k.transpose(-1, -2))  # [B, heads, 1, num_classes]
        attn_scores = attn_scores / torch.sqrt(
            torch.tensor(self.head_dim, dtype=torch.float32, device=attn_scores.device))

        # 新增：注意力softmax归一化
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # ========== 加权求和Value ==========
        output = torch.matmul(attn_weights, v)  # [B, heads, 1, head_dim]

        # ========== 拼接多头 + 输出投影 ==========
        output = self._concat_heads(output)  # [B, 1, feat_dim]
        output = self.out_proj(output)  # [B, 1, feat_dim]

        # ========== 计算最终相似度（保持输出维度不变） ==========
        # 注意力输出特征 与 原型特征 计算余弦相似度
        output = output.squeeze(1)  # [B, feat_dim]
        similarity = F.cosine_similarity(output.unsqueeze(1), prototypes.unsqueeze(0), dim=-1)  # [B, num_classes]

        return similarity