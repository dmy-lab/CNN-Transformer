import torch
import torch.nn as nn


# 通道注意力（电子鼻漂移必加）
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        x = x * y.expand_as(x)
        return x.permute(0, 2, 1)


# 轻量残差块（电子鼻专用，不搞花里胡哨）
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Conv1d(in_c, out_c, 3, padding=1)
        self.bn = nn.BatchNorm1d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.ca = ChannelAttention(out_c)
        self.res = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        residual = self.res(x.permute(0, 2, 1))
        residual = residual.permute(0, 2, 1)

        out = self.conv(x.permute(0, 2, 1))
        out = self.bn(out)
        out = out.permute(0, 2, 1)
        out = self.relu(out)
        out = self.ca(out)
        return out + residual


# 电子鼻漂移专用特征提取器
class ENOSE_BestExtractor(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.backbone = nn.Sequential(
            BasicBlock(1, 64),
            BasicBlock(64, 128),
            BasicBlock(128, out_dim),
        )

    def forward(self, x):
        feat = self.backbone(x)
        feat = feat.mean(dim=1)  # [B,256]
        feat = torch.nn.functional.normalize(feat, p=2, dim=1)  # 原型学习必须！
        return feat


# ===================== 测试（无报错版）=====================
if __name__ == '__main__':
    model = ENOSE_BestExtractor()
    x = torch.randn(29, 32, 1)  # 你的真实batch: 29
    out = model(x)

    print("输入形状:", x.shape)  # [29, 32, 1]
    print("输出形状:", out.shape)  # [29, 256] ✅ 完美匹配你的原型网络