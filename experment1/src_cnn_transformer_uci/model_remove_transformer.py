import torch
import torch.nn as nn

# 消融实验：移除 Transformer 分支，仅保留 CNN
class OneLayer(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len=8):
        super().__init__()
        # 仅保留单层卷积模块
        self.cnn = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 原始 CNN 前向逻辑（完全不变）
        cnn_in = x.permute(0, 2, 1)  # [B, 16, 8]
        cnn_out = self.relu(self.bn(self.cnn(cnn_in)))
        cnn_out = cnn_out.permute(0, 2, 1)  # [B, 8, C]

        # 直接输出 CNN 结果，移除残差相加
        out = cnn_out
        return out

class MyModel(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.blocks = nn.Sequential(
            OneLayer(16, 64),
            OneLayer(64, 64),
            OneLayer(64, 128),
            OneLayer(128, 128),
            OneLayer(128, out_dim),
            OneLayer(out_dim, out_dim),
        )

    def forward(self, x):
        feat = self.blocks(x)
        return feat.mean(dim=1)

if __name__ == '__main__':
    model = MyModel(256)
    x = torch.randn(4, 8, 16)
    out = model(x)
    print("输入形状：", x.shape)    # [4, 8, 16]
    print("输出形状：", out.shape)  # [4, 256]