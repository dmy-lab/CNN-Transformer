import torch
import torch.nn as nn

# 消融实验：CNN + 标准残差连接（Basic Residual），无 Transformer
class OneLayer(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len=8):
        super().__init__()
        # 1) CNN 卷积分支（完全保留）
        self.cnn = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # 2) 标准残差分支：只做维度匹配（最基础的残差）
        # 如果输入输出通道数不一样，用1x1卷积对齐维度
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        # CNN 前向
        cnn_in = x.permute(0, 2, 1)  # [B, C, L]
        out = self.relu(self.bn(self.cnn(cnn_in)))

        # 残差分支前向
        residual = self.shortcut(cnn_in)

        # 标准残差相加
        out = out + residual

        # 维度还原
        out = out.permute(0, 2, 1)  # [B, L, C]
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