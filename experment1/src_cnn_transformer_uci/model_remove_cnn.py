import torch
import torch.nn as nn


# 纯CNN版本的单层模块（移除所有Transformer相关代码）
class OneLayerCNN(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len=8):
        super().__init__()
        # 仅保留CNN、BN、ReLU，无任何Transformer分支
        self.cnn = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # 维度转换：[B, seq_len, in_channels] -> [B, in_channels, seq_len]
        cnn_in = x.permute(0, 2, 1)
        # CNN前向传播
        cnn_out = self.relu(self.bn(self.cnn(cnn_in)))
        # 维度还原：[B, out_channels, seq_len] -> [B, seq_len, out_channels]
        cnn_out = cnn_out.permute(0, 2, 1)
        # 纯CNN输出，无残差相加
        return cnn_out


# 纯CNN主模型
class MyModel(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        # 6层纯CNN块，通道数和原模型完全一致
        self.blocks = nn.Sequential(
            OneLayerCNN(16, 64),
            OneLayerCNN(64, 64),
            OneLayerCNN(64, 128),
            OneLayerCNN(128, 128),
            OneLayerCNN(128, out_dim),
            OneLayerCNN(out_dim, out_dim),
        )

    def forward(self, x):
        feat = self.blocks(x)
        # 全局平均池化，保持输出形状和原模型一致
        return feat.mean(dim=1)


if __name__ == '__main__':
    # 初始化纯CNN模型
    model = MyModelCNN(256)
    # 输入形状和原模型完全相同：[batch, seq_len, feature_dim] = [4, 8, 16]
    x = torch.randn(4, 8, 16)
    out = model(x)

    print("输入形状：", x.shape)  # [4, 8, 16] 与原模型一致
    print("输出形状：", out.shape)  # [4, 256] 与原模型一致

    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")