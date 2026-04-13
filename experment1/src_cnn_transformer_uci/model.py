import torch
import torch.nn as nn
from torchsummary import summary
# 适配UCI的模型
class OneLayer(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len=8):
        super().__init__()
        # 1) 单层卷积
        self.cnn = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # 2) 并行 Transformer（作为残差）
        self.proj = nn.Linear(in_channels, out_channels)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=out_channels, nhead=4, dim_feedforward=out_channels, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, x):
        cnn_in = x.permute(0, 2, 1)  # [B, 16, 8]
        cnn_out = self.relu(self.bn(self.cnn(cnn_in)))
        cnn_out = cnn_out.permute(0, 2, 1)  # [B, 8, C]

        trans_in = self.proj(x)
        trans_out = self.transformer(trans_in)

        out = cnn_out + trans_out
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

    # 直接计算总参数量，最稳定
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")