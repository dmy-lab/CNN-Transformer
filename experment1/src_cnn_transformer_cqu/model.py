import torch
import torch.nn as nn
from torchsummary import summary
# 适配UCI的模型
class OneLayer(nn.Module):
    def __init__(self, in_channels, out_channels, seq_len=1):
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
            OneLayer(1, 64),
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
    x = torch.randn(4, 1, 32)
    out = model(x)
    print("输入形状：", x.shape)    # [4, 32, 1]
    print("输出形状：", out.shape)  # [4, 256]

    # 直接计算总参数量，最稳定
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")


# import torch
# import torch.nn as nn
#
# class OneLayer(nn.Module):
#     def __init__(self, in_channels, out_channels, seq_len=32):
#         super().__init__()
#         self.cnn = nn.Conv1d(in_channels, out_channels, 3, padding=1)
#         self.bn = nn.BatchNorm1d(out_channels)
#         self.relu = nn.ReLU(inplace=True)
#
#         nhead = 2 if out_channels <= 32 else 4
#         self.proj = nn.Linear(in_channels, out_channels)
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=out_channels,
#             nhead=nhead,
#             dim_feedforward=out_channels,
#             batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
#
#     def forward(self, x):
#         cnn_in = x.permute(0, 2, 1)
#         cnn_out = self.relu(self.bn(self.cnn(cnn_in)))
#         cnn_out = cnn_out.permute(0, 2, 1)
#
#         trans_in = self.proj(x)
#         trans_out = self.transformer(trans_in)
#
#         out = cnn_out + trans_out
#         return out
#
# class MyModel(nn.Module):
#     def __init__(self, out_dim=64):
#         super().__init__()
#         # 采纳你的建议：1→16→32→64，更平滑的通道增长
#         self.blocks = nn.Sequential(
#             OneLayer(1, 16),    # 第一层：1→16
#             OneLayer(16, 32),   # 第二层：16→32
#             OneLayer(32, out_dim), # 第三层：32→64
#         )
#
#     def forward(self, x):
#         feat = self.blocks(x)
#         return feat.mean(dim=1)
#
# if __name__ == '__main__':
#     model = MyModel()
#     x = torch.randn(4, 32, 1)
#     out = model(x)
#     print("输入形状：", x.shape)    # [4, 32, 1]
#     print("输出形状：", out.shape)  # [4, 64]
#
#     total_params = sum(p.numel() for p in model.parameters())
#     print(f"总参数量: {total_params:,}")