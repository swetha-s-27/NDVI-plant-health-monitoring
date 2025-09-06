# model_def.py
import torch
import torch.nn as nn

class Hybrid3DCNN_SSTN(nn.Module):
    def __init__(self, in_depth, num_classes, patch_size):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.BatchNorm3d(8),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.BatchNorm3d(16),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, in_depth, patch_size, patch_size)
            feat = self.conv_block(dummy)
            conv_flat = feat.view(1, -1).shape[1]

        embed_dim = 128
        self.proj = nn.Linear(conv_flat, embed_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=256, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, num_classes))

    def forward(self, x):  # x: (B, D, H, W)
        x = x.unsqueeze(1)            # (B, 1, D, H, W)
        x = self.conv_block(x)        # (B, C, D, H, W)
        x = x.view(x.size(0), -1)     # (B, F)
        x = self.proj(x).unsqueeze(1) # (B, 1, E)
        x = self.transformer(x)       # (B, 1, E)
        x = x.squeeze(1)              # (B, E)
        return self.head(x)
