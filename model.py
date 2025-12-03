# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import LATENT_DIM, TEMP_HID, SPAT_BASE

# Temporal encoder: GRU -> vector
class TemporalEncoder(nn.Module):
    def __init__(self, in_dim, hid=TEMP_HID):
        super().__init__()
        self.gru = nn.GRU(in_dim, hid, batch_first=True)
        self.fc = nn.Linear(hid, hid)

    def forward(self, x):
        # x: (B, T, in_dim)
        o, _ = self.gru(x)
        z = self.fc(o[:, -1])
        return z

# Spatial encoder: simple conv backbone
class SpatialEncoder(nn.Module):
    def __init__(self, in_ch=3, base=SPAT_BASE):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1), nn.ReLU(),
            nn.Conv2d(base, base, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(base, base*2, 3, padding=1), nn.ReLU(),
            nn.Conv2d(base*2, base*2, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.out_dim = base*2

    def forward(self, x):
        # x: (B, C, H, W)
        z = self.enc(x)
        return z.view(z.size(0), -1)  # (B, out_dim)

# Uncertainty gating fusion + prediction head
class FusionModel(nn.Module):
    def __init__(self, bands, in_ch=3, latent_dim=LATENT_DIM):
        super().__init__()
        self.temp_enc = TemporalEncoder(in_dim=bands)
        self.spat_enc = SpatialEncoder(in_ch=in_ch)
        # gating: produce per-modality reliability (temp, spat)
        self.uncert_fc = nn.Sequential(
            nn.Linear(self.temp_enc.gru.hidden_size + self.spat_enc.out_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 2)  # two modalities
        )
        # final classifier/regressor: predict hazard score or class logits
        self.head = nn.Sequential(
            nn.Linear(self.temp_enc.gru.hidden_size + self.spat_enc.out_dim, latent_dim//2),
            nn.ReLU(),
            nn.Linear(latent_dim//2, 1)  # hazard score (regression)
        )

    def forward(self, time_series, image):
        # time_series: (B, T, bands)
        # image: (B, C, H, W)
        zt = self.temp_enc(time_series)      # (B, Ht)
        zs = self.spat_enc(image)            # (B, Hs)
        joint = torch.cat([zt, zs], dim=1)
        u = self.uncert_fc(joint)            # (B,2)
        alpha = torch.softmax(-torch.abs(u), dim=1)  # higher |u| => lower weight (learned)
        # weighted combination
        combined = alpha[:,0:1]*zt + alpha[:,1:2]*zs
        out = self.head(torch.cat([combined, joint[:, :0]], dim=1) if combined.shape[1]>0 else self.head(joint))
        # out: (B,1)
        return out.squeeze(1), alpha  # return (B,), (B,2)
