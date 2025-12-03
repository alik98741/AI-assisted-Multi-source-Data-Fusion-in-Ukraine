# config.py
import os

# Paths
ROOT = "/mnt/data/soil_fusion_demo"   # change if needed
DATA_ROOT = os.path.join(ROOT, "data")
OUT_ROOT = os.path.join(ROOT, "out")
os.makedirs(DATA_ROOT, exist_ok=True)
os.makedirs(OUT_ROOT, exist_ok=True)

# Sensors / bands
S2_BANDS = ["B02","B03","B04","B05","B06","B07","B08"]
S1_POL   = ["VV","VH"]

# Harmonisation / alignment / hazard
ALIGN_MULTIRES = [32, 16, 4]
HAZARD_SMOOTH = 3

# Training & model
RANDOM_SEED = 42
BATCH_SIZE = 8
EPOCHS = 6            # small for demo; increase for real training
LR = 1e-3
LATENT_DIM = 256
TEMP_HID = 64
SPAT_BASE = 32

# Synthetic dataset config (used if real data absent)
SYN_H, SYN_W = 128, 128
SYN_TIMESTEPS = 10
SYN_BANDS = len(S2_BANDS)
SYN_CLASSES = 5
