# data_loader.py
import os
import numpy as np
import rasterio
from config import DATA_ROOT, SYN_H, SYN_W, SYN_BANDS, SYN_TIMESTEPS, SYN_CLASSES
from typing import Tuple

def set_nan_to_zero(arr):
    arr = np.array(arr, dtype=float)
    arr[np.isnan(arr)] = 0.0
    return arr

def load_band_tif(path: str):
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float32")
    return arr

def try_load_tile(tile_folder: str):
    """
    Attempts to load Sentinel-2 bands named B02.tif ... B08.tif and S1 pols.
    If files not found, raises FileNotFoundError.
    """
    bands = []
    for b in ["B02","B03","B04","B05","B06","B07","B08"]:
        p = os.path.join(tile_folder, f"{b}.tif")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing {p}")
        bands.append(set_nan_to_zero(load_band_tif(p)))
    # convert to (bands, H, W)
    return np.stack(bands, axis=0)

def generate_synthetic_tile(h=SYN_H, w=SYN_W, bands=SYN_BANDS, timesteps=SYN_TIMESTEPS):
    """
    Create a synthetic time-series stack shaped (T, bands, H, W) that mimics soil spectral + noise.
    Also return a synthetic SoilGrids label map (H,W) with class labels 0..C-1.
    """
    rng = np.random.RandomState(42)
    # create base spectra per soil class
    base_spectra = []
    for c in range(SYN_CLASSES):
        # smoothly varying spectrum in [0.03, 0.5]
        center = 0.05 + 0.08*c
        shape = center + 0.02 * np.linspace(0,1,bands) + 0.02*rng.randn(bands)
        shape = np.clip(shape, 0.01, 0.6)
        base_spectra.append(shape)
    base_spectra = np.array(base_spectra)  # (C, bands)

    # class map with coherent patches
    labels = np.zeros((h,w), dtype=int)
    grid = 4
    for i in range(grid):
        for j in range(grid):
            cls = (i+j) % SYN_CLASSES
            y0,y1 = int(i*h/grid), int((i+1)*h/grid)
            x0,x1 = int(j*w/grid), int((j+1)*w/grid)
            labels[y0:y1, x0:x1] = cls

    # create T x bands x H x W
    stack = np.zeros((timesteps, bands, h, w), dtype=float)
    for t in range(timesteps):
        # seasonal / moisture variation per pixel
        seasonal = 0.03 * np.sin(2*np.pi*t/ max(3, timesteps))
        noise = 0.01 * rng.randn(bands, h, w)
        for c in range(SYN_CLASSES):
            mask = (labels == c)
            spec = base_spectra[c][:,None,None]
            stack[t,:,mask] = (spec + seasonal + 0.005*rng.randn(bands, np.count_nonzero(mask))).reshape(bands, -1)
            # add spatial texture
            stack[t,:,mask] += 0.01 * rng.randn(bands, np.count_nonzero(mask))
        stack[t] = np.clip(stack[t], 0.0, 1.0)
    return stack.astype("float32"), labels

# Utility to save synthetic tile for inspection
def save_synthetic_as_npy(root=DATA_ROOT):
    os.makedirs(root, exist_ok=True)
    s, labels = generate_synthetic_tile()
    np.save(os.path.join(root, "synthetic_stack.npy"), s)
    np.save(os.path.join(root, "synthetic_labels.npy"), labels)
    return os.path.join(root, "synthetic_stack.npy"), os.path.join(root, "synthetic_labels.npy")
