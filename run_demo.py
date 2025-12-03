# run_demo.py
"""
Top-level script that runs the full demo:
 - creates synthetic data (if no real data provided)
 - runs harmonisation, alignment
 - trains small fusion model on synthetic patches
 - produces hazard map and saves figures in OUT_ROOT
"""
from train import train_and_eval_demo
from data_loader import save_synthetic_as_npy
from config import OUT_ROOT, DATA_ROOT
import os
import numpy as np

if __name__ == "__main__":
    os.makedirs(OUT_ROOT, exist_ok=True)
    print("Saving a synthetic tile to DATA_ROOT for inspection...")
    save_synthetic_as_npy(DATA_ROOT)
    print("Running training & demo pipeline (this will take a few minutes)...")
    hazard = train_and_eval_demo()
    print("Demo hazard map stats: min {:.4f}, max {:.4f}".format(np.nanmin(hazard), np.nanmax(hazard)))
    print("Outputs in:", OUT_ROOT)
