# utils.py
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
from config import OUT_ROOT

def classification_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    return {"accuracy":acc, "precision":prec, "recall":rec, "f1":f1}

def save_png(fig, name):
    path = f"{OUT_ROOT}/{name}"
    fig.savefig(path, dpi=300, bbox_inches='tight')
    print("Saved:", path)

def plot_spectral_comparison(wavelength, before, after, labels, outname="fig_spectral.png"):
    plt.figure(figsize=(8,5))
    for b,l in zip(before, labels):
        plt.plot(wavelength, b, "--", linewidth=1.6, label=f"{l} (Before)")
    for a,l in zip(after, labels):
        plt.plot(wavelength, a, linewidth=2.2, label=f"{l} (After)")
    plt.xlabel("Wavelength (nm)", fontweight='bold')
    plt.ylabel("Reflectance", fontweight='bold')
    plt.grid(alpha=0.25)
    plt.legend()
    save_png(plt.gcf(), outname)
    plt.close()

def plot_hazard_map(hz, outname="fig_hazard.png", cmap="inferno"):
    plt.figure(figsize=(7,6))
    im = plt.imshow(hz, origin='lower', cmap=cmap)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="hazard (rel.)")
    plt.xlabel("Easting (norm)")
    plt.ylabel("Northing (norm)")
    save_png(plt.gcf(), outname)
    plt.close()
