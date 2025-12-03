# train.py
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from config import RANDOM_SEED, BATCH_SIZE, EPOCHS, LR, OUT_ROOT
from data_loader import generate_synthetic_tile
from harmonisation import harmonise_band_fixed
from alignment import align_multires
from model import FusionModel
from utils import plot_hazard_map
import random

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

class SyntheticDataset(Dataset):
    """
    Minimal dataset that returns:
     - temporal stack for a location (T, bands)
     - an image patch (C,H,W) created from a single-date spatial snapshot
     - a label (soil class) from synthetic labels aggregated at patch central pixel
    We sample many patches across the synthetic tile.
    """
    def __init__(self, stack, labels, patch_size=32, samples=200):
        # stack: (T,bands,H,W)
        self.stack = stack
        self.labels = labels
        self.T, self.bands, self.H, self.W = stack.shape
        self.patch = patch_size
        self.samples = samples
        rng = np.random.RandomState(RANDOM_SEED)
        self.coords = []
        margin = patch_size//2 + 2
        for _ in range(samples):
            y = rng.randint(margin, self.H - margin)
            x = rng.randint(margin, self.W - margin)
            self.coords.append((y,x))

    def __len__(self):
        return self.samples

    def __getitem__(self, idx):
        y,x = self.coords[idx]
        ps = self.patch//2
        # temporal series for pixel center: (T, bands)
        ts = self.stack[:, :, y, x].astype(np.float32)
        # image patch around pixel using first date and 3-channel replication
        img = self.stack[0, :3, y-ps:y+ps, x-ps:x+ps].astype(np.float32)  # (3,H,W)
        label = int(self.labels[y,x])
        return ts, img, label

def collate_fn(batch):
    ts = np.stack([b[0] for b in batch], axis=0)   # (B,T,bands)
    imgs = np.stack([b[1] for b in batch], axis=0) # (B,C,H,W)
    labels = np.array([b[2] for b in batch], dtype=int)
    return torch.tensor(ts), torch.tensor(imgs), torch.tensor(labels)

def train_and_eval_demo():
    # generate synthetic tile
    stack, labels = generate_synthetic_tile(h=128,w=128,timesteps=10)
    # choose first date as ref for harmonisation
    ref = stack[0]
    # harmonise (dummy conservative step)
    stack_h = harmonise_band_fixed(ref, stack, rng=np.random.RandomState(RANDOM_SEED))
    # quick align example on band 0 (spatial)
    ref_img = ref[0]
    tgt_img = stack_h[0,0]
    aligned, flow = align_multires(ref_img, tgt_img)

    # dataset and dataloader
    ds = SyntheticDataset(stack_h, labels, patch_size=32, samples=400)
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionModel(bands=stack_h.shape[1], in_ch=3).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = torch.nn.MSELoss()  # for demo hazard-score regression; real training uses class-weighted CE

    # create a synthetic target hazard per patch based on label value -> normalized
    def label_to_hazard(lbl):
        return (lbl / float(labels.max())).astype(np.float32)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for ts, imgs, labs in dl:
            ts = ts.to(device)               # (B,T,bands)
            imgs = imgs.to(device)
            labs = labs.to(device)
            # make target hazard from label
            targ = torch.tensor(label_to_hazard(labs.cpu().numpy()), dtype=torch.float32, device=device)
            optim.zero_grad()
            out, alpha = model(ts, imgs)
            loss = loss_fn(out, targ)
            loss.backward()
            optim.step()
            total_loss += float(loss.item()) * ts.size(0)
        print(f"Epoch {epoch+1}/{EPOCHS} loss: {total_loss/ len(ds):.4f}")

    # After training, compute a full hazard map from latent differences (demo)
    # We'll compute simple latent drift using the trained model outputs per pixel (slow but ok for demo)
    H,W = labels.shape
    hazard_map = np.zeros((H,W), dtype=float)
    for y in range(0,H,4):
        for x in range(0,W,4):
            ts = stack_h[:, :, y, x][None,:,:]     # (1,T,bands)
            img = stack_h[0, :3, max(0,y-16):min(H,y+16), max(0,x-16):min(W,x+16)]
            if img.shape[1] != 32 or img.shape[2] != 32:
                # pad to 32
                img_full = np.zeros((3,32,32), dtype=float)
                h0 = min(img.shape[1],32); w0 = min(img.shape[2],32)
                img_full[:, :h0, :w0] = img[:, :h0, :w0]
                img = img_full
            ts_t = torch.tensor(ts, dtype=torch.float32, device=device)
            img_t = torch.tensor(img[None,:,:,:], dtype=torch.float32, device=device)
            with torch.no_grad():
                out, alpha = model(ts_t, img_t)
            hazard_map[y,x] = float(out.cpu().numpy())
    # normalize
    hazard_map = (hazard_map - np.nanmin(hazard_map)) / (np.nanmax(hazard_map) - np.nanmin(hazard_map) + 1e-9)
    plot_hazard_map(hazard_map, outname="fig_hazard_demo.png")
    # save model
    torch.save(model.state_dict(), os.path.join(OUT_ROOT, "fusion_model_demo.pth"))
    print("Training & demo complete. Model saved.")
    return hazard_map

if __name__ == "__main__":
    os.makedirs(OUT_ROOT, exist_ok=True)
    hm = train_and_eval_demo()
