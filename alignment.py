# alignment.py
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from config import ALIGN_MULTIRES

def warp(img, flow):
    """
    img: (H,W)
    flow: (2,H,W) where flow[0]=row shifts, flow[1]=col shifts
    """
    H,W = img.shape
    coords0, coords1 = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    coords0 = coords0 + flow[0]
    coords1 = coords1 + flow[1]
    warped = map_coordinates(img, [coords0.ravel(), coords1.ravel()], order=1, mode='nearest')
    return warped.reshape(img.shape)

def align_multires(ref, tgt, multires=ALIGN_MULTIRES):
    """
    coarse-to-fine alignment returning aligned image and flow field.
    (This is a simple iterative optical-flow-like refinement; for production use
     replace with robust registration such as ECC or deep learning-based alignment.)
    """
    flow = np.zeros((2, *ref.shape), dtype=float)
    aligned = tgt.copy().astype(float)

    for res in multires:
        sigma = max(1.0, res/4.0)
        R = gaussian_filter(ref, sigma=sigma)
        T = gaussian_filter(aligned, sigma=sigma)
        grad = (R - T)
        # step scales smaller for finer resolutions
        step = 0.001 * (res / max(multires))
        # update flow
        flow[0] -= grad * step
        flow[1] -= grad * step
        aligned = warp(tgt, flow)

    return aligned, flow
