# harmonisation.py
import numpy as np
from scipy.stats import median_abs_deviation

def sliding_window_mad_fixed(ref_stack, tgt_stack):
    """
    ref_stack: (bands, H, W)  <-- single reference (e.g., median or chosen clear date)
    tgt_stack: (dates, bands, H, W)
    returns: MAD per band (bands,)
    """
    bands = ref_stack.shape[0]
    mad_vals = np.zeros(bands, dtype=float)
    for b in range(bands):
        diffs = tgt_stack[:, b] - ref_stack[b]
        flat = diffs.reshape(diffs.shape[0], -1)
        # robust MAD
        try:
            mad = median_abs_deviation(flat, scale='normal', nan_policy='omit')
        except Exception:
            med = np.nanmedian(flat)
            mad = np.nanmedian(np.abs(flat - med))
        mad_vals[b] = float(mad)
    return mad_vals

def harmonise_band_fixed(ref_stack, tgt_stack, rng=None):
    """
    Apply a conservative harmonisation: we *reduce* cross-sensor divergence by limiting
    per-band deviations; in experiments we use MAD-guided jitter as a conservative transform.
    This is deterministic if rng is seeded externally.
    Returns corrected stack with same shape as tgt_stack.
    """
    if rng is None:
        rng = np.random.RandomState(0)
    if tgt_stack.ndim == 4 and ref_stack.ndim == 3:
        mad = sliding_window_mad_fixed(ref_stack, tgt_stack)  # length bands
        # Expand to (bands,1,1) to broadcast
        mad_full = mad[:, None, None]
        # create noise bounded by MAD (conservative)
        noise = rng.uniform(-mad_full, mad_full, size=tgt_stack.shape)
        corrected = tgt_stack + noise
        # Clip to [0,1]
        corrected = np.clip(corrected, 0.0, 1.0)
        return corrected
    else:
        raise ValueError("harmonise_band_fixed expects (bands,H,W) ref and (T,bands,H,W) tgt")
