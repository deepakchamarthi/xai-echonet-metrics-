# src/metrics/metrics.py
# Robust NumPy implementations of LFOR, BDI, ACS, FW-IoU.
# Inputs are 2D arrays (H,W) in [0,1] for heatmaps, and binary masks (0/1).
# No Torch tensors inside these functions.

from __future__ import annotations
import numpy as np

_EPS = 1e-8

def _ensure_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {a.shape}")
    return a

def _binarize_mask(mask: np.ndarray) -> np.ndarray:
    m = _ensure_2d(mask)
    return (m > 0).astype(np.uint8)

def _topk_binary(heat: np.ndarray, k: float) -> np.ndarray:
    """Return a binary map selecting the top-k% pixels of heat."""
    h = _ensure_2d(heat).astype(np.float32)
    h = np.clip(h, 0.0, None)
    k = float(np.clip(k, 0.0, 1.0))
    n = max(1, int(round(h.size * k)))
    flat = h.reshape(-1)
    # threshold at the n-th largest value (stable for ties)
    if n >= flat.size:
        thr = flat.min()
    else:
        thr = np.partition(flat, -n)[-n]
    E = (h >= thr).astype(np.uint8)
    return E

def lfor(heat: np.ndarray, mask: np.ndarray | None) -> float:
    """
    Localization Fraction Overlap Ratio:
    fraction of total heat mass that falls inside the ground-truth mask.
    """
    if mask is None:
        return float("nan")
    h = _ensure_2d(heat).astype(np.float32)
    h = np.clip(h, 0.0, None)
    m = _binarize_mask(mask)
    denom = float(h.sum()) + _EPS
    return float((h * m).sum() / denom)

def acs(heat: np.ndarray, mask: np.ndarray | None, k: float = 0.10) -> float:
    """
    Area Coverage Score:
    fraction of mask area covered by the top-k% explanation.
    """
    if mask is None:
        return float("nan")
    E = _topk_binary(heat, k)
    m = _binarize_mask(mask)
    inter = int((E & m).sum())
    denom = int(m.sum()) + 1  # +1 to avoid 0/0 for empty masks
    return float(inter / denom)

def fwiou(heat: np.ndarray, mask: np.ndarray | None, k: float = 0.10) -> float:
    """
    Foreground-Weighted IoU between top-k% explanation and mask.
    """
    if mask is None:
        return float("nan")
    E = _topk_binary(heat, k)
    m = _binarize_mask(mask)
    inter = int((E & m).sum())
    union = int((E | m).sum()) + 1
    return float(inter / union)

def bdi(heat: np.ndarray, heat_aug: np.ndarray) -> float:
    """
    Blur/Dispersion Index under a small jitter:
    mean absolute change normalized by mean energy.
    """
    h  = _ensure_2d(heat).astype(np.float32)
    ha = _ensure_2d(heat_aug).astype(np.float32)
    if h.shape != ha.shape:
        # last-resort resize of ha to match h
        try:
            import cv2
            ha = cv2.resize(ha, (h.shape[1], h.shape[0]), interpolation=cv2.INTER_LINEAR)
        except Exception:
            # fallback: crop or pad
            H, W = h.shape
            ha2 = np.zeros_like(h)
            hh, ww = min(H, ha.shape[0]), min(W, ha.shape[1])
            ha2[:hh, :ww] = ha[:hh, :ww]
            ha = ha2
    denom = float(h.mean()) + _EPS
    return float(np.mean(np.abs(h - ha)) / denom)
