"""Timestacks: one cross-shore pixel transect sampled in every frame and stacked over time.

A timestack turns a video into a 2-D image (rows x time) in which every wave is a diagonal streak:
the streak slope is the wave speed, the spacing is the period, and whitewater shows where it breaks.
This is the standard representation in coastal video monitoring (Argus-type stations).
"""
from __future__ import annotations

import numpy as np


def to_gray(frames: np.ndarray) -> np.ndarray:
    """(T, H, W, 3) RGB in [0,1] or uint8 -> (T, H, W) float luminance in [0,1]."""
    f = frames.astype(np.float32)
    if f.max() > 1.5:
        f /= 255.0
    if f.ndim == 3:
        return f
    return f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114


def timestack(frames: np.ndarray, col: int | None = None, band: int = 5) -> np.ndarray:
    """Average a vertical band of `band` columns centred on `col` -> (rows, T)."""
    g = to_gray(frames)
    c = g.shape[2] // 2 if col is None else col
    lo, hi = max(c - band // 2, 0), min(c + band // 2 + 1, g.shape[2])
    return g[:, :, lo:hi].mean(axis=2).T


def anomaly(stack: np.ndarray) -> np.ndarray:
    """Remove each row's typical brightness (haze, lighting gradients) and scale by its spread."""
    med = np.median(stack, axis=1, keepdims=True)
    mad = np.median(np.abs(stack - med), axis=1, keepdims=True) + 0.02
    return (stack - med) / mad
