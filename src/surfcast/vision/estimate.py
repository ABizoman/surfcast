"""Classical (non-learned) surf estimator working on a timestack + calibrated camera.

1. Anomaly image: subtract each row's typical brightness -> whitewater is positive, wave faces
   turned toward the camera are darker (negative).
2. Per frame, every contiguous run of dark rows is a wave face. Its vertical size in metres comes
   from photogrammetry (camera.height_from_rows). Whitewater is not used for height because it
   lies flat on the water after breaking and inflates the apparent size.
3. Per wave, keep the largest size reached (the moment of breaking); the clip's significant height
   is the mean of the highest third of the individual waves (the same definition as Hs).
4. Period from the autocorrelation of the surf-zone signal.
A small linear calibration (fitted on rendered clips with exact truth) removes the systematic bias
caused by foam that lies flat on the water rather than on the vertical face.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import find_peaks

from .camera import Camera
from .timestack import anomaly


@dataclass
class ClipEstimate:
    hs_raw_m: float
    hs_m: float
    period_s: float
    n_waves: int
    break_range_m: float
    foam_fraction: float
    quality: float          # 0..1 heuristic confidence

    def to_dict(self):
        return asdict(self)


def estimate_period(stack: np.ndarray, fps: float, rows: slice | None = None, tmin=4.0, tmax=20.0) -> float:
    """Dominant wave period from the autocorrelation of the surf-zone brightness signal."""
    a = anomaly(np.asarray(stack, np.float32))
    a = a[rows] if rows is not None else a
    ac_rows = []
    for r in a:                                           # per-row autocorrelation, then average
        x = r - r.mean()
        c = np.correlate(x, x, mode="full")[len(x) - 1:]
        ac_rows.append(c / (c[0] + 1e-9))
    ac = np.mean(ac_rows, axis=0)
    lo, hi = int(tmin * fps), min(int(tmax * fps), len(ac) - 1)
    if hi <= lo + 1:
        return float("nan")
    seg = ac[lo:hi]
    pk, _ = find_peaks(seg)
    if len(pk) == 0:
        return float("nan")
    # first peak that is nearly as strong as the strongest -> avoids locking onto 2T, 3T harmonics
    strong = pk[seg[pk] >= seg[pk].max() - 0.15]
    k = lo + int(strong[0])
    y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
    den = y0 - 2 * y1 + y2
    if abs(den) > 1e-9:
        k = k + float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
    return float(k / fps)


def frame_segments(col_anom: np.ndarray, thr: float = 2.5, min_len: int = 2, max_gap: int = 1):
    """Contiguous runs of |anomaly| > thr in one frame's column -> list of (top_row, bottom_row)."""
    on = np.abs(col_anom) > thr
    segs, start, gap = [], None, 0
    for i, v in enumerate(on):
        if v:
            if start is None:
                start = i
            gap = 0
            end = i
        elif start is not None:
            gap += 1
            if gap > max_gap:
                if end - start + 1 >= min_len:
                    segs.append((start, end))
                start, gap = None, 0
    if start is not None and end - start + 1 >= min_len:
        segs.append((start, end))
    return segs


def estimate_clip(stack: np.ndarray, camera: Camera, fps: float, face_thr: float = 0.06, foam_thr: float = 0.25,
                  calib: tuple[float, float, float] | None = None) -> ClipEstimate:
    """stack: (rows, T) timestack with values in [0,1]."""
    s = stack.astype(np.float32)
    a = s - np.median(s, axis=1, keepdims=True)          # brightness anomaly per row
    rows, n_t = a.shape
    hz = max(int(np.ceil(camera.horizon_row())) + 2, 0)
    face = np.minimum(a, 0) / face_thr                    # wave faces turned to the camera are darker
    heights = np.zeros(n_t)
    ranges = np.full(n_t, np.nan)
    for t in range(n_t):
        best = 0.0
        for top, bot in frame_segments(face[:, t], 1.0, min_len=2, max_gap=1):
            if top <= hz or bot >= rows - 2:              # touching the horizon or the image bottom
                continue
            hgt = float(camera.height_from_rows(top - 0.5, bot + 0.5))
            if hgt > best:
                best, ranges[t] = hgt, float(camera.range_of(bot + 0.5))
        heights[t] = best
    period = estimate_period(stack, fps, slice(hz, rows))
    dist = max(int(0.6 * period * fps), 1) if np.isfinite(period) else max(int(3 * fps), 1)
    peaks, _ = find_peaks(heights, distance=dist)
    wave_h = np.sort(heights[peaks])[::-1] if len(peaks) else np.array([heights.max()])
    hs_raw = float(wave_h[: max(1, len(wave_h) // 3)].mean())
    valid = ranges[peaks] if len(peaks) else ranges
    r_break = float(np.nanmedian(valid)) if np.isfinite(valid).any() else float(camera.range_of(rows * 0.6))
    foam = float(np.mean(a[hz:] > foam_thr))
    hs = hs_raw
    if calib is not None:
        c0, c1, c2 = calib
        hs = float(max(c0 + c1 * hs_raw + c2 * hs_raw * camera.height_m / r_break, 0.0))
    quality = float(np.clip(len(peaks) / 4, 0, 1) * (1.0 if np.isfinite(period) else 0.3)
                    * np.clip(1.5 - foam * 2, 0.2, 1.0))
    return ClipEstimate(hs_raw, hs, period, int(len(peaks)), r_break, foam, quality)


def fit_calibration(raw: np.ndarray, geom: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    """Least-squares fit of truth ~ c0 + c1*raw + c2*raw*geom  (geom = camera height / break range)."""
    X = np.c_[np.ones_like(raw), raw, raw * geom]
    ok = np.isfinite(X).all(axis=1) & np.isfinite(truth)
    coef, *_ = np.linalg.lstsq(X[ok], truth[ok], rcond=None)
    return tuple(float(c) for c in coef)
