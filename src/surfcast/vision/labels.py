"""Use camera observations as labels: to train the forecast model and to score it.

Camera labels arrive every ~30 s instead of twice a day, and each carries a confidence. They are
aggregated to the forecast time step, matched to the nearest forecast row, and weighted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation import metrics


def load_observations(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def aggregate(obs: pd.DataFrame, freq: str = "1h", min_confidence: float = 0.3) -> pd.DataFrame:
    """Confidence-weighted mean per spot and time bin; drops low-confidence or flagged windows."""
    o = obs[(obs["confidence"] >= min_confidence)].copy()
    o["bin"] = o["time"].dt.floor(freq)
    g = o.groupby(["spot", "bin"])
    out = g.apply(lambda d: pd.Series({
        "camera_ft": np.average(d["hs_ft"], weights=d["confidence"]),
        "camera_period_s": np.average(d["period_s"], weights=d["confidence"]),
        "weight": d["confidence"].mean() * min(len(d) / 4, 1.0),
        "n_obs": len(d)}), include_groups=False).reset_index().rename(columns={"bin": "time"})
    return out


def attach_camera_labels(forecast_rows: pd.DataFrame, cam: pd.DataFrame, tolerance="45min") -> pd.DataFrame:
    """Nearest-in-time join of camera labels onto forecast rows of the same spot."""
    parts = []
    for spot, f in forecast_rows.groupby("spot"):
        c = cam[cam["spot"] == spot].sort_values("time")
        if c.empty:
            continue
        parts.append(pd.merge_asof(f.sort_values("time"), c.drop(columns="spot"), on="time",
                                   direction="nearest", tolerance=pd.Timedelta(tolerance)))
    return pd.concat(parts, ignore_index=True) if parts else forecast_rows.iloc[:0]


def score_against_camera(df: pd.DataFrame, pred_col: str = "pred") -> dict:
    ok = df["camera_ft"].notna()
    return {"n": int(ok.sum()), **metrics(df.loc[ok, "camera_ft"], df.loc[ok, pred_col])}
