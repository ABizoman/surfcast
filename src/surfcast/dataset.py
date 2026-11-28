"""Build the modelling table: offshore conditions x spots -> nearshore 'truth' -> noisy observer labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import physics
from .config import M_TO_FT, Config
from .spots import Spot

FEATURES = ["hs_m", "period_s", "swell_angle_deg", "wind_ms", "onshore_wind_ms",
            "dist_10m_km", "dist_20m_km", "slope_0_10", "curvature"]


def relative_angle(direction_deg, bearing_deg):
    """Signed angle (deg, -180..180) between a 'coming-from' direction and the shore-normal bearing."""
    return (np.asarray(direction_deg) - bearing_deg + 180) % 360 - 180


def nearshore_truth(off: pd.DataFrame, spot: Spot, cfg: Config) -> pd.DataFrame:
    theta0 = relative_angle(off.wave_dir_deg.to_numpy(), spot.bearing_deg)
    onshore = off.wind_ms.to_numpy() * np.cos(np.deg2rad(off.wind_dir_deg.to_numpy() - spot.bearing_deg))
    hb = physics.surf_height(off.hs_m.to_numpy(), off.period_s.to_numpy(), theta0, spot.profile_h_m,
                             spot.curvature, cfg.breaker_index, cfg.lineup_depth_m)
    hb = hb * physics.wind_factor(onshore)
    d = off[["time", "hs_m", "period_s", "wave_dir_deg", "wind_ms", "wind_dir_deg"]].copy()
    d["spot"] = spot.name
    d["swell_angle_deg"] = theta0
    d["onshore_wind_ms"] = onshore
    for k, v in spot.features().items():
        d[k] = v
    d["truth_ft"] = np.clip(hb, 0.03, None) * M_TO_FT
    return d


def simulate_observers(df: pd.DataFrame, cfg: Config, rng: np.random.Generator) -> pd.DataFrame:
    """Human surf reports: each observer has a personal bias, multiplicative noise and rounds to 0.5 ft."""
    df = df.copy()
    cols = []
    for i, bias in enumerate(cfg.observer_biases):
        noise = rng.lognormal(0.0, cfg.observer_noise, len(df))
        df[f"obs{i}"] = np.round(df.truth_ft * bias * noise * 2) / 2
        cols.append(f"obs{i}")
    df["report_ft"] = df[cols].mean(axis=1)
    df["report_spread_ft"] = df[cols].std(axis=1)
    return df


def build_dataset(off: pd.DataFrame, spots: list[Spot], cfg: Config) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    df = pd.concat([nearshore_truth(off, s, cfg) for s in spots], ignore_index=True)
    return simulate_observers(df, cfg, rng)


def sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Down-weight labels the observers disagree on (Surfline-style label confidence)."""
    return 1.0 / (1.0 + df["report_spread_ft"].to_numpy() / np.maximum(df["report_ft"].to_numpy(), 0.5))
