"""Data loading (bundled CSVs, raw NDBC buoy files) and optional re-download from the public APIs."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RAW_DIR


@dataclass
class Bathymetry:
    """Regular lat/lon grid. depth > 0 is water, depth < 0 is land elevation (m)."""
    lats: np.ndarray
    lons: np.ndarray
    depth: np.ndarray  # shape (len(lats), len(lons))

    @property
    def km_per_deg(self) -> tuple[float, float]:
        mid = float(np.mean(self.lats))
        return 111.32, 111.32 * np.cos(np.deg2rad(mid))  # (y, x)


def load_bathymetry(path: Path | str = RAW_DIR / "bathymetry_bouznika.csv") -> Bathymetry:
    df = pd.read_csv(path)
    grid = df.pivot(index="lat", columns="lon", values="depth_m").sort_index()
    return Bathymetry(grid.index.to_numpy(float), grid.columns.to_numpy(float), grid.to_numpy(float))


def load_offshore(path: Path | str = RAW_DIR / "offshore_bouznika.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values("time").reset_index(drop=True)


NDBC_COLS = "YY MM DD hh mm WDIR WSPD GST WVHT DPD APD MWD PRES ATMP WTMP DEWP VIS PTDY TIDE".split()


def load_ndbc_raw(path: Path | str = RAW_DIR / "ndbc_44013_sample.txt") -> pd.DataFrame:
    """Parse a raw NOAA NDBC standard-meteorological file ('MM' = missing)."""
    df = pd.read_csv(path, sep=r"\s+", comment="#", header=None, names=NDBC_COLS, na_values="MM")
    df["time"] = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm), utc=True)
    return df.drop(columns=["YY", "MM", "DD", "hh", "mm"]).sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Re-downloading (not needed to run the project: the CSVs above are committed)
# --------------------------------------------------------------------------------------------
EMODNET_PROFILE = "https://rest.emodnet-bathymetry.eu/depth_profile?geom=LINESTRING({lon0} {lat},{lon1} {lat})"
OPEN_METEO_MARINE = ("https://marine-api.open-meteo.com/v1/marine?latitude={lat}&longitude={lon}"
                     "&hourly=wave_height,swell_wave_period,wave_direction&start_date={start}&end_date={end}&timezone=GMT")
OPEN_METEO_WIND = ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
                   "&hourly=wind_speed_10m,wind_direction_10m&wind_speed_unit=ms&start_date={start}&end_date={end}&timezone=GMT")


def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed public endpoints)
        return json.loads(r.read())


def fetch_bathymetry(lat0=33.72, lat1=33.98, lon0=-7.45, lon1=-6.95, step=0.005, n_lon=101) -> pd.DataFrame:
    """Sample EMODnet (GEBCO 2024 outside European waters) along east-west lines."""
    recs = []
    for lat in np.arange(lat0, lat1 + 1e-9, step):
        prof = -np.asarray(_get_json(EMODNET_PROFILE.format(lon0=lon0, lon1=lon1, lat=round(lat, 4))), float)
        idx = np.round(np.linspace(0, len(prof) - 1, n_lon)).astype(int)
        for lon, d in zip(np.linspace(lon0, lon1, n_lon), prof[idx]):
            recs.append((round(lat, 4), round(lon, 4), round(float(d), 1)))
    return pd.DataFrame(recs, columns=["lat", "lon", "depth_m"])


def fetch_offshore(start="2025-11-01", end="2026-10-31", wave=(33.93, -7.30), wind=(33.83, -7.12)) -> pd.DataFrame:
    """Hourly Open-Meteo Marine hindcast + ERA5 wind for the offshore input point."""
    m = _get_json(OPEN_METEO_MARINE.format(lat=wave[0], lon=wave[1], start=start, end=end))["hourly"]
    w = _get_json(OPEN_METEO_WIND.format(lat=wind[0], lon=wind[1], start=start, end=end))["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(m["time"], utc=True).strftime("%Y-%m-%dT%H:%MZ"),
        "hs_m": m["wave_height"], "period_s": m["swell_wave_period"], "wave_dir_deg": m["wave_direction"],
        "wind_ms": w["wind_speed_10m"], "wind_dir_deg": w["wind_direction_10m"],
    }).dropna()
