"""Extract each surf spot's geometry from the bathymetry grid: coastline point, shore-normal bearing,
cross-shore depth profile, and bathymetry descriptors used as ML features."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from .data import Bathymetry


@dataclass
class Spot:
    name: str
    lat: float
    lon: float
    bearing_deg: float          # compass bearing pointing seaward (shore normal)
    dist_10m_km: float
    dist_20m_km: float
    slope_0_10: float           # mean bed slope between shoreline and 10 m depth
    curvature: float            # depth Laplacian (m/km^2) in 3-25 m: < 0 focuses energy
    profile_s_km: np.ndarray = field(repr=False)
    profile_h_m: np.ndarray = field(repr=False)

    def features(self) -> dict:
        return dict(dist_10m_km=self.dist_10m_km, dist_20m_km=self.dist_20m_km,
                    slope_0_10=self.slope_0_10, curvature=self.curvature, bearing_deg=self.bearing_deg)


class SpotExtractor:
    def __init__(self, bathy: Bathymetry, smooth_sigma: float = 1.0):
        self.b = bathy
        ky, kx = bathy.km_per_deg
        self.ky, self.kx = ky, kx
        self.y = (bathy.lats - bathy.lats[0]) * ky
        self.x = (bathy.lons - bathy.lons[0]) * kx
        ds = gaussian_filter(bathy.depth, smooth_sigma)
        gy, gx = np.gradient(ds, self.y, self.x)
        lap = np.gradient(gy, self.y, axis=0) + np.gradient(gx, self.x, axis=1)
        kw = dict(bounds_error=False, fill_value=np.nan)
        self._d = RegularGridInterpolator((self.y, self.x), bathy.depth, **kw)
        self._gy = RegularGridInterpolator((self.y, self.x), gy, **kw)
        self._gx = RegularGridInterpolator((self.y, self.x), gx, **kw)
        self._lap = RegularGridInterpolator((self.y, self.x), lap, bounds_error=False, fill_value=0.0)

    def depth_at(self, lat, lon):
        return self._d(np.c_[(np.atleast_1d(lat) - self.b.lats[0]) * self.ky,
                             (np.atleast_1d(lon) - self.b.lons[0]) * self.kx])

    def _coast_x(self, y_km: float) -> float:
        xs = np.linspace(0, self.x[-1], 4000)
        d = self._d(np.c_[np.full_like(xs, y_km), xs])
        if not (d <= 0.5).any():
            raise ValueError("no coastline on this latitude inside the grid")
        return float(xs[np.argmax(d <= 0.5)])  # first land point going east (coast faces west/north-west)

    def extract(self, name: str, lat: float, max_depth: float = 80.0, step_km: float = 0.05) -> Spot:
        y0 = (lat - self.b.lats[0]) * self.ky
        x0 = self._coast_x(y0)
        p = np.array([[y0, x0 - 1.0]])                       # gradient ~1 km offshore
        vy, vx = float(self._gy(p)[0]), float(self._gx(p)[0])
        bearing = (np.degrees(np.arctan2(vx, vy)) + 360) % 360
        uy, ux = np.cos(np.deg2rad(bearing)), np.sin(np.deg2rad(bearing))
        s = np.arange(0, 30, step_km)
        prof = self._d(np.c_[y0 + s * uy, x0 + s * ux])
        prof = np.maximum.accumulate(np.nan_to_num(prof, nan=np.nanmax(prof)))  # monotone seaward
        k = int(np.argmax(prof >= max_depth)) if (prof >= max_depth).any() else len(prof) - 1
        s, h = s[: k + 1], np.clip(prof[: k + 1], 0.3, None)
        sel = (h > 3) & (h < 25)
        curv = float(np.mean(self._lap(np.c_[y0 + s[sel] * uy, x0 + s[sel] * ux]))) if sel.any() else 0.0
        d10 = float(s[np.argmax(h >= 10)])
        return Spot(name, lat=y0 / self.ky + self.b.lats[0], lon=x0 / self.kx + self.b.lons[0],
                    bearing_deg=float(bearing), dist_10m_km=d10, dist_20m_km=float(s[np.argmax(h >= 20)]),
                    slope_0_10=10.0 / (1000 * max(d10, 0.05)), curvature=curv,
                    profile_s_km=s[::-1], profile_h_m=h[::-1])  # both ordered offshore -> shore

    def extract_all(self, spots: dict[str, float], max_depth: float = 80.0) -> list[Spot]:
        return [self.extract(n, la, max_depth) for n, la in spots.items()]


def spots_table(spots: list[Spot]) -> pd.DataFrame:
    return pd.DataFrame([{"spot": s.name, "lat": s.lat, "lon": s.lon, **s.features()} for s in spots])
