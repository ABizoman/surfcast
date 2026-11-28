"""Pinhole camera looking out to sea, and its calibration.

Geometry (one vertical plane per image column): the camera sits `height_m` above mean sea level,
`setback_m` behind the shoreline, pitched down by `pitch_deg`. An image row v sees the ray at
angle  a(v) = pitch + atan((v - cy) / f)  below the horizontal.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class Camera:
    height_m: float = 15.0
    pitch_deg: float = 4.0
    focal_px: float = 220.0
    width: int = 192
    rows: int = 128
    setback_m: float = 60.0

    @property
    def cy(self) -> float:
        return (self.rows - 1) / 2

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2

    def ray_angle(self, v):
        return np.deg2rad(self.pitch_deg) + np.arctan((np.asarray(v, float) - self.cy) / self.focal_px)

    def row_of(self, horiz_range_m, z_m=0.0):
        """Image row of a point at horizontal range r from the camera and elevation z."""
        a = np.arctan((self.height_m - np.asarray(z_m)) / np.asarray(horiz_range_m))
        return self.cy + self.focal_px * np.tan(a - np.deg2rad(self.pitch_deg))

    def range_of(self, v, z_m=0.0):
        """Horizontal range (m) of the point on the plane z = z_m seen at row v (inf above horizon)."""
        a = self.ray_angle(v)
        with np.errstate(divide="ignore"):
            r = (self.height_m - z_m) / np.tan(a)
        return np.where(a > 0, r, np.inf)

    def horizon_row(self) -> float:
        return self.cy - self.focal_px * np.tan(np.deg2rad(self.pitch_deg))

    def metres_per_pixel(self, v):
        """Approximate vertical metres per pixel for a feature at the sea-level point seen at row v."""
        return self.height_from_rows(np.asarray(v) - 0.5, np.asarray(v) + 0.5)

    def height_from_rows(self, v_top, v_bottom):
        """Photogrammetric height of a vertical feature whose base (row v_bottom) sits on the sea
        surface: its range comes from the base, its top elevation from the top row's ray."""
        r = self.range_of(v_bottom)
        return self.height_m - r * np.tan(self.ray_angle(v_top))

    def to_dict(self) -> dict:
        return asdict(self)


def calibrate(gcps_rows, gcps_range_m, gcps_z_m=None, width=192, rows=128, init: Camera | None = None,
              height_m: float | None = None) -> Camera:
    """Fit camera height, pitch and focal length from ground control points (GCPs).

    gcps_rows: image rows of known features; gcps_range_m: their horizontal distance from the camera
    (from a map: jetty end, buoy, shoreline); gcps_z_m: their elevation (default sea level).
    Sea-level points alone cannot separate camera height from zoom: include at least one point with
    a known elevation (jetty, lighthouse, building) or pass the surveyed `height_m`.
    """
    v = np.asarray(gcps_rows, float)
    r = np.asarray(gcps_range_m, float)
    z = np.zeros_like(v) if gcps_z_m is None else np.asarray(gcps_z_m, float)
    c0 = init or Camera(width=width, rows=rows)

    def cam_from(p):
        hm = height_m if height_m is not None else p[0]
        return Camera(height_m=float(hm), pitch_deg=float(p[-2]), focal_px=float(p[-1]), width=width, rows=rows,
                      setback_m=c0.setback_m)

    def resid(p):
        return cam_from(p).row_of(r, z) - v

    if height_m is None:
        x0, lo, hi = [c0.height_m, c0.pitch_deg, c0.focal_px], [1.0, -10.0, 50.0], [200.0, 45.0, 5000.0]
    else:
        x0, lo, hi = [c0.pitch_deg, c0.focal_px], [-10.0, 50.0], [45.0, 5000.0]
    sol = least_squares(resid, x0=x0, bounds=(lo, hi))
    return cam_from(sol.x)
