"""Synthetic surf-cam with exact ground truth.

Waves are propagated over a real cross-shore depth profile with the same physics as the forecast
model (dispersion, shoaling, depth-limited breaking), individual wave heights follow a Rayleigh
distribution, and the 3-D sea surface is ray-marched through the pinhole camera ("voxel-space"
heightfield rendering) with face shading, whitewater, haze, glare and sensor noise.

Because every pixel is generated from known wave heights, the renderer provides labelled data to
(1) measure the accuracy of the vision estimators and (2) pre-train the CNN before fine-tuning on
real footage.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import physics
from .camera import Camera


@dataclass
class Lighting:
    brightness: float = 1.0
    contrast: float = 1.0
    haze_m: float = 2500.0       # visibility scale: larger = clearer
    noise: float = 0.02          # sensor noise std (0-1 scale)
    glare: float = 0.0           # 0..1 strength of a sun-glint band
    sea_rgb: tuple = (0.10, 0.32, 0.40)
    sky_rgb: tuple = (0.72, 0.80, 0.88)
    sand_rgb: tuple = (0.80, 0.72, 0.55)

    @classmethod
    def random(cls, rng: np.random.Generator) -> Lighting:
        sea = np.array([0.10, 0.32, 0.40]) * rng.uniform(0.7, 1.3, 3)
        return cls(brightness=rng.uniform(0.75, 1.2), contrast=rng.uniform(0.8, 1.2),
                   haze_m=rng.uniform(800, 5000), noise=rng.uniform(0.01, 0.05),
                   glare=rng.uniform(0, 0.6) if rng.random() < 0.4 else 0.0,
                   sea_rgb=tuple(np.clip(sea, 0.02, 0.8)))


@dataclass
class Scene:
    hs_m: float
    period_s: float
    profile_x_m: np.ndarray            # cross-shore distance from shoreline, increasing offshore
    profile_h_m: np.ndarray            # depth at profile_x_m
    camera: Camera = field(default_factory=Camera)
    lighting: Lighting = field(default_factory=Lighting)
    fps: float = 3.0
    n_frames: int = 160
    obliquity_deg: float = 0.0         # crest angle to the shoreline
    gamma: float = 0.78
    lineup_depth_m: float = 4.5
    seed: int = 0


@dataclass
class Truth:
    hs_lineup_m: float                 # mean of the highest third of individual breaker heights in the clip
    wave_heights_m: np.ndarray         # individual breaker heights (m)
    period_s: float
    breakpoint_x_m: float              # mean cross-shore breaking position
    n_waves: int


class SurfCamRenderer:
    def __init__(self, scene: Scene):
        self.s = scene
        self.rng = np.random.default_rng(scene.seed)
        x = np.arange(0.0, float(scene.profile_x_m.max()), 1.0)
        self.x = x
        self.h = np.interp(x, scene.profile_x_m, scene.profile_h_m)
        T = scene.period_s
        self.omega = 2 * np.pi / T
        k = 2 * np.pi / physics.wavelength(np.clip(self.h, 0.05, None), T)
        self.K = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(x))])  # phase integral
        t_end = scene.n_frames / scene.fps
        # crest index n = round((omega*t + K(x)) / 2pi) spans every wave in the field during the clip
        self.n_lo = -2
        self.n_hi = int(np.ceil((self.omega * t_end + self.K.max()) / (2 * np.pi))) + 2
        n = np.arange(self.n_lo, self.n_hi + 1)
        # Rayleigh individual heights normalised so the mean of the top third equals Hs
        f = np.sqrt(-np.log(self.rng.uniform(1e-6, 1, len(n)))) / 1.416
        self.H0n = scene.hs_m * f
        prof_off_to_shore = self.h[::-1]
        Hn = physics.transform_profile(self.H0n, np.full(len(n), T), np.zeros(len(n)),
                                       prof_off_to_shore, 0.0, scene.gamma)[:, ::-1]      # (n, x) shore->off
        unsat = physics.transform_profile(self.H0n, np.full(len(n), T), np.zeros(len(n)),
                                          prof_off_to_shore, 0.0, 10.0)[:, ::-1]
        self.Hn = Hn
        self.broken = Hn < 0.98 * unsat                                                    # (n, x)
        self.along_phase = self.rng.uniform(0, 2 * np.pi, 3)

    # ---------------- ground truth ----------------
    def truth(self) -> Truth:
        s = self.s
        t = np.arange(s.n_frames) / s.fps
        lineup = self.h <= s.lineup_depth_m
        # waves whose crest is inside the lineup at some point of the clip
        n_in = set()
        for ti in t:
            phi = self.omega * ti + self.K[lineup]
            n_in.update(np.unique(np.round(phi / (2 * np.pi)).astype(int)).tolist())
        idx = np.array(sorted(i - self.n_lo for i in n_in if self.n_lo <= i <= self.n_hi))
        hb = self.Hn[idx][:, lineup].max(axis=1)
        top = np.sort(hb)[::-1][: max(1, len(hb) // 3)]
        bx = [float(self.x[np.flatnonzero(self.broken[i]).max()]) for i in idx if self.broken[i].any()]
        return Truth(float(top.mean()), hb, s.period_s, float(np.mean(bx)) if bx else 0.0, len(hb))

    # ---------------- surface ----------------
    def surface(self, x, y, t):
        """Elevation, crest/trough shading slope and foam at cross-shore x (m), alongshore y (m), time t."""
        s = self.s
        xi = np.clip(np.round(x).astype(int), 0, len(self.x) - 1)
        alpha = np.deg2rad(s.obliquity_deg)
        c = self.along_phase
        wiggle = 0.35 * np.sin(y / 37.0 + c[0]) + 0.25 * np.sin(y / 91.0 + c[1]) + 0.15 * np.sin(y / 13.0 + c[2])
        k0 = 2 * np.pi / physics.deep_water_wavelength(s.period_s)
        phi = self.omega * t + self.K[xi] + np.sin(alpha) * k0 * y + wiggle
        n = np.round(phi / (2 * np.pi)).astype(int)
        theta = phi - 2 * np.pi * n                          # 0 at crest; < 0 on the shoreward (front) face
        ni = np.clip(n - self.n_lo, 0, len(self.H0n) - 1)
        H = self.Hn[ni, xi]
        brk = self.broken[ni, xi]
        steep = np.clip(H / np.maximum(self.h[xi], 0.3) / s.gamma, 0, 1)   # 1 at breaking
        th = np.where(theta < 0, theta * (1 + 1.5 * steep), theta * (1 - 0.3 * steep))
        th = np.clip(th, -np.pi, np.pi)
        g = ((1 + np.cos(th)) / 2) ** (1 + 3 * steep)
        eta = H * (g - 0.3)
        face = np.where(theta < 0, -np.sin(th) * g, 0.0) * np.clip(H / 1.5, 0, 1)       # front face -> darker
        foam = np.where(brk & (theta > -1.3) & (theta < 0.5), 1.0, 0.0)
        foam = np.maximum(foam, np.where(brk & (theta >= 0.5), np.exp(-(theta - 0.5) * 3.0) * 0.6, 0.0))
        foam *= np.where(self.h[xi] < 0.25, 0.3, 1.0)
        land = x < 0
        return np.where(land, 0.0, eta), face, np.where(land, 0.0, foam), land

    # ---------------- rendering ----------------
    def render(self, cols: np.ndarray | None = None, frames: np.ndarray | None = None) -> np.ndarray:
        """Render frames as float32 RGB in [0, 1], shape (n_frames, rows, len(cols), 3)."""
        s, cam, L = self.s, self.s.camera, self.s.lighting
        cols = np.arange(cam.width) if cols is None else np.asarray(cols)
        frames = np.arange(s.n_frames) if frames is None else np.asarray(frames)
        v_dense = np.arange(cam.rows - 0.5, cam.horizon_row() + 0.5, -0.25)       # bottom -> horizon
        r = cam.range_of(v_dense)
        r = r[np.isfinite(r) & (r > 1)]
        r = np.concatenate([r, r[-1] * np.geomspace(1.02, 4, 40)])                 # beyond the top row
        az = (cols - cam.cx) / cam.focal_px
        R = np.repeat(r[:, None], len(cols), axis=1)                              # horizontal range per sample
        Y = r[:, None] * az[None, :]                                               # alongshore offset
        X = R - cam.setback_m
        out = np.empty((len(frames), cam.rows, len(cols), 3), np.float32)
        sky = np.array(L.sky_rgb)
        sea = np.array(L.sea_rgb)
        sand = np.array(L.sand_rgb)
        rows = np.arange(cam.rows) + 0.5
        hz = cam.horizon_row()
        for fi, f in enumerate(frames):
            t = f / s.fps
            eta, face, foam, land = self.surface(X, Y, t)
            z = np.where(land, np.clip(-X * 0.05, 0, 3), eta)
            v = cam.row_of(R, z)
            vmin = np.minimum.accumulate(v, axis=0)
            slope = np.gradient(eta, r, axis=0)                   # > 0 on faces turned toward the camera
            refl = np.clip(0.40 - 5.0 * slope - 0.25 * np.clip(face, 0, 1), 0.03, 0.85)[..., None]
            col_rgb = sea * (1 - refl) + sky * 0.9 * refl
            col_rgb = col_rgb * (1 - foam[..., None]) + foam[..., None] * np.array([0.95, 0.96, 0.97])
            col_rgb = np.where(land[..., None], sand * (0.9 + 0.1 * np.sin(X / 3.0))[..., None], col_rgb)
            hazew = (1 - np.exp(-R / L.haze_m))[..., None]
            col_rgb = col_rgb * (1 - hazew) + sky * hazew
            img = np.empty((cam.rows, len(cols), 3), np.float32)
            for j in range(len(cols)):
                idx = np.searchsorted(-vmin[:, j], -rows, side="left")
                vis = idx < len(r)
                img[:, j] = np.where(vis[:, None], col_rgb[np.clip(idx, 0, len(r) - 1), j], 0)
                skyrows = ~vis
                grad = np.clip((hz - rows[skyrows]) / max(cam.rows, 1), 0, 1)[:, None]
                img[skyrows, j] = sky * (1 - 0.25 * grad)
            out[fi] = img
        if L.glare > 0:
            gx = np.exp(-((cols - cam.width * 0.6) / (cam.width * 0.12)) ** 2)
            gy = np.exp(-((np.arange(cam.rows) - (hz + 8)) / 10.0) ** 2)
            out += (L.glare * 0.5 * gy[:, None] * gx[None, :])[None, :, :, None]
        out = (out - 0.5) * L.contrast + 0.5
        out *= L.brightness
        out += self.rng.normal(0, L.noise, out.shape).astype(np.float32)
        return np.clip(out, 0, 1)


def profile_from_spot(spot) -> tuple[np.ndarray, np.ndarray]:
    """Spot profile (offshore -> shore, km) -> (x from shoreline in m increasing offshore, depth)."""
    x = spot.profile_s_km[::-1] * 1000.0
    h = spot.profile_h_m[::-1]
    return x, h


def auto_camera(profile_x, profile_h, hs_m, period_s, rng=None, rows=192, width=192, height_m=None,
                gamma=0.78) -> Camera:
    """Place a zoomed surf-cam that frames shoreline..beyond the break (randomised when rng is given)."""
    from scipy.optimize import brentq
    rng = rng or np.random.default_rng(0)
    H = physics.transform_profile([hs_m * 1.3], [period_s], [0.0], profile_h[::-1], 0.0, gamma)[0][::-1]
    unsat = physics.transform_profile([hs_m * 1.3], [period_s], [0.0], profile_h[::-1], 0.0, 10.0)[0][::-1]
    br = np.flatnonzero(H < 0.98 * unsat)
    x_break = float(profile_x[br.max()]) if br.size else 200.0
    cam_h = float(height_m or rng.uniform(12, 40))
    setback = float(rng.uniform(30, 120))
    r_near = setback + rng.uniform(0.15, 0.45) * x_break
    r_far = setback + x_break * rng.uniform(1.25, 1.6) + 40
    a_n, a_f = np.arctan(cam_h / max(r_near, 5.0)), np.arctan(cam_h / r_far)
    cy = (rows - 1) / 2
    v_n, v_f = rows * rng.uniform(0.92, 0.99), rows * rng.uniform(0.08, 0.2)
    ratio = (v_n - cy) / (v_f - cy)
    p = brentq(lambda p: np.tan(a_n - p) - ratio * np.tan(a_f - p), a_f + 1e-6, a_n - 1e-6)
    focal = float((v_n - cy) / np.tan(a_n - p))
    return Camera(height_m=cam_h, pitch_deg=float(np.rad2deg(p)), focal_px=focal, width=width, rows=rows,
                  setback_m=setback)
