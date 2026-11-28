"""Generate labelled synthetic clips (timestacks + camera + exact truth) in parallel."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Config
from ..data import load_bathymetry
from ..spots import SpotExtractor
from .camera import Camera
from .render import Lighting, Scene, SurfCamRenderer, auto_camera, profile_from_spot
from .timestack import timestack

CAM_KEYS = ("height_m", "pitch_deg", "focal_px", "setback_m")


@dataclass
class ClipSpec:
    seed: int
    rows: int = 192
    n_frames: int = 160
    fps: float = 3.0
    band: int = 5
    domain: str = "default"        # "new_station": unseen camera type, for the fine-tuning experiment
    hs_m: float | None = None      # fix the offshore conditions instead of sampling them
    period_s: float | None = None
    spot_index: int | None = None


def _profiles():
    cfg = Config()
    ex = SpotExtractor(load_bathymetry())
    return [profile_from_spot(s) for s in ex.extract_all(cfg.spots)]


_PROFILES = None


def make_clip(spec: ClipSpec) -> dict:
    global _PROFILES
    if _PROFILES is None:
        _PROFILES = _profiles()
    rng = np.random.default_rng(spec.seed)
    x, h = _PROFILES[spec.spot_index if spec.spot_index is not None else rng.integers(len(_PROFILES))]
    if spec.hs_m is None:
        h = h * rng.uniform(0.7, 1.4)                              # vary beach steepness
    hs = spec.hs_m if spec.hs_m is not None else float(np.exp(rng.uniform(np.log(0.4), np.log(4.0))))
    T = spec.period_s if spec.period_s is not None else float(rng.uniform(6, 15))
    new = spec.domain == "new_station"
    cam = auto_camera(x, h, hs, T, rng, rows=spec.rows, width=192,
                      height_m=float(rng.uniform(45, 70)) if new else None)
    light = Lighting.random(rng)
    if new:                                                        # hazy, low-contrast station
        light.haze_m, light.contrast = float(rng.uniform(400, 900)), float(rng.uniform(0.6, 0.8))
    scene = Scene(hs, T, x, h, cam, light, fps=spec.fps, n_frames=spec.n_frames,
                  obliquity_deg=float(rng.normal(0, 4)), seed=spec.seed)
    r = SurfCamRenderer(scene)
    c = cam.width // 2 + int(rng.integers(-40, 40))
    cols = np.arange(c - spec.band // 2, c + spec.band // 2 + 1)
    frames = r.render(cols=cols)
    tr = r.truth()
    stack = timestack(frames)
    if new:
        stack = degrade_cheap_sensor(stack, rng)
    return {"stack": stack.astype(np.float16), "camera": np.array([getattr(cam, k) for k in CAM_KEYS]),
            "hs_true": tr.hs_lineup_m, "period_true": T, "hs_offshore": hs, "n_waves": tr.n_waves}


def degrade_cheap_sensor(stack: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A different camera: half vertical resolution, non-linear (gamma) response, auto-exposure
    flicker over time and heavier noise."""
    s = stack[::2].repeat(2, axis=0)[: stack.shape[0]]
    s = np.clip(s, 0, 1) ** rng.uniform(0.45, 0.65)
    t = np.arange(s.shape[1])
    s = s * (1 + 0.12 * np.sin(2 * np.pi * t / rng.uniform(20, 60) + rng.uniform(0, 6)))[None, :]
    return np.clip(s + rng.normal(0, 0.05, s.shape), 0, 1)


def generate(n: int, seed0: int = 0, workers: int = 2, specs: list[ClipSpec] | None = None,
             **kw) -> dict[str, np.ndarray]:
    specs = specs or [ClipSpec(seed=seed0 + i, **kw) for i in range(n)]
    with ProcessPoolExecutor(workers) as ex:
        clips = list(ex.map(make_clip, specs, chunksize=8))
    return {k: np.stack([c[k] for c in clips]) for k in clips[0]}


def save(ds: dict, path: Path | str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **ds)


def load(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def camera_from_row(row: np.ndarray, rows: int = 192, width: int = 192) -> Camera:
    return Camera(**dict(zip(CAM_KEYS, map(float, row))), rows=rows, width=width)
