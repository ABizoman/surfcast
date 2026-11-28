"""Live pipeline: webcam / video file / RTSP stream -> quality gates -> timestack -> estimators -> labels.

    source -> FrameSource (resample to target fps)
           -> QualityGate (too dark, blurred, camera moved)
           -> rolling buffer of the transect band
           -> every `hop_s`: classical estimate (+ CNN) -> SurfObservation -> CSV
           -> optional annotated video

Observations are written with a confidence score so they can be used directly as weighted labels
for the forecast model (see `surfcast.vision.labels`).
"""
from __future__ import annotations

import csv
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..config import M_TO_FT
from .camera import Camera
from .estimate import estimate_clip
from .timestack import to_gray


# ----------------------------------------------------------------------------------------------
@dataclass
class StationConfig:
    """Everything needed to turn one fixed camera into a surf sensor (stored as YAML per camera)."""
    spot: str = "Bouznika"
    camera: Camera = field(default_factory=Camera)
    transect_col: int | None = None        # image column of the cross-shore transect (default: centre)
    band: int = 5
    fps: float = 3.0
    window_s: float = 53.0                 # clip length per estimate (~5 waves)
    hop_s: float = 30.0
    resize: tuple[int, int] | None = None  # (width, rows) the calibration refers to
    calib: tuple[float, float, float] | None = None   # classical estimator calibration

    @classmethod
    def from_yaml(cls, path):
        d = yaml.safe_load(Path(path).read_text())
        cam = Camera(**d.pop("camera"))
        for k in ("resize", "calib"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(camera=cam, **d)

    def to_yaml(self, path):
        d = asdict(self)
        Path(path).write_text(yaml.safe_dump(d, sort_keys=False))


@dataclass
class SurfObservation:
    time: str
    spot: str
    hs_m: float
    hs_ft: float
    period_s: float
    n_waves: int
    method: str
    confidence: float
    hs_classical_m: float
    hs_cnn_m: float | None
    flags: str


# ----------------------------------------------------------------------------------------------
class FrameSource:
    """Iterate (timestamp, RGB uint8 frame) from a webcam index, a video path or an RTSP/HTTP URL,
    resampled to `fps`."""

    def __init__(self, source, fps: float = 3.0, resize: tuple[int, int] | None = None, start: datetime | None = None):
        self.src = int(source) if isinstance(source, str) and source.isdigit() else source
        self.fps, self.resize = fps, resize
        self.start = start or datetime.now(timezone.utc)

    def __iter__(self) -> Iterator[tuple[datetime, np.ndarray]]:
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video source {self.src!r}")
        live = isinstance(self.src, int) or str(self.src).startswith(("rtsp://", "http://", "https://"))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or self.fps
        step = max(src_fps / self.fps, 1.0)
        i, next_i, last = 0, 0.0, 0.0
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if live:                                    # wall-clock sampling for live streams
                    now = time.time()
                    if now - last < 1.0 / self.fps:
                        continue
                    last, ts = now, datetime.now(timezone.utc)
                else:                                       # frame-index sampling for files
                    if i < next_i:
                        i += 1
                        continue
                    next_i += step
                    ts = self.start + timedelta(seconds=i / src_fps)
                    i += 1
                if self.resize:
                    bgr = cv2.resize(bgr, self.resize, interpolation=cv2.INTER_AREA)
                yield ts, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()


class QualityGate:
    """Cheap per-frame checks before a frame is trusted.

    Camera movement is detected on a slow running-average image (waves average out, static
    structure such as the horizon, a jetty or the beach remains) compared with a reference average.
    """

    def __init__(self, min_brightness=0.12, min_sharpness=15.0, max_shift_px=3.0, alpha=0.05, warmup=60):
        self.min_b, self.min_s, self.max_shift = min_brightness, min_sharpness, max_shift_px
        self.alpha, self.warmup = alpha, warmup
        self.ema = None
        self.ref = None
        self.n = 0
        self.moved = False
        self._cand, self._hits = None, 0

    def check(self, rgb: np.ndarray) -> list[str]:
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        flags = []
        if g.mean() / 255.0 < self.min_b:
            flags.append("dark")
        if cv2.Laplacian(g, cv2.CV_32F).var() < self.min_s:
            flags.append("blurred")
        self.n += 1
        self.ema = g if self.ema is None else (1 - self.alpha) * self.ema + self.alpha * g
        if self.n == self.warmup:
            self.ref = self.ema.copy()
        elif self.ref is not None and self.n % 10 == 0 and not self.moved:
            (dx, dy), resp = cv2.phaseCorrelate(self.ref, self.ema)
            cand = np.array([dx, dy])
            if resp > 0.1 and np.hypot(dx, dy) > self.max_shift and (
                    self._cand is None or np.hypot(*(cand - self._cand)) < 2.0):
                self._hits += 1                     # the same shift seen again
            else:
                self._hits = 0
            self._cand = cand if self._hits else None
            # sticky after 3 consistent checks: a moved camera needs re-calibration before it is trusted
            self.moved = self._hits >= 3
        if self.moved:
            flags.append("camera_moved")
        return flags

    def reset(self):
        """Call after re-calibrating the camera."""
        self.ema = self.ref = self._cand = None
        self.n, self.moved, self._hits = 0, False, 0


class SurfMonitor:
    def __init__(self, station: StationConfig, cnn=None, out_csv: Path | str | None = None):
        self.st, self.cnn = station, cnn
        self.n_window = int(round(station.window_s * station.fps))
        self.n_hop = int(round(station.hop_s * station.fps))
        self.buf: deque = deque(maxlen=self.n_window)
        self.flags: deque = deque(maxlen=self.n_window)
        self.gate = QualityGate()
        self.out_csv = Path(out_csv) if out_csv else None
        self.since_last = 0
        self.observations: list[SurfObservation] = []

    def _band(self, rgb):
        c = self.st.transect_col if self.st.transect_col is not None else rgb.shape[1] // 2
        lo = max(c - self.st.band // 2, 0)
        return to_gray(rgb[None, :, lo:lo + self.st.band])[0].mean(axis=1)   # (rows,)

    def push(self, ts: datetime, rgb: np.ndarray) -> SurfObservation | None:
        self.buf.append(self._band(rgb))
        self.flags.append(self.gate.check(rgb))
        self.since_last += 1
        if len(self.buf) < self.n_window or self.since_last < self.n_hop:
            return None
        self.since_last = 0
        return self._estimate(ts)

    def _estimate(self, ts) -> SurfObservation:
        stack = np.stack(self.buf, axis=1)                                         # (rows, T)
        cam = self.st.camera
        ce = estimate_clip(stack, cam, self.st.fps, calib=self.st.calib)
        flag_counts = {}
        for fl in self.flags:
            for f in fl:
                flag_counts[f] = flag_counts.get(f, 0) + 1
        bad = sum(flag_counts.values()) / max(len(self.flags), 1)
        hs_cnn = period_cnn = None
        hs, period, method = ce.hs_m, ce.period_s, "classical"
        conf = ce.quality
        if self.cnn is not None:
            cam_row = np.array([[cam.height_m, cam.pitch_deg, cam.focal_px, cam.setback_m]])
            n_t = self.cnn.meta.get("n_frames", stack.shape[1])
            if stack.shape[1] >= n_t:
                s = stack[:, -n_t:]
            else:
                s = np.pad(stack, ((0, 0), (n_t - stack.shape[1], 0)), mode="edge")
            p_hs, p_t = self.cnn.predict(s[None], cam_row)
            hs_cnn, period_cnn = float(p_hs[0]), float(p_t[0])
            hs, period, method = hs_cnn, period_cnn, "cnn"
            agree = 1.0 - min(abs(hs_cnn - ce.hs_m) / max(hs_cnn, 0.3), 1.0)
            conf = 0.5 + 0.5 * agree
        conf *= max(0.0, 1.0 - bad)
        obs = SurfObservation(ts.isoformat(), self.st.spot, round(hs, 3), round(hs * M_TO_FT, 2), round(period, 2),
                              ce.n_waves, method, round(conf, 3), round(ce.hs_m, 3),
                              None if hs_cnn is None else round(hs_cnn, 3), ";".join(sorted(flag_counts)))
        self.observations.append(obs)
        if self.out_csv:
            new = not self.out_csv.exists()
            self.out_csv.parent.mkdir(parents=True, exist_ok=True)
            with self.out_csv.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(asdict(obs)))
                if new:
                    w.writeheader()
                w.writerow(asdict(obs))
        return obs


def annotate(rgb: np.ndarray, station: StationConfig, obs: SurfObservation | None) -> np.ndarray:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    scale = max(1, 480 // img.shape[0])
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    c = (station.transect_col if station.transect_col is not None else rgb.shape[1] // 2) * scale
    cv2.line(img, (c, 0), (c, img.shape[0]), (0, 0, 255), 1)
    hz = int(station.camera.horizon_row() * scale)
    if 0 < hz < img.shape[0]:
        cv2.line(img, (0, hz), (img.shape[1], hz), (0, 255, 255), 1)
    txt = "warming up..." if obs is None else (
        f"{obs.spot}: {obs.hs_ft:.1f} ft @ {obs.period_s:.0f}s ({obs.method}, conf {obs.confidence:.2f})")
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def run(source, station: StationConfig, out_csv=None, cnn=None, annotate_to=None, max_seconds=None, log=print):
    mon = SurfMonitor(station, cnn, out_csv)
    writer, last = None, None
    for k, (ts, rgb) in enumerate(FrameSource(source, station.fps, station.resize)):
        obs = mon.push(ts, rgb)
        if obs is not None:
            last = obs
            log(f"{obs.time}  {obs.spot}: {obs.hs_ft:.1f} ft ({obs.hs_m:.2f} m), T {obs.period_s:.1f}s, "
                f"{obs.method}, confidence {obs.confidence:.2f} {obs.flags}")
        if annotate_to:
            frame = annotate(rgb, station, last)
            if writer is None:
                writer = cv2.VideoWriter(str(annotate_to), cv2.VideoWriter_fourcc(*"mp4v"), station.fps,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        if max_seconds and k / station.fps >= max_seconds:
            break
    if writer:
        writer.release()
    return mon.observations


def write_synthetic_video(path, renderer, fps: float, upscale: int = 1) -> None:
    """Render a full-frame synthetic surf-cam clip to an mp4 (demo input for `run`)."""
    frames = (renderer.render() * 255).astype(np.uint8)
    h, w = frames.shape[1:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * upscale, h * upscale))
    for f in frames:
        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        if upscale > 1:
            bgr = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_NEAREST)
        vw.write(bgr)
    vw.release()
