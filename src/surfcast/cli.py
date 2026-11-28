"""Command-line interface:  `surfcast <command> --help`."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import MODELS_DIR, REPORTS_DIR, Config

log = logging.getLogger("surfcast")


def _cfg(a):
    return Config.from_yaml(a.config)


def cmd_train(a):
    from .experiment import run
    r = run(_cfg(a), Path(a.out), include_mlp=not a.no_mlp)
    rows = [(k, v["mae_ft"], v["within_1ft_pct"], v["skill_vs_generic_physics"]) for k, v in r["models"].items()]
    print(f"\n{'model':18s} {'MAE ft':>7s} {'<=1ft %':>8s} {'skill':>6s}")
    for k, m, w, s in rows:
        print(f"{k:18s} {m:7.3f} {w:8.1f} {s:6.2f}")
    print(f"observer noise floor: {r['observer_noise_floor_mae_ft']:.2f} ft | "
          f"trees selected: {r['gbt_n_trees_selected']}")


def cmd_forecast(a):
    from .data import load_bathymetry
    from .experiment import predict_for_conditions
    from .models import Model
    from .spots import SpotExtractor
    cfg = _cfg(a)
    spots = SpotExtractor(load_bathymetry()).extract_all(cfg.spots)
    m = Model.load(a.model)
    out = predict_for_conditions(m, spots, a.hs, a.period, a.dir, a.wind, a.wind_dir)
    print(out.round(2).to_string(index=False))


def cmd_physics(a):
    import numpy as np

    from . import physics
    from .config import M_TO_FT
    from .data import load_bathymetry
    from .dataset import relative_angle
    from .spots import SpotExtractor
    cfg = _cfg(a)
    for s in SpotExtractor(load_bathymetry()).extract_all(cfg.spots):
        th = relative_angle(a.dir, s.bearing_deg)
        hb = physics.surf_height(np.array([a.hs]), np.array([a.period]), np.array([th]), s.profile_h_m,
                                 s.curvature, cfg.breaker_index, cfg.lineup_depth_m)[0]
        print(f"{s.name:14s} angle {th:6.1f}°  surf {hb:4.2f} m  ({hb * M_TO_FT:4.1f} ft)")


def cmd_vision_train(a):
    from .vision.experiment import camera_scored_forecast, run
    res, cnn = run(Path(a.out), epochs=a.epochs, quick=a.quick, reuse_cnn=a.reuse_cnn)
    print(json.dumps({k: res[k] for k in ("classical", "cnn", "fine_tune")}, indent=2, default=float))
    if not a.quick and (MODELS_DIR / "gbt.joblib").exists():
        out, _ = camera_scored_forecast(cnn, Path(a.out))
        print(json.dumps(out, indent=2, default=float))


def cmd_vision_demo_video(a):
    import numpy as np

    from .data import load_bathymetry
    from .spots import SpotExtractor
    from .vision.render import Lighting, Scene, SurfCamRenderer, auto_camera, profile_from_spot
    from .vision.stream import StationConfig, write_synthetic_video
    cfg = _cfg(a)
    sp = SpotExtractor(load_bathymetry()).extract(a.spot, cfg.spots[a.spot])
    x, h = profile_from_spot(sp)
    rng = np.random.default_rng(a.seed)
    cam = auto_camera(x, h, a.hs, a.period, rng)
    r = SurfCamRenderer(Scene(a.hs, a.period, x, h, cam, Lighting.random(rng), fps=a.fps,
                              n_frames=int(a.seconds * a.fps), seed=a.seed))
    write_synthetic_video(a.out, r, a.fps)
    station = StationConfig(spot=a.spot, camera=cam, fps=a.fps)
    station.to_yaml(Path(a.out).with_suffix(".station.yaml"))
    t = r.truth()
    print(f"wrote {a.out} ({int(a.seconds * a.fps)} frames) + station file; true surf height {t.hs_lineup_m:.2f} m "
          f"({t.hs_lineup_m * 3.281:.1f} ft), period {a.period} s")


def cmd_vision_run(a):
    from .vision.stream import StationConfig, run
    station = StationConfig.from_yaml(a.station)
    cnn = None
    if a.cnn:
        from .vision.cnn import CNNEstimator
        cnn = CNNEstimator.load(a.cnn)
        station.calib = station.calib or tuple(cnn.meta.get("classical_calibration", ())) or None
    obs = run(a.source, station, out_csv=a.csv, cnn=cnn, annotate_to=a.annotate, max_seconds=a.max_seconds)
    if a.figure and obs:
        import numpy as np

        from .vision.stream import FrameSource
        from .vision.timestack import timestack
        from .vision.viz import demo_panel
        frames = [f for _, f in FrameSource(a.source, station.fps, station.resize)]
        n = int(round(station.window_s * station.fps))
        stack = timestack(np.stack(frames[-n:]), station.transect_col, station.band)
        demo_panel(frames[-1], stack, obs, station, a.figure, station.fps, a.truth_ft)
        print(f"figure -> {a.figure}")


def cmd_vision_calibrate(a):
    import pandas as pd

    from .vision.camera import calibrate
    from .vision.stream import StationConfig
    g = pd.read_csv(a.gcps)  # columns: row, range_m[, z_m]
    cam = calibrate(g["row"], g["range_m"], g.get("z_m"), width=a.width, rows=a.rows, height_m=a.height)
    StationConfig(spot=a.spot, camera=cam).to_yaml(a.out)
    print(f"camera: height {cam.height_m:.1f} m, pitch {cam.pitch_deg:.2f}°, focal {cam.focal_px:.0f} px -> {a.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="surfcast", description=__doc__)
    p.add_argument("--config", default=None, help="YAML overrides for surfcast.config.Config")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("train", help="build dataset, train + evaluate all forecast models, write report/figures")
    s.add_argument("--out", default=str(REPORTS_DIR))
    s.add_argument("--no-mlp", action="store_true")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("forecast", help="forecast every spot for given offshore conditions")
    for k in ("--hs", "--period", "--dir"):
        s.add_argument(k, type=float, required=True)
    s.add_argument("--wind", type=float, default=0.0)
    s.add_argument("--wind-dir", type=float, default=0.0)
    s.add_argument("--model", default=str(MODELS_DIR / "gbt.joblib"))
    s.set_defaults(fn=cmd_forecast)

    s = sub.add_parser("physics", help="physics-only surf height at every spot")
    for k in ("--hs", "--period", "--dir"):
        s.add_argument(k, type=float, required=True)
    s.set_defaults(fn=cmd_physics)

    v = sub.add_parser("vision", help="computer-vision tools").add_subparsers(dest="vcmd", required=True)
    s = v.add_parser("train", help="render synthetic clips, calibrate classical estimator, train + fine-tune CNN")
    s.add_argument("--out", default=str(REPORTS_DIR))
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--quick", action="store_true", help="tiny run for smoke tests")
    s.add_argument("--reuse-cnn", action="store_true", help="evaluate the saved CNN instead of retraining")
    s.set_defaults(fn=cmd_vision_train)

    s = v.add_parser("demo-video", help="render a synthetic surf-cam mp4 + its station.yaml")
    s.add_argument("--out", default="demo_surfcam.mp4")
    s.add_argument("--spot", default="Bouznika")
    s.add_argument("--hs", type=float, default=1.8)
    s.add_argument("--period", type=float, default=11.0)
    s.add_argument("--seconds", type=float, default=120)
    s.add_argument("--fps", type=float, default=3.0)
    s.add_argument("--seed", type=int, default=1)
    s.set_defaults(fn=cmd_vision_demo_video)

    s = v.add_parser("run", help="run the surf monitor on a webcam index, video file or RTSP/HTTP stream")
    s.add_argument("--source", required=True, help="0 (webcam), path/to/video.mp4, rtsp://...")
    s.add_argument("--station", required=True, help="station YAML (camera calibration, spot, transect)")
    s.add_argument("--cnn", default=None, help="path to models/vision_cnn.pt")
    s.add_argument("--csv", default="surf_observations.csv")
    s.add_argument("--annotate", default=None, help="write an annotated mp4")
    s.add_argument("--max-seconds", type=float, default=None)
    s.add_argument("--figure", default=None, help="save a PNG panel (frame, timestack, estimates)")
    s.add_argument("--truth-ft", type=float, default=None, help="known true height, drawn on the panel")
    s.set_defaults(fn=cmd_vision_run)

    s = v.add_parser("calibrate", help="fit camera height/pitch/focal from ground control points")
    s.add_argument("--gcps", required=True, help="CSV with columns row, range_m[, z_m]")
    s.add_argument("--spot", default="Bouznika")
    s.add_argument("--rows", type=int, default=192)
    s.add_argument("--width", type=int, default=192)
    s.add_argument("--height", type=float, default=None, help="surveyed camera height (m), if known")
    s.add_argument("--out", default="station.yaml")
    s.set_defaults(fn=cmd_vision_calibrate)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(message)s")
    a.fn(a)


if __name__ == "__main__":
    main()
