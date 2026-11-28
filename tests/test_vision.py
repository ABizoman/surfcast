import numpy as np
import pytest

from surfcast.data import load_bathymetry
from surfcast.spots import SpotExtractor
from surfcast.vision.camera import Camera, calibrate
from surfcast.vision.estimate import estimate_clip, estimate_period, frame_segments
from surfcast.vision.render import Lighting, Scene, SurfCamRenderer, auto_camera, profile_from_spot
from surfcast.vision.timestack import timestack


@pytest.fixture(scope="module")
def profile():
    sp = SpotExtractor(load_bathymetry()).extract("Bouznika", 33.795)
    return profile_from_spot(sp)


def test_camera_row_range_roundtrip():
    cam = Camera(height_m=20, pitch_deg=3, focal_px=900, rows=192)
    for r in [150.0, 400.0, 900.0]:
        v = cam.row_of(r)
        assert cam.range_of(v) == pytest.approx(r, rel=1e-6)
    assert cam.height_from_rows(cam.row_of(300, 2.0), cam.row_of(300, 0.0)) == pytest.approx(2.0, rel=0.02)


def test_calibration_recovers_camera_from_gcps():
    true = Camera(height_m=25, pitch_deg=4, focal_px=800, rows=192)
    ranges = np.array([120, 180, 260, 400, 700.0, 300.0])
    z = np.array([0, 0, 0, 0, 0, 8.0])                       # last GCP: top of a jetty light, 8 m
    rows = true.row_of(ranges, z) + np.random.default_rng(0).normal(0, 0.2, len(ranges))
    est = calibrate(rows, ranges, z, rows=192)
    assert est.height_m == pytest.approx(25, rel=0.1)
    assert est.pitch_deg == pytest.approx(4, abs=0.3)
    fixed = calibrate(rows[:5], ranges[:5], rows=192, height_m=25.0)   # surveyed height, sea-level GCPs
    assert fixed.focal_px == pytest.approx(800, rel=0.05)


def test_frame_segments():
    x = np.array([0, 3, 3, 0, 0, 0, 3, 0, 3, 3, 3, 0.0])
    assert frame_segments(x, thr=1, min_len=2, max_gap=1) == [(1, 2), (6, 10)]


def test_renderer_truth_and_frames(profile):
    x, h = profile
    cam = auto_camera(x, h, 1.5, 10, np.random.default_rng(0))
    r = SurfCamRenderer(Scene(1.5, 10, x, h, cam, Lighting(), n_frames=12, seed=0))
    f = r.render(cols=np.arange(90, 95))
    assert f.shape == (12, cam.rows, 5, 3) and 0 <= f.min() and f.max() <= 1
    t = r.truth()
    assert 0.5 < t.hs_lineup_m <= 0.78 * 4.5 + 1e-6 and t.n_waves >= 1


def test_bigger_waves_look_bigger_to_the_classical_estimator(profile):
    x, h = profile
    cam = auto_camera(x, h, 2.0, 10, np.random.default_rng(1))
    est = []
    for hs in (0.6, 2.5):
        r = SurfCamRenderer(Scene(hs, 10, x, h, cam, Lighting(noise=0.01), fps=3, n_frames=120, seed=2))
        stack = timestack(r.render(cols=np.arange(cam.width // 2 - 2, cam.width // 2 + 3)))
        est.append(estimate_clip(stack, cam, 3.0))
    assert est[1].hs_raw_m > est[0].hs_raw_m
    assert est[1].period_s == pytest.approx(10, abs=1.5)


def test_period_from_synthetic_signal():
    t = np.arange(200) / 3.0
    stack = 0.5 + 0.2 * np.sin(2 * np.pi * t / 9.0)[None, :] * np.ones((30, 1))
    assert estimate_period(stack, 3.0) == pytest.approx(9.0, abs=0.3)


def test_cnn_forward_shape():
    torch = pytest.importorskip("torch")
    from surfcast.vision.cnn import SurfNet
    out = SurfNet(8)(torch.zeros(3, 2, 192, 160))
    assert tuple(out.shape) == (3, 2)


def test_stream_pipeline_on_synthetic_video(tmp_path, profile):
    pytest.importorskip("cv2")
    from surfcast.vision.stream import StationConfig, run, write_synthetic_video
    x, h = profile
    cam = auto_camera(x, h, 1.5, 10, np.random.default_rng(3))
    r = SurfCamRenderer(Scene(1.5, 10, x, h, cam, Lighting(), fps=3, n_frames=200, seed=3))
    vid = tmp_path / "clip.mp4"
    write_synthetic_video(vid, r, 3.0)
    st = StationConfig(camera=cam, fps=3.0, window_s=40, hop_s=20)
    obs = run(str(vid), st, out_csv=tmp_path / "obs.csv", log=lambda *_: None)
    assert len(obs) >= 1 and (tmp_path / "obs.csv").exists()
    assert all(0 < o.hs_m < 6 for o in obs)


def test_quality_gate_flags_a_moved_camera(profile):
    pytest.importorskip("cv2")
    from surfcast.vision.stream import QualityGate
    x, h = profile
    cam = auto_camera(x, h, 1.5, 10, np.random.default_rng(4))
    frames = (SurfCamRenderer(Scene(1.5, 10, x, h, cam, Lighting(), fps=3, n_frames=230, seed=4)).render()
              * 255).astype(np.uint8)
    gate = QualityGate()
    still = [gate.check(f) for f in frames[:100]]
    assert not any("camera_moved" in f for f in still)
    moved = [gate.check(np.roll(f, 12, axis=0)) for f in frames[100:]]     # camera tilts by 12 px
    # needs ~3 consistent checks once the running average has settled on the new view
    assert "camera_moved" in moved[-1]
