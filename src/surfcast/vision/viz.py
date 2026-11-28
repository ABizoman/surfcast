"""Figures for the computer-vision part."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config import M_TO_FT  # noqa: E402
from ..viz import C, _save  # noqa: E402
from .synth import camera_from_row  # noqa: E402


def example_frames(path, seeds=(3, 11, 42)):
    from ..data import load_bathymetry
    from ..spots import SpotExtractor
    from .render import Lighting, Scene, SurfCamRenderer, auto_camera, profile_from_spot
    sp = SpotExtractor(load_bathymetry()).extract("Bouznika", 33.795)
    x, h = profile_from_spot(sp)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (hs, T), sd in zip(axs, [(0.7, 8), (1.6, 11), (3.0, 13)], seeds):
        rng = np.random.default_rng(sd)
        cam = auto_camera(x, h, hs, T, rng)
        r = SurfCamRenderer(Scene(hs, T, x, h, cam, Lighting.random(rng), n_frames=30, seed=sd))
        f = r.render(frames=np.array([18]))[0]
        ax.imshow(f)
        ax.axvline(cam.width // 2, color="r", lw=0.8)
        ax.set_title(f"offshore Hs {hs} m, T {T} s → surf {r.truth().hs_lineup_m * M_TO_FT:.1f} ft", fontsize=10)
        ax.axis("off")
    fig.suptitle("Synthetic surf-cam frames (Bouznika depth profile); red = timestack transect", fontsize=11)
    _save(fig, path)


def timestacks(ds, path, n=4):
    idx = np.argsort(ds["hs_true"])[np.linspace(0, len(ds["hs_true"]) - 1, n).astype(int)]
    fig, axs = plt.subplots(1, n, figsize=(4 * n, 4))
    for ax, i in zip(axs, idx):
        cam = camera_from_row(ds["camera"][i])
        ax.imshow(ds["stack"][i].astype(float), cmap="gray", aspect="auto",
                  extent=[0, ds["stack"].shape[2] / 3, ds["stack"].shape[1], 0])
        ax.axhline(cam.horizon_row(), color="y", lw=0.8)
        ax.set(title=f"surf {ds['hs_true'][i]:.2f} m, T {ds['period_true'][i]:.1f} s", xlabel="time (s)")
    axs[0].set_ylabel("image row (offshore ↑)")
    fig.suptitle("Timestacks: each diagonal streak is a wave; white = whitewater", fontsize=11)
    _save(fig, path)


def accuracy(truth, classical, cnn, path):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    lim = max(truth.max(), 4) * 1.05
    for ax, p, name, c in [(axs[0], classical, "Classical photogrammetry", C["generic_physics"]),
                           (axs[1], cnn, "CNN (PyTorch)", C["gbt"])]:
        ax.scatter(truth, p, s=8, alpha=0.5, color=c)
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="True surf height (m)",
               title=f"{name}: MAE {np.mean(np.abs(p - truth)):.2f} m")
    axs[0].set_ylabel("Estimated from video (m)")
    _save(fig, path)


def training_curve(hist, path):
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(ep, [h["val_mae_hs_m"] for h in hist], color=C["gbt"], label="validation MAE (m)")
    ax2 = ax.twinx()
    ax2.plot(ep, [h["train_loss"] for h in hist], color=C["rule_of_thumb"], label="train loss")
    ax.set(xlabel="epoch", ylabel="val MAE Hs (m)", title="CNN training")
    ax2.set_ylabel("train loss")
    _save(fig, path)


def fine_tune_bars(ft, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    n = ft["labelled_clips"]
    vals = [ft["pretrained_only"]["mae_m"], ft["from_scratch"]["mae_m"], ft["fine_tuned_head_only"]["mae_m"],
            ft["fine_tuned_full"]["mae_m"]]
    labels = ["Pre-trained,\nno adaptation", f"Trained from\nscratch ({n} clips)", f"Fine-tuned head\n({n} clips)",
              f"Fine-tuned all\nlayers ({n} clips)"]
    b = ax.bar(labels, vals, color=[C["rule_of_thumb"], C["generic_physics"], C["linear"], C["gbt"]])
    for bb, v in zip(b, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.2f} m", ha="center")
    ax.set(ylabel="MAE (m)", title="Unseen camera type (cheap sensor, high & hazy)")
    _save(fig, path)


def demo_panel(frame_rgb, stack, observations, station, path, fps, truth_ft=None):
    """Annotated frame + the timestack window behind the latest estimate + the estimate series."""
    fig = plt.figure(figsize=(13, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.5, 1.3])
    ax0, ax1, ax2 = (fig.add_subplot(g) for g in gs)
    ax0.imshow(frame_rgb)
    c = station.transect_col if station.transect_col is not None else frame_rgb.shape[1] // 2
    ax0.axvline(c, color="r", lw=1)
    ax0.set_title("camera frame + transect", fontsize=10)
    ax0.axis("off")
    ax1.imshow(stack, cmap="gray", aspect="auto", extent=[0, stack.shape[1] / fps, stack.shape[0], 0])
    ax1.set(title="timestack (last window)", xlabel="seconds", ylabel="image row")
    t = np.arange(len(observations)) * station.hop_s / 60
    ax2.plot(t, [o.hs_ft for o in observations], "o-", color=C["gbt"], label="CNN estimate")
    ax2.plot(t, [o.hs_classical_m * M_TO_FT for o in observations], "s--", color=C["generic_physics"],
             label="classical estimate")
    if truth_ft:
        ax2.axhline(truth_ft, color="k", ls=":", lw=1.2, label=f"true ({truth_ft:.1f} ft)")
    ax2.set(title="surf height from video", xlabel="minutes", ylabel="ft", ylim=(0, None))
    ax2.legend(frameon=False, fontsize=9)
    _save(fig, path)


def camera_vs_forecast(test, path, spot):
    t = test.sort_values("time")
    t = t[t["time"] < t["time"].min() + np.timedelta64(40, "D")]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t["time"], t["report_ft"], "o", ms=3, color=C["noise"], label="Human reports (simulated)")
    ax.plot(t["time"], t["camera_ft"], "s", ms=3, color=C["mlp"], label="Camera (CNN on rendered video)")
    ax.plot(t["time"], t["pred"], color=C["gbt"], lw=2, label="GBT forecast")
    ax.set(ylabel="ft", title=f"{spot}: scoring the forecast with camera-derived labels")
    ax.legend(frameon=False, fontsize=9, ncol=3)
    fig.autofmt_xdate()
    _save(fig, path)
