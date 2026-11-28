"""Figures for the README / reports."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import M_TO_FT  # noqa: E402

C = {"gbt": "#2a6f97", "mlp": "#6a4c93", "linear": "#8ab17d", "generic_physics": "#e07a5f",
     "rule_of_thumb": "#b0b0b0", "noise": "#81b29a", "accent": "#c0392b"}
LABELS = {"rule_of_thumb": "Rule of thumb\n(1.2 × Hs)", "generic_physics": "Generic physics\n(no bathymetry)",
          "linear": "Linear\n(ridge)", "gbt": "Gradient-boosted\ntrees", "mlp": "MLP\n(PyTorch)"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def bathymetry_map(bathy, spots, cfg, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    d = bathy.depth
    cf = ax.contourf(bathy.lons, bathy.lats, np.ma.masked_where(d <= 0, d),
                     levels=[0, 5, 10, 20, 30, 50, 75, 100, 125], cmap="Blues")
    ax.contourf(bathy.lons, bathy.lats, np.ma.masked_where(d > 0, d), levels=[-500, 0], colors=["#e9dfc7"])
    cs = ax.contour(bathy.lons, bathy.lats, d, levels=[10, 20, 50], colors="k", linewidths=0.6, alpha=0.6)
    ax.clabel(cs, fmt="%d m", fontsize=8)
    ky, kx = bathy.km_per_deg
    for s in spots:
        ux, uy = np.sin(np.deg2rad(s.bearing_deg)), np.cos(np.deg2rad(s.bearing_deg))
        ax.plot([s.lon, s.lon + 6 * ux / kx], [s.lat, s.lat + 6 * uy / ky], color=C["accent"], lw=1)
        big = s.name in ("Bouznika", "Oued Cherrat")
        ax.plot(s.lon, s.lat, "o", color=C["accent"], ms=8 if big else 5)
        ax.annotate(s.name, (s.lon, s.lat), xytext=(6, -10), textcoords="offset points",
                    fontsize=10 if big else 8, fontweight="bold" if big else None)
    lat, lon = cfg.offshore_point
    ax.plot(lon, lat, "*", color="#f1c40f", ms=16, mec="k")
    ax.annotate("offshore input", (lon, lat), xytext=(8, 4), textcoords="offset points", fontsize=9)
    plt.colorbar(cf, ax=ax, label="Water depth (m)")
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(bathy.lats))))
    ax.set_title("Bouznika – Oued Cherrat bathymetry (GEBCO 2024 via EMODnet)\nred: shore-normal profiles", fontsize=11)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    _save(fig, path)


def depth_profiles(spots, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    for s in spots:
        big = s.name in ("Bouznika", "Oued Cherrat")
        ax.plot(s.profile_s_km, -s.profile_h_m, lw=2.2 if big else 1, alpha=1 if big else 0.6, label=s.name)
    ax.set_xlim(0, 12)
    ax.set_xlabel("Distance offshore (km)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Cross-shore depth profiles")
    ax.legend(fontsize=8, ncol=2, frameon=False)
    _save(fig, path)


def model_comparison(results: dict, noise_floor: float, path):
    names = list(results)
    vals = [results[n]["mae_ft"] for n in names] + [noise_floor]
    labels = [LABELS.get(n, n) for n in names] + ["Observer\ndisagreement"]
    colors = [C.get(n, "#999") for n in names] + [C["noise"]]
    fig, ax = plt.subplots(figsize=(1.45 * len(vals) + 1.5, 4.2))
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center")
    ax.set_ylabel("MAE vs reports (ft)")
    ax.set_title("Held-out test error (time-blocked split with embargo)")
    _save(fig, path)


def pred_vs_obs(test: pd.DataFrame, preds: dict, path, models=("generic_physics", "gbt")):
    models = [m for m in models if m in preds]
    fig, axs = plt.subplots(1, len(models), figsize=(5 * len(models), 4.4), sharex=True, sharey=True)
    lim = np.percentile(test["report_ft"], 99.5)
    for ax, m in zip(np.atleast_1d(axs), models):
        p = preds[m]
        ax.scatter(test["report_ft"], p, s=7, alpha=0.4, color=C.get(m))
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Observed (report consensus, ft)",
               title=f"{LABELS.get(m, m).replace(chr(10), ' ')}  MAE {np.mean(np.abs(p - test['report_ft'])):.2f}")
    np.atleast_1d(axs)[0].set_ylabel("Predicted (ft)")
    _save(fig, path)


def spot_timeseries(test: pd.DataFrame, spot: str, path, days=40):
    s = test[test["spot"] == spot].sort_values("time")
    s = s[s["time"] < s["time"].min() + pd.Timedelta(days=days)]
    obs = s[[c for c in s.columns if c.startswith("obs")]]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(s["time"], s["hs_m"] * M_TO_FT, color=C["rule_of_thumb"], label="Offshore Hs (ft)")
    ax.fill_between(s["time"], obs.min(axis=1), obs.max(axis=1), color=C["noise"], alpha=0.35, label="Observer range")
    ax.plot(s["time"], s["report_ft"], "o", ms=3, color=C["noise"], label="Report consensus")
    ax.plot(s["time"], s["pred"], color=C["gbt"], lw=2, label="GBT forecast")
    ax.set_ylabel("ft")
    ax.set_title(f"{spot}: held-out test windows")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.autofmt_xdate()
    _save(fig, path)


def unseen_spots(loso: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(9.5, 4))
    x, w = np.arange(len(loso)), 0.38
    ax.bar(x - w / 2, loso["generic_physics"], w, color=C["generic_physics"], label="Generic physics")
    ax.bar(x + w / 2, loso["gbt_unseen_spot"], w, color=C["gbt"], label="GBT, spot never seen in training")
    ax.set_xticks(x)
    ax.set_xticklabels(loso["spot"], rotation=20)
    ax.set_ylabel("MAE (ft)")
    ax.set_title("Leave-one-spot-out")
    ax.legend(frameon=False)
    _save(fig, path)


def feature_importance(imp: pd.Series, path):
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=C["gbt"])
    ax.set_xlabel("MAE increase when shuffled (ft)")
    ax.set_title("Permutation feature importance (GBT)")
    _save(fig, path)


def trees_curve(gbt, path):
    if not gbt.curve_:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.arange(1, len(gbt.curve_) + 1), gbt.curve_, color=C["gbt"])
    ax.axvline(gbt.n_trees_, color=C["accent"], ls="--", lw=1)
    ax.text(gbt.n_trees_, 2.2 * min(gbt.curve_), f"  selected: {gbt.n_trees_} trees", color=C["accent"])
    ax.set(xlabel="Number of trees", ylabel="Inner-validation MAE (ft)", title="Choosing the number of trees",
           ylim=(0, min(max(gbt.curve_), 3 * min(gbt.curve_))))
    _save(fig, path)
