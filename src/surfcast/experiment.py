"""End-to-end forecasting experiment: build data, train all models, evaluate, save report + figures."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import viz
from .config import MODELS_DIR, REPORTS_DIR, Config
from .data import load_bathymetry, load_offshore
from .dataset import build_dataset, sample_weights
from .evaluation import TimeBlockSplit, leave_one_group_out, metrics, observer_noise_floor, skill
from .models import GBTModel, GenericPhysics, Model, default_models
from .spots import SpotExtractor, spots_table

log = logging.getLogger(__name__)


def prepare(cfg: Config):
    bathy = load_bathymetry()
    spots = SpotExtractor(bathy).extract_all(cfg.spots, cfg.profile_max_depth_m)
    df = build_dataset(load_offshore(), spots, cfg)
    return bathy, spots, df


def run(cfg: Config, out_dir: Path = REPORTS_DIR, include_mlp: bool = True, make_figures: bool = True) -> dict:
    t0 = time.time()
    bathy, spots, df = prepare(cfg)
    y, w = df["report_ft"].to_numpy(), sample_weights(df)
    split = TimeBlockSplit(cfg.block_days, cfg.test_every, cfg.embargo_days)
    tr, te = split.split(df["time"])
    log.info("rows: train=%d test=%d (embargo dropped %d)", len(tr), len(te), len(df) - len(tr) - len(te))

    results, preds = {}, {}
    for m in default_models(cfg.gbt, include_mlp):
        t = time.time()
        m.fit(df.iloc[tr], y[tr], w[tr])
        p = m.predict(df.iloc[te])
        preds[m.name] = p
        results[m.name] = {**metrics(y[te], p), "vs_hidden_truth": metrics(df["truth_ft"].iloc[te], p),
                           "fit_seconds": round(time.time() - t, 2)}
        log.info("%-16s MAE %.3f ft", m.name, results[m.name]["mae_ft"])
        if isinstance(m, GBTModel):
            gbt = m
            m.save(MODELS_DIR / "gbt.joblib")

    ref = results[GenericPhysics.name]["mae_ft"]
    for r in results.values():
        r["skill_vs_generic_physics"] = skill(r["mae_ft"], ref)

    # forecasting a spot with no reports at all
    loso = []
    for name, a, b in leave_one_group_out(df["spot"]):
        g = GBTModel(params=dict(cfg.gbt)).fit(df.iloc[a], y[a], w[a])
        loso.append({"spot": name, "generic_physics": metrics(y[b], GenericPhysics().predict(df.iloc[b]))["mae_ft"],
                     "gbt_unseen_spot": metrics(y[b], g.predict(df.iloc[b]))["mae_ft"]})

    importance = gbt.feature_importance(df.iloc[te], y[te])
    report = {
        "data": {"rows": len(df), "spots": len(spots), "train_rows": int(len(tr)), "test_rows": int(len(te)),
                 "period": [str(df.time.min()), str(df.time.max())]},
        "observer_noise_floor_mae_ft": observer_noise_floor(df.iloc[te]),
        "gbt_n_trees_selected": gbt.n_trees_,
        "models": results,
        "leave_one_spot_out": loso,
        "permutation_importance_ft": importance.round(4).to_dict(),
        "spots": spots_table(spots).round(4).to_dict("records"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(report, indent=2, default=float))

    if make_figures:
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        test = df.iloc[te].assign(pred=preds[gbt.name])
        viz.bathymetry_map(bathy, spots, cfg, fig_dir / "bathymetry_map.png")
        viz.depth_profiles(spots, fig_dir / "depth_profiles.png")
        viz.model_comparison(results, report["observer_noise_floor_mae_ft"], fig_dir / "model_comparison.png")
        viz.pred_vs_obs(test, preds, fig_dir / "pred_vs_obs.png")
        viz.spot_timeseries(test, "Bouznika", fig_dir / "bouznika_timeseries.png")
        viz.unseen_spots(pd.DataFrame(loso), fig_dir / "unseen_spots.png")
        viz.feature_importance(importance, fig_dir / "feature_importance.png")
        viz.trees_curve(gbt, fig_dir / "n_trees_validation.png")
    return report


def predict_for_conditions(model: Model, spots, hs_m, period_s, wave_dir_deg, wind_ms=0.0, wind_dir_deg=0.0):
    """Forecast every spot for one set of offshore conditions (used by the CLI)."""
    from .dataset import relative_angle
    rows = []
    for s in spots:
        th = float(relative_angle(wave_dir_deg, s.bearing_deg))
        rows.append({"spot": s.name, "hs_m": hs_m, "period_s": period_s, "swell_angle_deg": th, "wind_ms": wind_ms,
                     "onshore_wind_ms": wind_ms * np.cos(np.deg2rad(wind_dir_deg - s.bearing_deg)), **s.features()})
    X = pd.DataFrame(rows)
    X["forecast_ft"] = model.predict(X)
    return X[["spot", "swell_angle_deg", "forecast_ft"]]
