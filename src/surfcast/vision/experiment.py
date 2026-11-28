"""Vision experiments:
  1. accuracy of the classical estimator vs the CNN on held-out synthetic clips (exact truth)
  2. fine-tuning the CNN to an unseen camera type with a handful of labelled clips
  3. using camera-derived labels to score the forecast model at Bouznika
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ..config import M_TO_FT, MODELS_DIR, REPORTS_DIR
from ..evaluation import metrics
from . import synth
from .cnn import CNNEstimator, make_inputs, save_history
from .estimate import estimate_clip, fit_calibration

log = logging.getLogger(__name__)
SYN = Path(__file__).resolve().parents[3] / "data" / "synthetic"


def classical(ds, calib=None, fps=3.0):
    out = [estimate_clip(ds["stack"][i], synth.camera_from_row(ds["camera"][i]), fps, calib=calib)
           for i in range(len(ds["hs_true"]))]
    raw = np.array([e.hs_raw_m for e in out])
    geom = ds["camera"][:, 0] / np.array([e.break_range_m for e in out])
    return raw, geom, np.array([e.hs_m for e in out]), np.array([e.period_s for e in out])


def ensure_data(name, n, seed0, **kw):
    path = SYN / f"{name}.npz"
    if not path.exists():
        log.info("rendering %d synthetic clips -> %s", n, path)
        synth.save(synth.generate(n, seed0=seed0, **kw), path)
    return synth.load(path)


def run(out_dir: Path = REPORTS_DIR, epochs: int = 30, n_train: int = 2400, quick: bool = False,
        reuse_cnn: bool = False):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    if quick:
        n_train, epochs = 300, 4
    tr = ensure_data("train" if not quick else "train_quick", n_train, 0)
    va = ensure_data("val", 400 if not quick else 100, 100_000)
    te = ensure_data("test", 400 if not quick else 100, 200_000)
    res: dict = {"n_train": len(tr["hs_true"]), "n_val": len(va["hs_true"]), "n_test": len(te["hs_true"])}

    # ---- 1a. classical estimator: calibrate on train, score on test
    raw_tr, geom_tr, _, _ = classical(tr)
    calib = fit_calibration(raw_tr, geom_tr, tr["hs_true"])
    raw_te, geom_te, _, per_te = classical(te)
    cal_te = np.maximum(calib[0] + calib[1] * raw_te + calib[2] * raw_te * geom_te, 0)
    res["classical_calibration"] = calib
    res["classical_raw"] = metrics(te["hs_true"], raw_te, "m")
    res["classical"] = metrics(te["hs_true"], cal_te, "m")
    res["classical_period_mae_s"] = float(np.nanmean(np.abs(per_te - te["period_true"])))
    res["predict_mean_baseline"] = metrics(te["hs_true"], np.full_like(te["hs_true"], tr["hs_true"].mean()), "m")

    # ---- 1b. CNN
    Xte = make_inputs(te["stack"], te["camera"])
    if reuse_cnn and (MODELS_DIR / "vision_cnn.pt").exists():
        cnn = CNNEstimator.load(MODELS_DIR / "vision_cnn.pt")
        hist = json.loads((out_dir / "cnn_training.json").read_text())
        res["cnn_train_seconds"] = hist["seconds"]
        history = hist["history"]
    else:
        Xtr, Xva = (make_inputs(d["stack"], d["camera"]) for d in (tr, va))
        cnn = CNNEstimator()
        tres = cnn.fit(Xtr, tr["hs_true"], tr["period_true"], Xva, va["hs_true"], va["period_true"],
                       epochs=epochs, log=log.info)
        save_history(tres, out_dir / "cnn_training.json")
        meta = {"n_frames": int(tr["stack"].shape[2]), "rows": int(tr["stack"].shape[1]), "fps": 3.0,
                "classical_calibration": calib}
        cnn.save(MODELS_DIR / "vision_cnn.pt", meta=meta)
        res["cnn_train_seconds"] = tres.seconds
        history = tres.history
    p_hs, p_t = cnn.predict_inputs(Xte)
    res["cnn"] = metrics(te["hs_true"], p_hs, "m")
    res["cnn_period_mae_s"] = float(np.mean(np.abs(p_t - te["period_true"])))
    res["classical_period_mae_s_note"] = "autocorrelation of the surf-zone signal"

    # ---- 2. fine-tuning to an unseen camera type (high, hazy station with a cheap sensor)
    n_new, n_ft = (320, 80) if not quick else (60, 20)
    path = SYN / ("new_station.npz" if not quick else "new_station_quick.npz")
    if path.exists():
        shift = synth.load(path)
    else:
        specs = [synth.ClipSpec(seed=300_000 + i, domain="new_station") for i in range(n_new)]
        shift = synth.generate(len(specs), specs=specs)
        synth.save(shift, path)
    Xs = make_inputs(shift["stack"], shift["camera"])
    ft_idx, ev_idx = np.arange(n_ft), np.arange(n_ft, len(Xs))
    before = metrics(shift["hs_true"][ev_idx], cnn.predict_inputs(Xs[ev_idx])[0], "m")
    y_ft, t_ft, y_ev = shift["hs_true"][ft_idx], shift["period_true"][ft_idx], shift["hs_true"][ev_idx]
    variants = {}
    for name, head_only in [("head_only", True), ("full", False)]:
        m = CNNEstimator.load(MODELS_DIR / "vision_cnn.pt")
        m.fine_tune(Xs[ft_idx], y_ft, t_ft, head_only=head_only, log=log.debug)
        variants[name] = metrics(y_ev, m.predict_inputs(Xs[ev_idx])[0], "m")
        if not head_only:
            m.save(MODELS_DIR / "vision_cnn_new_station.pt", meta=getattr(cnn, "meta", {}))
    scratch = CNNEstimator()
    k = np.random.default_rng(1).permutation(n_ft)
    va_s, tr_s = k[: n_ft // 4], k[n_ft // 4:]
    scratch.fit(Xs[ft_idx][tr_s], y_ft[tr_s], t_ft[tr_s], Xs[ft_idx][va_s], y_ft[va_s], t_ft[va_s], epochs=25,
                batch=16, log=log.debug)
    res["fine_tune"] = {"labelled_clips": int(n_ft), "eval_clips": int(len(ev_idx)), "pretrained_only": before,
                        "from_scratch": metrics(y_ev, scratch.predict_inputs(Xs[ev_idx])[0], "m"),
                        "fine_tuned_head_only": variants["head_only"], "fine_tuned_full": variants["full"]}

    (out_dir / "vision_results.json").write_text(json.dumps(res, indent=2, default=float))
    from . import viz as vviz
    vviz.example_frames(fig_dir / "cv_example_frames.png")
    vviz.timestacks(te, fig_dir / "cv_timestacks.png")
    vviz.accuracy(te["hs_true"], cal_te, p_hs, fig_dir / "cv_accuracy.png")
    vviz.training_curve(history, fig_dir / "cv_training_curve.png")
    vviz.fine_tune_bars(res["fine_tune"], fig_dir / "cv_fine_tune.png")
    return res, cnn


def camera_scored_forecast(cnn: CNNEstimator, out_dir: Path = REPORTS_DIR, spot="Bouznika", max_rows=None):
    """Render a camera clip for each held-out forecast time at `spot`, estimate the surf with the CNN,
    and score the forecast model against these camera labels."""
    from ..config import Config
    from ..evaluation import TimeBlockSplit
    from ..experiment import prepare
    from ..models import Model
    cfg = Config()
    _, spots, df = prepare(cfg)
    _, te = TimeBlockSplit(cfg.block_days, cfg.test_every, cfg.embargo_days).split(df["time"])
    test = df.iloc[te]
    test = test[test["spot"] == spot].copy()
    if max_rows:
        test = test.iloc[:max_rows]
    gbt = Model.load(MODELS_DIR / "gbt.joblib")
    test["pred"] = gbt.predict(test)
    si = [s.name for s in spots].index(spot)
    specs = [synth.ClipSpec(seed=500_000 + i, hs_m=float(r.hs_m), period_s=float(r.period_s), spot_index=si)
             for i, r in enumerate(test.itertuples())]
    clips = synth.generate(len(specs), specs=specs)
    p_hs, _ = cnn.predict(clips["stack"], clips["camera"])
    test["camera_ft"] = p_hs * M_TO_FT
    test["camera_truth_ft"] = clips["hs_true"] * M_TO_FT
    out = {
        "spot": spot, "n": int(len(test)),
        "camera_vs_rendered_truth": metrics(test["camera_truth_ft"], test["camera_ft"]),
        "forecast_vs_camera": metrics(test["camera_ft"], test["pred"]),
        "forecast_vs_human_reports": metrics(test["report_ft"], test["pred"]),
        "forecast_vs_hidden_truth": metrics(test["truth_ft"], test["pred"]),
    }
    (out_dir / "camera_scored_forecast.json").write_text(json.dumps(out, indent=2, default=float))
    from . import viz as vviz
    vviz.camera_vs_forecast(test, out_dir / "figures" / "cv_camera_vs_forecast.png", spot)
    return out, test
