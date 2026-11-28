# surf forecasting

**Surf forecasting from offshore swell: real bathymetry + wave physics + machine learning, and a computer-vision pipeline that turns surf-cam footage into wave-height labels.**

This project was built as a version of the forecasting system in [Mouja](https://mouja.ma) packageed for demonstration and more extensive testing.

Built for the Bouznika / Oued Cherrat coast (Morocco) as the technical companion to my talk *"So, how's the surf tomorrow?"* (Alloyed graduate SWE presentation, Nov 2026).

| | Result (held-out data) |
|---|---|
| Forecast: gradient-boosted trees | **0.60 ft MAE**, 33% better than a physics formula without bathymetry (0.90 ft) |
| Forecast at a spot it never saw | **0.62 ft** vs 1.15 ft for the physics formula — better at **8/8** spots |
| Vision: CNN on timestacks | **0.135 m MAE, R² 0.96** vs 0.52 m for classical photogrammetry |
| Vision: new camera type, 80 labelled clips | 2.11 m → **0.39 m** by fine-tuning (from scratch: 0.53 m) |

```mermaid
flowchart LR
    A[Offshore swell + wind<br/>Open-Meteo / ERA5] --> C
    B[Seafloor<br/>GEBCO via EMODnet] --> S[Spot geometry<br/>profile, bearing, curvature] --> C[Physics<br/>shoaling · refraction · breaking]
    C --> F[Features] --> M[GBT / MLP forecast]
    H[Surf reports<br/>human, noisy] --> M
    W[Webcam / RTSP / video] --> Q[Quality gates] --> T[Timestack] --> V[CNN + classical<br/>estimators] --> L[Camera labels<br/>with confidence]
    L -->|train & score| M
```

---

## Quickstart

```bash
pip install -e ".[vision,dev]"      # Python ≥ 3.10; CPU-only PyTorch is fine
make test                           # 23 tests: physics invariants, leakage checks, vision, end-to-end stream
make train                          # forecast models -> reports/results.json + figures  (~40 s)
make vision                         # render 3.2k synthetic clips, train + fine-tune CNN (~30 min on 2 CPUs)
make demo                           # synthetic surf-cam mp4 -> live pipeline -> CSV + annotated video
```

```bash
surfcast forecast --hs 2.5 --period 12 --dir 300 --wind 4 --wind-dir 90     # every spot, trained GBT
surfcast physics  --hs 2.5 --period 12 --dir 300                             # physics only
surfcast vision calibrate --gcps examples/gcps_example.csv --out station.yaml
surfcast vision run --source 0 --station station.yaml --cnn models/vision_cnn.pt   # 0 = webcam; or file / rtsp://
```

Trained models are committed in `models/` (`gbt.joblib` 0.7 MB, `vision_cnn.pt` 1.4 MB, plus the fine-tuned new-station checkpoint), so `forecast` and `vision run` work without retraining.

## 1. Physics: offshore swell → breaking waves (`physics.py`, `spots.py`)

For each spot the coastline point, shore-normal bearing and cross-shore depth profile are extracted from the bathymetry grid; waves are then propagated along that real profile:

- **Dispersion** — wavelength from Fenton & McKee's explicit approximation of the linear dispersion relation
- **Shoaling** — conservation of energy flux, `Ks = √(cg₀ / cg)`
- **Refraction** — Snell's law, `Kr = √(cos θ₀ / cos θ)`
- **Focusing** — concave depth contours (negative depth Laplacian) concentrate energy
- **Depth-limited breaking** — `H ≤ 0.78 h` (McCowan), and a broken wave never regrows, so big swells break on the outer bars and the lineup saturates (Bouznika tops out ≈ 12 ft — a correction that came from local knowledge, which is exactly what surf reports teach a model)

```python
H = H0 * Ks * Kr * Kf                                       # height along the seafloor
ratio = np.minimum(H, gamma * h) / H                        # breaking limit
H = H * np.minimum.accumulate(ratio, axis=1)                # once broken, can't regrow
```

<img src="reports/figures/bathymetry_map.png" width="49%"> <img src="reports/figures/depth_profiles.png" width="49%">

## 2. Machine learning forecast (`models.py`, `evaluation.py`, `experiment.py`)

**Target:** consensus of the observers' reports. **Features (9):** offshore Hs, period, swell angle to the shore normal, wind speed, onshore wind component, distance to the 10 m / 20 m contours, nearshore slope, contour curvature. Describing spots by their seafloor (not their name) is what lets one model forecast spots it has never seen.

| Model | MAE (ft) | ≤ 1 ft | R² | MAE vs hidden truth |
|---|---|---|---|---|
| Rule of thumb (1.2 × Hs) | 0.90 | 69 % | 0.80 | 0.69 |
| Komar–Gaughan physics (no bathymetry) | 0.90 | 72 % | 0.78 | 0.77 |
| Ridge regression | 0.83 | 70 % | 0.86 | 0.59 |
| **Gradient-boosted trees** (scikit-learn) | **0.60** | **82 %** | **0.92** | **0.24** |
| MLP (PyTorch, Huber loss) | 0.58 | 83 % | 0.93 | 0.23 |
| *observer disagreement (noise floor)* | *1.45* | | | |

Design choices worth calling out:

- **Leakage-aware split.** Sea states 12 h apart are near-duplicates, so a random split would flatter every model. The year is cut into 10-day blocks, every 4th block is test, and a **2-day embargo** removes training rows next to test blocks (a storm can't straddle the boundary). A unit test asserts the gap.
- **No peeking to choose the number of trees.** It is selected on an *inner* time-blocked validation split of the training data (185 of a max 400), never on the test set.
- **Loss and weights.** Absolute-error loss (robust to the over-calling observer); each sample weighted by observer agreement — the Surfline-style "how good is your data?" idea.
- **Leave-one-spot-out.** Training on 7 spots and testing on the 8th: 0.62 ft vs 1.15 ft for physics, better at every spot.
- Both ML models land **below the label noise** (1.45 ft) and much closer to the hidden truth (0.24 ft) than to the reports — they average out observer noise rather than memorising it.

<img src="reports/figures/model_comparison.png" width="49%"> <img src="reports/figures/unseen_spots.png" width="49%">
<img src="reports/figures/bouznika_timeseries.png" width="49%"> <img src="reports/figures/feature_importance.png" width="49%">

## 3. Computer vision: surf-cam → labels (`vision/`)

Human reports come twice a day and disagree by ±1.5 ft. A fixed camera can label the surf every 30 seconds. The vision package turns video into calibrated wave heights and feeds them back into the forecast — as **training labels** and as an **independent way to score forecast accuracy**.

**Camera model & calibration** (`camera.py`). Pinhole camera above sea level; `calibrate()` fits height, pitch and focal length from ground control points (shoreline, buoy, jetty light) by least squares. Sea-level points alone can't separate height from zoom, so the function asks for one elevated point or a surveyed height — the test suite checks both.

**Synthetic surf-cam with exact truth** (`render.py`). No public Moroccan surf-cam archive comes with measured wave heights, so I built a renderer: Rayleigh-distributed individual waves are propagated over the *real* spot profiles with the same physics as above, the 3-D surface is ray-marched through the camera (heightfield rendering), with face shading, whitewater after breaking, haze, glare, sensor noise and randomised cameras. Every pixel has a known wave height behind it, which makes accuracy *measurable*.

**Timestacks** (`timestack.py`). One cross-shore pixel transect stacked over time — the standard representation in coastal video monitoring. Each wave is a diagonal streak; spacing = period, white = breaking.

<img src="reports/figures/cv_timestacks.png" width="100%">

**Two estimators on held-out clips (400 test clips, exact truth):**

| Method | MAE Hs | within 30 cm | R² | period MAE |
|---|---|---|---|---|
| Predict the mean | 0.79 m | 17 % | 0.00 | — |
| Classical photogrammetry (`estimate.py`) | 0.52 m | 35 % | 0.42 | 0.75 s |
| **CNN** (`cnn.py`, PyTorch) | **0.135 m** | **91 %** | **0.96** | **0.17 s** |

- *Classical:* per frame, dark wave faces are segmented in the brightness anomaly and converted to metres with the calibrated camera; the per-wave maxima give Hs (mean of the highest third); period from the autocorrelation of the surf-zone signal, guarding against 2T harmonics. Whitewater is deliberately *not* used for height — once broken it lies flat on the water and inflates the apparent size (that was the first version's failure mode).
- *CNN:* input channel 1 is the timestack anomaly, channel 2 is **metres-per-pixel per row from the calibration**, so one network works across camera heights and zooms. Outputs log-Hs and period; Huber loss; AdamW + one-cycle; contrast/brightness/noise augmentation; best epoch by validation MAE.

<img src="reports/figures/cv_accuracy.png" width="100%">

**Fine-tuning to a new camera** (`CNNEstimator.fine_tune`). A different station type (high, hazy, cheap sensor: half resolution, gamma response, auto-exposure flicker, more noise) breaks the pre-trained network (2.11 m). With 80 labelled clips:

| | MAE |
|---|---|
| Pre-trained, no adaptation | 2.11 m |
| Train from scratch on the 80 clips | 0.53 m |
| Fine-tune head only (frozen trunk + BatchNorm stats) | 0.57 m |
| **Fine-tune all layers, low LR, early stopping** | **0.39 m** |

Letting BatchNorm re-adapt to the new sensor statistics is what makes the difference; freezing the trunk was worse than training from scratch.

<img src="reports/figures/cv_fine_tune.png" width="60%">

**Live pipeline** (`stream.py`). `FrameSource` reads a webcam index, video file or RTSP/HTTP stream and resamples to 3 fps → `QualityGate` flags dark, blurred or **moved-camera** frames (phase correlation of a slow running-average image, so moving waves average out; requires 3 consistent detections, then stays flagged until re-calibration) → rolling 53-s timestack → classical + CNN estimates every 30 s → `SurfObservation` with a confidence score (estimator agreement × frame quality) → CSV, plus an optional annotated video.

```
$ make demo          # true surf height in the rendered video: 7.2 ft, 11 s
Bouznika: 7.7 ft (2.33 m), T 11.1s, cnn, confidence 0.91
Bouznika: 7.5 ft (2.29 m), T 10.9s, cnn, confidence 0.96
Bouznika: 7.9 ft (2.41 m), T 10.9s, cnn, confidence 0.93
Bouznika: 7.3 ft (2.21 m), T 11.3s, cnn, confidence 0.94
```

<img src="reports/figures/demo_pipeline.png" width="100%">

**Scoring the forecast with the camera** (`vision/labels.py`, `camera_scored_forecast`). For every held-out forecast time at Bouznika (180), a camera clip is rendered from the real offshore conditions and read by the CNN:

| Comparison (ft) | MAE |
|---|---|
| Camera vs rendered truth | 0.49 |
| GBT forecast vs human reports | 0.57 |
| GBT forecast vs camera labels | 0.72 (bias +0.5) |
| GBT forecast vs hidden truth | 0.26 |

The camera disagrees with the forecast by about as much as people do, with a systematic +0.5 ft offset — and that offset is the interesting finding: the camera reads the lineup over a 53-second window and ignores wind, while the reports (and so the model) include both. Two label sources that disagree *systematically* is exactly the kind of thing a production system has to reconcile before mixing them; `labels.aggregate()` and `attach_camera_labels()` do the time-alignment and confidence weighting.

<img src="reports/figures/cv_camera_vs_forecast.png" width="100%">

## 4. Repository layout

```
src/surfcast/
  config.py        spots, physics constants, split + model hyperparameters (YAML-overridable)
  data.py          bundled data loaders, raw NDBC parser, API re-download
  spots.py         spot geometry + bathymetry features from the depth grid
  physics.py       dispersion, shoaling, refraction, focusing, depth-limited breaking
  dataset.py       offshore x spots -> physics truth -> simulated observers -> features
  models.py        rule of thumb, Komar-Gaughan, ridge, GBT (inner-validated n_trees), PyTorch MLP
  evaluation.py    time-block split with embargo, leave-one-spot-out, metrics, noise floor
  experiment.py    end-to-end forecast experiment -> reports/
  vision/
    camera.py      pinhole model, photogrammetry, GCP calibration
    render.py      synthetic surf-cam with exact truth
    timestack.py   transect timestacks
    estimate.py    classical height/period estimator + calibration
    cnn.py         PyTorch CNN, training, fine-tuning
    stream.py      webcam/RTSP/video pipeline, quality gates, annotated output
    labels.py      camera observations -> weighted training/eval labels
    experiment.py  vision experiments -> reports/
  cli.py           `surfcast` command
tests/             23 tests (physics invariants, leakage, vision, end-to-end stream)
reports/           results JSON + figures (regenerated by make train / make vision / make demo)
models/            trained GBT + CNN checkpoints
```

## 5. Limitations and next steps

- **Labels are simulated.** The obvious next step is real reports (Surfline / local schools) or a real camera; the pipeline is built so that either drops in as a CSV.
- **The renderer is not reality.** The CNN's 0.135 m is an upper bound; the new-camera experiment (2.11 m before fine-tuning) shows how much a domain gap can cost, and why the fine-tuning path exists.
- **Bathymetry is ~450 m resolution.** It cannot see sandbars or the Oued Cherrat river-mouth bar, which control where waves actually break; the lineup depth is calibrated, not measured.
- **1-D physics.** Straight-and-parallel contours, single representative wave; a spectral model (SWAN) would be the production upgrade.
- **12-hourly inputs.** Fine for a demo; hourly data and tides are the next features to add.

## References

Komar & Gaughan (1972) breaker height · McCowan (1894) breaking criterion · Fenton & McKee (1990) dispersion approximation · Holman & Stanley (2007) Argus coastal video · Almar et al. (2012) wave height from video timestacks · Surfline Labs, *Machine learning for surf forecasting*.

MIT licence · Othman Achki
