"""CNN that regresses significant surf height and period from a timestack.

Input channels (rows x time):
  0  brightness anomaly of the timestack (row median removed, clip-standardised)
  1  metres-per-pixel of each row from the camera calibration (broadcast over time)
The second channel tells the network the physical scale of every pixel, so one model works for
cameras at different heights and zooms - the same information the classical estimator gets from
photogrammetry.

Outputs: log(Hs) and period. Loss: Huber on both (Hs in log space so errors are relative).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as e:  # pragma: no cover
    raise ImportError("The CNN needs PyTorch: pip install 'surfcast[vision]'") from e

from .synth import camera_from_row


def make_inputs(stacks: np.ndarray, cams: np.ndarray) -> np.ndarray:
    """(N, rows, T) stacks + (N, 4) camera rows -> (N, 2, rows, T) float32 network inputs."""
    s = stacks.astype(np.float32)
    s = s - np.median(s, axis=2, keepdims=True)
    s = s / (s.std(axis=(1, 2), keepdims=True) + 1e-3)
    n, rows, T = s.shape
    mpp = np.empty((n, rows), np.float32)
    v = np.arange(rows)
    for i in range(n):
        cam = camera_from_row(cams[i], rows=rows)
        m = cam.metres_per_pixel(v)
        mpp[i] = np.where(np.isfinite(m) & (m > 0), m, 0.0)
    mpp = np.log1p(mpp * 10.0)
    return np.stack([s, np.repeat(mpp[:, :, None], T, axis=2)], axis=1)


class SurfNet(nn.Module):
    def __init__(self, width: int = 24):
        super().__init__()
        def block(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU(),
                                 nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())
        w = width
        self.features = nn.Sequential(block(2, w, 2), block(w, 2 * w, 2), block(2 * w, 3 * w, 2),
                                      block(3 * w, 4 * w, 2))
        # pool over time only, keep coarse cross-shore (row) structure, then flatten
        self.pool = nn.AdaptiveAvgPool2d((6, 1))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(4 * w * 6, 128), nn.SiLU(),
                                  nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


@dataclass
class TrainResult:
    history: list
    val_mae_hs_m: float
    val_mae_period_s: float
    seconds: float


class CNNEstimator:
    def __init__(self, width: int = 24, device: str = "cpu"):
        self.net = SurfNet(width)
        self.width = width
        self.device = device

    # ------------------------------------------------------------------
    def fit(self, X, hs, period, Xv, hsv, periodv, epochs=30, batch=32, lr=2e-3, seed=0, log=print,
            freeze_features=False):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        Xt, Xvt = torch.tensor(X), torch.tensor(Xv)
        yt = torch.tensor(np.c_[np.log(hs), period].astype(np.float32))
        params = [p for p in self.net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * int(np.ceil(len(X) / batch)))
        loss_fn = nn.HuberLoss(delta=0.5)
        best, best_state, hist, t0 = np.inf, None, [], time.time()
        for ep in range(epochs):
            self.net.train()
            if freeze_features:            # keep BatchNorm statistics of the pre-trained trunk fixed
                self.net.features.eval()
            perm = torch.tensor(rng.permutation(len(X)))
            tot = 0.0
            for idx in perm.split(batch):
                xb = Xt[idx].clone()
                # augmentation: contrast / brightness jitter and noise on the image channel
                g = 1 + 0.2 * torch.randn(len(idx), 1, 1, device=xb.device)
                xb[:, 0] = xb[:, 0] * g + 0.1 * torch.randn(len(idx), 1, 1) + 0.05 * torch.randn_like(xb[:, 0])
                out = self.net(xb)
                loss = loss_fn(out[:, 0], yt[idx, 0]) + 0.05 * loss_fn(out[:, 1], yt[idx, 1])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            p_hs, p_t = self.predict_inputs(Xvt)
            mae_hs, mae_t = float(np.mean(np.abs(p_hs - hsv))), float(np.mean(np.abs(p_t - periodv)))
            hist.append({"epoch": ep + 1, "train_loss": tot / len(X), "val_mae_hs_m": mae_hs,
                         "val_mae_period_s": mae_t})
            log(f"epoch {ep + 1:3d}  loss {tot / len(X):.4f}  val Hs MAE {mae_hs:.3f} m  val T MAE {mae_t:.2f} s")
            if mae_hs < best:
                best = mae_hs
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        h = min(hist, key=lambda r: r["val_mae_hs_m"])
        return TrainResult(hist, h["val_mae_hs_m"], h["val_mae_period_s"], time.time() - t0)

    def predict_inputs(self, X, batch=128):
        self.net.eval()
        X = torch.as_tensor(X)
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                outs.append(self.net(X[i:i + batch]).numpy())
        o = np.concatenate(outs)
        return np.exp(o[:, 0]), o[:, 1]

    def predict(self, stacks, cams):
        return self.predict_inputs(make_inputs(stacks, cams))

    # ------------------------------------------------------------------
    def save(self, path: Path | str, meta: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.net.state_dict(), "width": self.width, "meta": meta or {}}, path)

    @classmethod
    def load(cls, path: Path | str) -> CNNEstimator:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(ck["width"])
        m.net.load_state_dict(ck["state"])
        m.meta = ck.get("meta", {})
        return m

    def fine_tune(self, X, hs, period, epochs=25, lr=1e-3, val_frac=0.25, head_only=False, log=print):
        """Adapt the pre-trained network to a new camera with a few labelled clips.

        Default: update every layer (BatchNorm statistics re-adapt to the new sensor) with early
        stopping on a held-out part of the clips. `head_only=True` freezes the convolutional trunk
        (weights and BatchNorm statistics) and retrains only the regression head."""
        n_val = max(int(len(X) * val_frac), 1)
        idx = np.random.default_rng(1).permutation(len(X))
        va, tr = idx[:n_val], idx[n_val:]
        for p in self.net.features.parameters():
            p.requires_grad = not head_only
        res = self.fit(X[tr], hs[tr], period[tr], X[va], hs[va], period[va], epochs=epochs, lr=lr, batch=16,
                       log=log, freeze_features=head_only)
        for p in self.net.features.parameters():
            p.requires_grad = True
        return res


def save_history(res: TrainResult, path: Path | str):
    Path(path).write_text(json.dumps({"history": res.history, "val_mae_hs_m": res.val_mae_hs_m,
                                      "val_mae_period_s": res.val_mae_period_s, "seconds": res.seconds}, indent=2))
