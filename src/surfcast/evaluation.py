"""Leakage-aware splits and metrics for autocorrelated, multi-spot time series."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TimeBlockSplit:
    """Cut the timeline into blocks of `block_days`; every `test_every`-th block is the test fold.

    Training rows within `embargo_days` of any test block are dropped, so a storm that straddles
    the boundary cannot leak from train into test.
    """
    block_days: int = 10
    test_every: int = 4
    embargo_days: int = 2

    def blocks(self, time: pd.Series) -> np.ndarray:
        t = pd.to_datetime(time)
        return ((t - t.min()).dt.total_seconds() // (86400 * self.block_days)).astype(int).to_numpy()

    def split(self, time: pd.Series, offset: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Single split. `offset` picks which block in each group of `test_every` is held out."""
        offset = self.test_every - 1 if offset is None else offset
        b = self.blocks(time)
        test = (b % self.test_every) == offset
        t = pd.to_datetime(time).to_numpy()
        test_times = np.unique(t[test])
        train = ~test
        if self.embargo_days and len(test_times):
            emb = np.timedelta64(int(self.embargo_days * 86400), "s")
            # distance from each training row to the nearest test timestamp
            idx = np.searchsorted(test_times, t[train])
            left = test_times[np.clip(idx - 1, 0, len(test_times) - 1)]
            right = test_times[np.clip(idx, 0, len(test_times) - 1)]
            near = (np.abs(t[train] - left) < emb) | (np.abs(right - t[train]) < emb)
            tr_idx = np.flatnonzero(train)
            train[tr_idx[near]] = False
        return np.flatnonzero(train), np.flatnonzero(test)

    def cv(self, time: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """K-fold version: each offset in turn is the held-out fold (used for tuning)."""
        for k in range(self.test_every):
            yield self.split(time, offset=k)


def leave_one_group_out(groups: pd.Series) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    g = groups.to_numpy()
    for name in pd.unique(g):
        yield name, np.flatnonzero(g != name), np.flatnonzero(g == name)


def metrics(y_true, y_pred, unit: str = "ft") -> dict:
    """MAE, RMSE, bias, share within 1 ft (or 0.3 m) and R^2."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    tol = 1.0 if unit == "ft" else 0.3
    return {
        f"mae_{unit}": float(np.mean(np.abs(err))),
        f"rmse_{unit}": float(np.sqrt(np.mean(err ** 2))),
        f"bias_{unit}": float(np.mean(err)),
        f"within_{'1ft' if unit == 'ft' else '30cm'}_pct": float(np.mean(np.abs(err) <= tol) * 100),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }


def observer_noise_floor(df: pd.DataFrame, obs_cols=("obs0", "obs1", "obs2")) -> float:
    """MAE of one observer vs the mean of the others, averaged over observers: the label-noise floor."""
    cols = list(obs_cols)
    maes = []
    for c in cols:
        others = df[[o for o in cols if o != c]].mean(axis=1)
        maes.append(np.mean(np.abs(df[c] - others)))
    return float(np.mean(maes))


def skill(mae_model: float, mae_reference: float) -> float:
    """Fractional improvement over a reference forecast (1 = perfect, 0 = no better)."""
    return 1.0 - mae_model / mae_reference
