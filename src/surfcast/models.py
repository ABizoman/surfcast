"""Forecast models behind one interface: fit(df, y, w) / predict(df).

* RuleOfThumb      - face height ~ 1.2 x offshore Hs
* GenericPhysics   - Komar & Gaughan breaker formula, no bathymetry
* LinearModel      - standardised ridge regression on the feature table
* GBTModel         - histogram gradient-boosted trees (scikit-learn), number of trees chosen by
                     time-blocked inner validation (no random split -> no leakage)
* MLPModel         - small PyTorch MLP (optional dependency)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import physics
from .config import M_TO_FT
from .dataset import FEATURES
from .evaluation import TimeBlockSplit


class Model:
    name = "model"

    def fit(self, df: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None) -> Model:
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: Path | str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path | str) -> Model:
        return joblib.load(path)


class RuleOfThumb(Model):
    name = "rule_of_thumb"

    def __init__(self, factor: float = 1.2):
        self.factor = factor

    def predict(self, df):
        return df["hs_m"].to_numpy() * self.factor * M_TO_FT


class GenericPhysics(Model):
    name = "generic_physics"

    def predict(self, df):
        return physics.komar_gaughan(df["hs_m"].to_numpy(), df["period_s"].to_numpy()) * M_TO_FT


class LinearModel(Model):
    name = "linear"

    def __init__(self, alpha: float = 1.0, features=FEATURES):
        self.features = list(features)
        self.pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, df, y, w=None):
        self.pipe.fit(df[self.features], y, ridge__sample_weight=w)
        return self

    def predict(self, df):
        return self.pipe.predict(df[self.features])


@dataclass
class GBTModel(Model):
    params: dict = field(default_factory=dict)
    features: list = field(default_factory=lambda: list(FEATURES))
    tune_n_trees: bool = True
    name: str = "gbt"
    n_trees_: int | None = None
    curve_: list | None = None

    def _make(self, n_trees: int) -> HistGradientBoostingRegressor:
        p = {**self.params, "max_iter": n_trees}
        return HistGradientBoostingRegressor(early_stopping=False, random_state=0, **p)

    def fit(self, df, y, w=None):
        max_trees = int(self.params.get("max_iter", 400))
        y = np.asarray(y)
        if self.tune_n_trees and "time" in df:
            # inner time-blocked validation: hold out the last block of every 4 inside the training data
            tr, va = TimeBlockSplit(block_days=7, test_every=4, embargo_days=1).split(df["time"])
            m = self._make(max_trees).fit(df.iloc[tr][self.features], y[tr], sample_weight=None if w is None else w[tr])
            self.curve_ = [float(np.mean(np.abs(p - y[va]))) for p in m.staged_predict(df.iloc[va][self.features])]
            self.n_trees_ = int(np.argmin(self.curve_)) + 1
        else:
            self.n_trees_ = max_trees
        self.model_ = self._make(self.n_trees_).fit(df[self.features], y, sample_weight=w)
        return self

    def predict(self, df):
        return self.model_.predict(df[self.features])

    def feature_importance(self, df, y, n_repeats=5) -> pd.Series:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(self.model_, df[self.features], y, n_repeats=n_repeats, random_state=0,
                                   scoring="neg_mean_absolute_error")
        return pd.Series(r.importances_mean, index=self.features).sort_values(ascending=False)


class MLPModel(Model):
    """Two-hidden-layer MLP in PyTorch with standardised inputs and Huber loss."""
    name = "mlp"

    def __init__(self, hidden=64, epochs=150, lr=3e-3, weight_decay=1e-4, features=FEATURES, seed=0):
        self.hidden, self.epochs, self.lr, self.wd, self.seed = hidden, epochs, lr, weight_decay, seed
        self.features = list(features)

    def fit(self, df, y, w=None):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        X = df[self.features].to_numpy(np.float32)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-6
        self.ymu_, self.ysd_ = float(np.mean(y)), float(np.std(y))
        Xt = torch.tensor((X - self.mu_) / self.sd_)
        yt = torch.tensor(((np.asarray(y) - self.ymu_) / self.ysd_).astype(np.float32))
        wt = torch.tensor(np.ones(len(y), np.float32) if w is None else np.asarray(w, np.float32))
        self.net_ = nn.Sequential(nn.Linear(X.shape[1], self.hidden), nn.SiLU(),
                                  nn.Linear(self.hidden, self.hidden), nn.SiLU(), nn.Linear(self.hidden, 1))
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        loss_fn = nn.HuberLoss(reduction="none", delta=1.0)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(Xt)).split(256):
                opt.zero_grad()
                loss = (loss_fn(self.net_(Xt[idx]).squeeze(1), yt[idx]) * wt[idx]).mean()
                loss.backward()
                opt.step()
            sched.step()
        return self

    def predict(self, df):
        import torch
        X = torch.tensor((df[self.features].to_numpy(np.float32) - self.mu_) / self.sd_)
        with torch.no_grad():
            return self.net_(X).squeeze(1).numpy() * self.ysd_ + self.ymu_


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def default_models(gbt_params: dict, include_mlp: bool = True) -> list[Model]:
    models: list[Model] = [RuleOfThumb(), GenericPhysics(), LinearModel(), GBTModel(params=dict(gbt_params))]
    if include_mlp and torch_available():
        models.append(MLPModel())
    return models
