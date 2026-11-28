"""Project-wide configuration: paths, spot definitions and default hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

G = 9.81
M_TO_FT = 3.281


@dataclass
class Config:
    # Spots are placed on the bathymetry coastline at these latitudes (named ones are approximate).
    spots: dict[str, float] = field(default_factory=lambda: {
        "Mohammedia E": 33.735, "Mansouria": 33.76, "Bouznika": 33.795, "Bouznika N": 33.81,
        "Oued Cherrat": 33.825, "Cherrat N": 33.845, "Skhirat S": 33.87, "Skhirat": 33.895,
    })
    offshore_point: tuple[float, float] = (33.93, -7.30)   # lat, lon of the wave-model "virtual buoy"
    breaker_index: float = 0.78                            # McCowan: H_b = gamma * h
    lineup_depth_m: float = 4.5                            # outer edge of the surfable lineup
    profile_max_depth_m: float = 80.0
    # simulated observers: multiplicative bias per observer, lognormal noise sigma
    observer_biases: tuple[float, ...] = (1.15, 0.90, 1.00)
    observer_noise: float = 0.18
    # evaluation
    block_days: int = 10
    test_every: int = 4
    embargo_days: int = 2
    seed: int = 7
    # model
    gbt: dict = field(default_factory=lambda: {
        "max_iter": 400, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20,
        "loss": "absolute_error",
    })

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> Config:
        if path is None:
            return cls()
        raw = yaml.safe_load(Path(path).read_text()) or {}
        cfg = cls()
        for k, v in raw.items():
            if not hasattr(cfg, k):
                raise KeyError(f"Unknown config key: {k}")
            setattr(cfg, k, tuple(v) if isinstance(getattr(cfg, k), tuple) else v)
        return cfg
