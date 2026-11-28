import numpy as np
import pandas as pd
import pytest

from surfcast.config import Config
from surfcast.data import load_bathymetry, load_ndbc_raw, load_offshore
from surfcast.dataset import FEATURES, build_dataset, relative_angle
from surfcast.evaluation import TimeBlockSplit, leave_one_group_out, metrics, observer_noise_floor
from surfcast.models import GBTModel, GenericPhysics, LinearModel, RuleOfThumb
from surfcast.spots import SpotExtractor


@pytest.fixture(scope="module")
def data():
    cfg = Config()
    spots = SpotExtractor(load_bathymetry()).extract_all(cfg.spots)
    return cfg, spots, build_dataset(load_offshore(), spots, cfg)


def test_bundled_data_loads():
    b = load_bathymetry()
    assert b.depth.shape == (len(b.lats), len(b.lons)) and (b.depth > 0).any() and (b.depth < 0).any()
    off = load_offshore()
    assert len(off) == 730 and off["hs_m"].between(0.1, 10).all()
    nd = load_ndbc_raw()
    assert {"WVHT", "DPD", "MWD", "time"} <= set(nd.columns) and nd["WVHT"].notna().any()


def test_spots_face_the_atlantic(data):
    _, spots, _ = data
    for s in spots:
        assert 280 < s.bearing_deg < 360                                       # NW-facing coast
        assert np.all(np.diff(s.profile_h_m) <= 1e-9)                           # deep -> shallow


def test_relative_angle_wraps():
    assert relative_angle(10, 350) == pytest.approx(20)
    assert relative_angle(350, 10) == pytest.approx(-20)


def test_dataset_is_plausible_for_bouznika(data):
    _, _, df = data
    b = df[df.spot == "Bouznika"].truth_ft
    assert 4 < b.median() < 9 and b.max() < 13                                 # locals: never above ~12 ft
    assert set(FEATURES) <= set(df.columns)


def test_time_block_split_has_no_overlap_and_embargo(data):
    _, _, df = data
    sp = TimeBlockSplit(10, 4, 2)
    tr, te = sp.split(df["time"])
    assert len(np.intersect1d(tr, te)) == 0
    t_tr, t_te = df["time"].iloc[tr].to_numpy(), np.unique(df["time"].iloc[te].to_numpy())
    gap = np.min(np.abs(t_tr[:, None] - t_te[None, :]), axis=1)
    assert gap.min() >= np.timedelta64(2, "D")


def test_leave_one_group_out_covers_every_spot(data):
    _, spots, df = data
    names = [n for n, _, _ in leave_one_group_out(df["spot"])]
    assert sorted(names) == sorted(s.name for s in spots)


def test_metrics_and_noise_floor():
    m = metrics([1, 2, 3], [1, 2, 4])
    assert m["mae_ft"] == pytest.approx(1 / 3) and m["within_1ft_pct"] == 100
    df = pd.DataFrame({"obs0": [1.0, 2.0], "obs1": [1.0, 2.0], "obs2": [1.0, 2.0]})
    assert observer_noise_floor(df) == 0


def test_models_beat_baselines(data):
    cfg, _, df = data
    tr, te = TimeBlockSplit(cfg.block_days, cfg.test_every, cfg.embargo_days).split(df["time"])
    y = df["report_ft"].to_numpy()
    mae = {}
    for m in [RuleOfThumb(), GenericPhysics(), LinearModel(), GBTModel(params={**cfg.gbt, "max_iter": 150})]:
        m.fit(df.iloc[tr], y[tr])
        mae[m.name] = metrics(y[te], m.predict(df.iloc[te]))["mae_ft"]
    assert mae["gbt"] < mae["linear"] < mae["generic_physics"]
    assert mae["gbt"] < 0.8
