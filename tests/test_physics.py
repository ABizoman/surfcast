import numpy as np
import pytest

from surfcast import physics


def test_wavelength_limits():
    T = 10.0
    L0 = physics.deep_water_wavelength(T)
    assert physics.wavelength(1000.0, T) == pytest.approx(L0, rel=1e-3)          # deep water
    h = 0.5                                                                    # shallow: L ~ T sqrt(g h)
    assert physics.wavelength(h, T) == pytest.approx(T * np.sqrt(9.81 * h), rel=0.03)


def test_shoaling_is_one_in_deep_water_and_dips_then_grows():
    T = 10.0
    assert physics.shoaling_coefficient(500.0, T) == pytest.approx(1.0, abs=1e-3)
    ks = physics.shoaling_coefficient(np.array([60.0, 25.0, 2.0]), T)
    assert ks[1] < 1.0 < ks[2]                                                 # classic Ks minimum ~0.91


def test_refraction_turns_waves_toward_shore():
    Kr, th = physics.refraction(np.array([2.0]), 10.0, 30.0)
    assert abs(th[0]) < 30.0 and Kr[0] < 1.0
    Kr0, _ = physics.refraction(np.array([2.0]), 10.0, 0.0)
    assert Kr0[0] == pytest.approx(1.0)


def test_breaking_is_depth_limited_and_never_regrows():
    h = np.linspace(20, 0.5, 400)
    H = physics.transform_profile([3.0], [12.0], [0.0], h, gamma=0.78)[0]
    assert np.all(H <= 0.78 * h + 1e-9)
    broken = np.flatnonzero(H >= 0.78 * h - 1e-6)
    after = H[broken[0]:]
    assert np.all(np.diff(after) <= 1e-9)                                     # monotone decay after breaking


def test_surf_height_saturates_with_big_swell():
    h = np.linspace(40, 0.3, 800)
    small, big, huge = physics.surf_height(np.array([1.0, 4.0, 8.0]), np.full(3, 12.0), np.zeros(3), h,
                                           lineup_depth=4.5)
    assert small < big
    assert huge == pytest.approx(big, rel=0.05)                               # lineup cap: 0.78 * 4.5 m
    assert big <= 0.78 * 4.5 + 1e-6


def test_swell_from_behind_coast_gives_no_surf():
    h = np.linspace(40, 0.3, 200)
    assert physics.surf_height(np.array([3.0]), np.array([12.0]), np.array([120.0]), h)[0] < 0.2
