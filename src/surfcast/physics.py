"""Linear-wave nearshore transform: dispersion, shoaling, refraction, focusing and depth-limited breaking.

All functions are vectorised: wave parameters are 1-D arrays of length N (one per time step)
and a depth profile is a 1-D array ordered from offshore to the shoreline.
"""
from __future__ import annotations

import numpy as np

from .config import G


def deep_water_wavelength(T):
    return G * np.asarray(T) ** 2 / (2 * np.pi)


def wavelength(h, T):
    """Wavelength in depth h (Fenton & McKee 1990 explicit approximation, error < 1.7%)."""
    L0 = deep_water_wavelength(T)
    return L0 * np.tanh((2 * np.pi * np.asarray(h) / L0) ** 0.75) ** (2 / 3)


def celerities(h, T):
    """Phase speed c and group speed cg in depth h."""
    L = wavelength(h, T)
    k = 2 * np.pi / L
    c = L / T
    kh2 = np.minimum(2 * k * h, 50.0)  # sinh overflow guard: deep water -> n = 1/2
    n = 0.5 * (1 + kh2 / np.sinh(kh2))
    return c, n * c


def shoaling_coefficient(h, T):
    """Ks = sqrt(cg0 / cg): conservation of energy flux toward the shore."""
    _, cg = celerities(h, T)
    cg0 = G * T / (4 * np.pi)
    return np.sqrt(cg0 / cg)


def refraction(h, T, theta0_deg):
    """Snell's law over straight, parallel contours. Returns (Kr, local angle in deg)."""
    c, _ = celerities(h, T)
    c0 = G * T / (2 * np.pi)
    th0 = np.deg2rad(theta0_deg)
    sin_t = np.clip(np.sin(th0) * c / c0, -0.999, 0.999)
    th = np.arcsin(sin_t)
    return np.sqrt(np.cos(th0) / np.cos(th)), np.rad2deg(th)


def focusing_coefficient(curvature, strength=0.06, lo=0.8, hi=1.25):
    """Concave contours (negative depth Laplacian near shore) focus wave energy."""
    return np.clip(1 - strength * curvature, lo, hi)


def transform_profile(H0, T, theta0_deg, depth_profile, curvature=0.0, gamma=0.78):
    """Propagate offshore waves along a depth profile.

    Returns H with shape (N, P): height at each profile point, with depth-limited saturation
    (once a wave has broken it cannot exceed gamma*h or regrow).
    """
    H0 = np.asarray(H0, float)[:, None]
    T = np.asarray(T, float)[:, None]
    th0 = np.clip(np.asarray(theta0_deg, float), -89.0, 89.0)[:, None]
    h = np.clip(np.asarray(depth_profile, float), 0.05, None)[None, :]

    Ks = shoaling_coefficient(h, T)
    Kr, _ = refraction(h, T, th0)
    H = H0 * Ks * Kr * focusing_coefficient(curvature)

    # depth-limited surf zone: the ratio to the breaking limit can only decrease shoreward
    ratio = np.minimum(H, gamma * h) / np.maximum(H, 1e-9)
    return H * np.minimum.accumulate(ratio, axis=1)


def surf_height(H0, T, theta0_deg, depth_profile, curvature=0.0, gamma=0.78, lineup_depth=4.5):
    """Breaking wave height in the lineup (m): the largest height reached in water <= lineup_depth."""
    H = transform_profile(H0, T, theta0_deg, depth_profile, curvature, gamma)
    in_lineup = np.asarray(depth_profile) <= lineup_depth
    if not in_lineup.any():
        raise ValueError("profile never reaches the lineup depth")
    Hb = np.where(in_lineup[None, :], H, 0.0).max(axis=1)
    # swell travelling away from (or parallel to) the coast produces (almost) no surf
    return np.where(np.abs(theta0_deg) >= 89.0, 0.05 * np.asarray(H0), Hb)


def komar_gaughan(H0, T):
    """Generic breaker height with no bathymetry (Komar & Gaughan 1972)."""
    return 0.39 * G ** 0.2 * (np.asarray(T) * np.asarray(H0) ** 2) ** 0.4


def wind_factor(onshore_ms):
    """Onshore wind knocks surf down, light offshore wind holds it up (empirical, small effect)."""
    on = np.asarray(onshore_ms, float)
    return 1 - 0.015 * np.clip(on, 0, None) + 0.01 * np.clip(-on, 0, 8)
