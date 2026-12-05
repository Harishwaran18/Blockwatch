"""Physical layer primitives for 28 GHz blockage modelling.

All functions are vectorised over NumPy arrays and free of global state.

References
----------
* ITU-R P.526, "Propagation by diffraction" (knife-edge / Fresnel integrals).
* G. R. MacCartney, T. S. Rappaport, S. Rangan, GLOBECOM 2017 (20-40 dB human
  blockage depth, residual multipath).
* 3GPP TR 38.901 (path loss, element pattern, Rician K-factor).
"""

from __future__ import annotations

import numpy as np
from scipy.special import fresnel

SPEED_OF_LIGHT = 299_792_458.0
BOLTZMANN_DBM_HZ = -174.0


def wavelength_m(carrier_ghz: float) -> float:
    """Free-space wavelength in metres."""
    return SPEED_OF_LIGHT / (carrier_ghz * 1e9)


def fspl_db(distance_m, carrier_ghz: float):
    """Friis free-space path loss in dB (scalar or array)."""
    d = np.maximum(np.asarray(distance_m, dtype=np.float64), 1e-3)
    return 20.0 * np.log10(4.0 * np.pi * d * carrier_ghz * 1e9 / SPEED_OF_LIGHT)


def thermal_noise_dbm(bandwidth_mhz: float, noise_figure_db: float) -> float:
    """Receiver noise power over ``bandwidth_mhz``."""
    return BOLTZMANN_DBM_HZ + 10.0 * np.log10(bandwidth_mhz * 1e6) + noise_figure_db


def fresnel_parameter(clearance_m, d1_m, d2_m, wavelength: float):
    """Dimensionless Fresnel-Kirchhoff parameter ``v``.

    ``v < 0`` means the obstacle edge is clear of the direct ray; ``v > 0``
    means the ray is obstructed by ``clearance_m`` metres.
    """
    c = np.asarray(clearance_m, dtype=np.float64)
    d1 = np.maximum(np.asarray(d1_m, dtype=np.float64), 1e-3)
    d2 = np.maximum(np.asarray(d2_m, dtype=np.float64), 1e-3)
    return c * np.sqrt(2.0 * (d1 + d2) / (wavelength * d1 * d2))


def _fresnel_interval(v1, v2):
    """``∫_{v1}^{v2} exp(-j pi t^2 / 2) dt`` as ``(real, imag)``."""
    s1, c1 = fresnel(np.asarray(v1, dtype=np.float64))
    s2, c2 = fresnel(np.asarray(v2, dtype=np.float64))
    return c2 - c1, -(s2 - s1)


def rectangle_power_gain(v1, v2, w1, w2):
    """Power gain of a rectangular opaque blocker ``[v1,v2] x [w1,w2]``.

    The unobstructed field is the plane integral minus the integral over the
    blocked rectangle.  With ``I_x`` and ``I_y`` the 1-D Fresnel integrals over
    each interval and a free-space normaliser of ``(1-j)^2``,

        E = 1 - (j/2) I_x I_y,

    which tends to one for a small rectangle and to zero when the rectangle
    covers the plane.  This is the separable 2-D Fresnel aperture model used
    for the blocker channel.
    """
    ixr, ixi = _fresnel_interval(v1, v2)
    iyr, iyi = _fresnel_interval(w1, w2)
    pr = ixr * iyr - ixi * iyi
    pi = ixr * iyi + ixi * iyr
    return np.clip((1.0 + 0.5 * pi) ** 2 + (0.5 * pr) ** 2, 1e-12, 4.0)


def aperture_field(v1, v2):
    """Normalised field past an infinite opaque strip ``[v1, v2]``.

    The unobstructed aperture is the complement of ``[v1, v2]`` in one
    transverse dimension.  Integrating the Fresnel kernel over it and
    normalising by the free-space integral (``1 - j``) gives

        E = 1 - (1+j)/2 * [(C(v2)-C(v1)) - j (S(v2)-S(v1))],

    with ``E = 1`` when the strip is empty and ``E = 0`` when it covers the
    whole line.  Returns the complex field as ``(real, imag)``.
    """
    ixr, ixi = _fresnel_interval(v1, v2)
    # I_y = 1 - j for an infinitely tall strip.
    pr = ixr + ixi
    pi = ixi - ixr
    return 1.0 + 0.5 * pi, -0.5 * pr


def aperture_power_gain(v1, v2):
    """Power gain ``|E|^2`` of an infinite opaque strip ``[v1, v2]``.

    ``v1`` and ``v2`` are the Fresnel-scaled edges of the *blocked* interval,
    ordered ``v1 <= v2``.  A vanishing strip gives 0 dB; a strip covering the
    whole line gives ``-inf`` dB.  Values slightly above one (up to +6 dB)
    are physical: removing a destructively interfering Fresnel zone can
    enhance the field.
    """
    re, im = aperture_field(v1, v2)
    return np.clip(re * re + im * im, 1e-12, 4.0)


def knife_edge_power_gain(v):
    """Power gain of a single knife edge (blocked half-plane ``[v, +inf)``)."""
    return aperture_power_gain(v, np.full_like(np.asarray(v, dtype=np.float64), np.inf))


def blocked_fraction(u1, u2, w1, w2):
    """Fraction of the ray cross-section covered (1.0 means fully inside)."""
    inside_u = (u1 <= 0.0) & (u2 >= 0.0)
    inside_w = (w1 <= 0.0) & (w2 >= 0.0)
    return (inside_u & inside_w).astype(np.float64)


def fresnel_radius_m(d1_m, d2_m, wavelength: float):
    """First Fresnel-zone radius at the obstacle plane."""
    d1 = np.maximum(np.asarray(d1_m, dtype=np.float64), 1e-3)
    d2 = np.maximum(np.asarray(d2_m, dtype=np.float64), 1e-3)
    return np.sqrt(wavelength * d1 * d2 / (d1 + d2))


def element_pattern_db(theta_deg, max_atten_db: float = 30.0, hpbw_deg: float = 65.0):
    """3GPP TR 38.901-style element pattern (azimuth cut)."""
    theta = np.asarray(theta_deg, dtype=np.float64)
    return -np.minimum(12.0 * (theta / hpbw_deg) ** 2, max_atten_db)


def array_factor_db(theta_deg, steer_deg, n_elem: int, spacing_lambda: float = 0.5):
    """Normalised uniform-linear-array factor in dB (peak 0 dB)."""
    u = np.sin(np.deg2rad(theta_deg))
    u0 = np.sin(np.deg2rad(steer_deg))
    psi = np.pi * spacing_lambda * (u - u0)
    # sinc-like Dirichlet kernel; guard the 0/0 limit.
    num = np.sin(n_elem * psi)
    den = n_elem * np.sin(psi)
    af = np.where(np.abs(den) < 1e-9, 1.0, num / np.where(np.abs(den) < 1e-9, 1.0, den))
    return 20.0 * np.log10(np.clip(np.abs(af), 1e-6, 1.0))


def rician_power_gain(
    rng: np.random.Generator,
    n_samples: int,
    n_streams: int,
    k_factor_db: float,
    coherence_ms: float,
    sample_period_ms: float,
) -> np.ndarray:
    """Time-correlated Rician power gain with unit mean, shape (T, S)."""
    k_lin = 10.0 ** (k_factor_db / 10.0)
    rho = float(np.exp(-sample_period_ms / max(coherence_ms, 1e-3)))
    sigma = np.sqrt(0.5 * (1.0 - rho * rho))
    shape = (n_samples + 64, n_streams)
    noise = rng.normal(0.0, sigma, size=shape) + 1j * rng.normal(0.0, sigma, size=shape)
    out = np.empty_like(noise)
    state = (rng.normal(size=n_streams) + 1j * rng.normal(size=n_streams)) * 0.5
    for i in range(shape[0]):
        state = rho * state + noise[i]
        out[i] = state
    diffuse = out[64:]
    los = np.sqrt(k_lin / (k_lin + 1.0))
    gain = np.abs(los + np.sqrt(1.0 / (k_lin + 1.0)) * diffuse) ** 2
    return gain / np.maximum(gain.mean(axis=0, keepdims=True), 1e-9)
