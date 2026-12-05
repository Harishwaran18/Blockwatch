import numpy as np
import pytest

from blockwatch.physics import (
    aperture_power_gain,
    blocked_fraction,
    fresnel_parameter,
    fresnel_radius_m,
    fspl_db,
    knife_edge_power_gain,
    rectangle_power_gain,
    rician_power_gain,
    thermal_noise_dbm,
    wavelength_m,
)


def test_wavelength_and_fspl():
    lam = wavelength_m(28.0)
    assert 0.0106 < lam < 0.0108
    assert fspl_db(1.0, 28.0) == pytest.approx(20 * np.log10(4 * np.pi * 28e9 / 299792458.0))
    assert fspl_db(2.0, 28.0) - fspl_db(1.0, 28.0) == pytest.approx(6.0206, abs=1e-3)


def test_noise_floor():
    assert thermal_noise_dbm(100.0, 7.0) == pytest.approx(-174 + 80 + 7)


def test_fresnel_parameter_sign():
    assert fresnel_parameter(0.0, 10, 10, 0.0107) == 0.0
    assert fresnel_parameter(0.2, 10, 10, 0.0107) > 0
    assert fresnel_parameter(-0.2, 10, 10, 0.0107) < 0
    assert fresnel_radius_m(10, 10, 0.0107) == pytest.approx(np.sqrt(0.0107 * 10 * 10 / 20))


def test_aperture_limits():
    assert 10 * np.log10(aperture_power_gain(5.0, 7.0)) == pytest.approx(0.0, abs=0.3)
    assert 10 * np.log10(aperture_power_gain(1.0, 1.0)) == pytest.approx(0.0, abs=1e-6)
    assert 10 * np.log10(knife_edge_power_gain(0.0)) == pytest.approx(-6.02, abs=0.05)
    assert aperture_power_gain(-1e6, 1e6) < 1e-9


def test_rectangle_limits():
    assert rectangle_power_gain(-0.01, 0.01, -0.01, 0.01) == pytest.approx(1.0, abs=1e-3)
    assert rectangle_power_gain(-1e6, 1e6, -1e6, 1e6) < 1e-9
    assert rectangle_power_gain(20.0, 25.0, 20.0, 25.0) == pytest.approx(1.0, abs=0.05)
    assert rectangle_power_gain(-1.0, 1.0, -3.0, 0.5) < 0.5
    assert rectangle_power_gain(-3.0, 3.0, -8.0, 2.0) < 0.05


def test_blocked_fraction():
    inside = blocked_fraction(np.array([-1.0]), np.array([1.0]), np.array([-1.0]), np.array([1.0]))
    outside = blocked_fraction(np.array([2.0]), np.array([3.0]), np.array([-1.0]), np.array([1.0]))
    assert inside[0] == 1.0
    assert outside[0] == 0.0


def test_rician_unit_mean():
    rng = np.random.default_rng(0)
    gain = rician_power_gain(rng, 2000, 4, 9.0, 18.0, 5.0)
    assert gain.shape == (2000, 4)
    assert np.all(gain > 0)
    assert np.allclose(gain.mean(axis=0), 1.0, atol=0.1)
