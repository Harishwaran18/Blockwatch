"""Beam codebooks and per-path beam gains."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .physics import array_factor_db, element_pattern_db


@dataclass(frozen=True)
class Codebook:
    """A one-dimensional (azimuth) DFT codebook for a uniform linear array.

    Attributes
    ----------
    steer_deg:
        Steering angle of every beam, shape ``(n_beams,)``, degrees off
        boresight.
    n_elem:
        Number of antenna elements.  Peak array gain is ``10 log10(n_elem)``.
    element_gain_dbi:
        Per-element gain.  The total peak gain is ``element_gain_dbi +
        10 log10(n_elem)``.
    """

    steer_deg: np.ndarray
    n_elem: int
    element_gain_dbi: float = 5.0

    @property
    def n_beams(self) -> int:
        return int(self.steer_deg.size)

    @property
    def peak_gain_dbi(self) -> float:
        return self.element_gain_dbi + 10.0 * np.log10(self.n_elem)

    def gains_dbi(self, angles_deg) -> np.ndarray:
        """Gain of every beam toward every angle, shape ``(n_beams, n_angles)``."""
        angles = np.atleast_1d(np.asarray(angles_deg, dtype=np.float64))
        elem = element_pattern_db(angles - self.steer_deg.mean())
        gains = np.empty((self.n_beams, angles.size), dtype=np.float64)
        for k, steer in enumerate(self.steer_deg):
            gains[k] = (
                self.element_gain_dbi
                + 10.0 * np.log10(self.n_elem)
                + array_factor_db(angles, steer, self.n_elem)
                + 0.0 * elem
            )
        return gains

    def best_beam(self, angle_deg: float) -> int:
        return int(np.argmax(self.gains_dbi([angle_deg])[:, 0]))


def make_codebook(
    n_beams: int = 16,
    sector_deg: float = 120.0,
    boresight_deg: float = 0.0,
    n_elem: int | None = None,
    element_gain_dbi: float = 5.0,
) -> Codebook:
    """Build a DFT codebook spanning ``sector_deg`` around ``boresight_deg``."""
    if n_beams < 2:
        raise ValueError("n_beams must be >= 2")
    if n_elem is None:
        n_elem = max(2, n_beams // 2)
    steer = np.linspace(-sector_deg / 2.0, sector_deg / 2.0, n_beams) + boresight_deg
    return Codebook(steer_deg=steer, n_elem=int(n_elem), element_gain_dbi=element_gain_dbi)


def azimuth_deg(vec_xy) -> np.ndarray:
    """Azimuth of a 2-D vector relative to +x, degrees in (-180, 180]."""
    v = np.asarray(vec_xy, dtype=np.float64)
    return np.rad2deg(np.arctan2(v[..., 1], v[..., 0]))
