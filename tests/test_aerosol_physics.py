"""Regression tests for aerosol drag and thermal updrafts in ``src.dynamics``.

Contract covered here:

* ``sphere_drag_rate`` keeps its previous Stokes behaviour when
  ``mean_free_path_m=0`` and applies the Cunningham slip correction to the
  low-Reynolds relaxation rate when a mean free path is supplied.
* ``SpatialWind`` supports ``thermal_updrafts`` entries shaped as
  ``{center_xy_m, radius_m, height_m, speed_m_s}``: a local upward plume
  exists without background wind, its vertical speed is zero at zero height
  above local ground, fades far from the centre, and disappears when the
  list is absent or empty.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dynamics import SpatialWind, sphere_drag_rate  # noqa: E402

RHO_AIR = 0.020        # Martian-like air density, kg/m^3
MU_AIR = 1.2e-5        # Pa s
RHO_PARTICLE = 3000.0  # kg/m^3
SLIP = 1e-9            # m/s, far inside the low-Reynolds regime
MEAN_FREE_PATH = 0.5e-6


def drag(diameter, mean_free_path_m=0.0, slip=SLIP):
    return float(sphere_drag_rate(
        slip, diameter,
        rho_air=RHO_AIR,
        mu_air=MU_AIR,
        rho_particle=RHO_PARTICLE,
        mean_free_path_m=mean_free_path_m,
    ))


def cunningham(diameter, mean_free_path_m):
    knudsen = 2.0 * mean_free_path_m / diameter
    return 1.0 + knudsen * (1.257 + 0.4 * math.exp(-1.1 / knudsen))


class CunninghamDragTests(unittest.TestCase):
    def test_default_path_is_stokes_and_cunningham_reduces_drag(self):
        for diameter in (3e-6, 10e-6):
            without = sphere_drag_rate(
                SLIP, diameter,
                rho_air=RHO_AIR, mu_air=MU_AIR,
                rho_particle=RHO_PARTICLE,
            )
            explicit_zero = sphere_drag_rate(
                SLIP, diameter,
                rho_air=RHO_AIR, mu_air=MU_AIR,
                rho_particle=RHO_PARTICLE,
                mean_free_path_m=0.0,
            )
            np.testing.assert_array_equal(without, explicit_zero)

            stokes = 18.0 * MU_AIR / (RHO_PARTICLE * diameter**2)
            expected = stokes / cunningham(diameter, MEAN_FREE_PATH)
            corrected = drag(diameter, MEAN_FREE_PATH)
            self.assertLess(corrected, float(without))
            self.assertAlmostEqual(corrected, expected, delta=expected * 1e-6)

    def test_smaller_grains_follow_air_more_easily_at_same_path(self):
        small = drag(3e-6, MEAN_FREE_PATH)
        large = drag(10e-6, MEAN_FREE_PATH)
        self.assertGreater(small, large)
        # Cunningham is stronger for the smaller grain, so it narrows the
        # bare inverse-square ratio of (10/3)**2 without reversing the order.
        self.assertGreater(small / large, 1.0)
        self.assertLess(small / large, (10.0 / 3.0) ** 2)


class ThermalUpdraftTests(unittest.TestCase):
    CONFIG = {"thermal_updrafts": [{
        "center_xy_m": [0.0, 0.0],
        "radius_m": 3.0,
        "height_m": 5.0,
        "speed_m_s": 0.3,
    }]}

    def test_local_plume_lifts_without_wind_and_is_zero_at_ground(self):
        positions = np.array([
            [0.0, 0.0, 0.0],    # local ground
            [0.0, 0.0, 2.5],    # inside the plume
            [50.0, 0.0, 2.5],   # far field
        ])
        got = SpatialWind(self.CONFIG, 5).sample(
            positions, 0.0, 0.0, 0.0, 0.0
        )
        np.testing.assert_allclose(got[:, :2], 0.0, atol=1e-12)
        self.assertEqual(float(got[0, 2]), 0.0)
        self.assertGreater(float(got[1, 2]), 0.0)
        self.assertLess(abs(float(got[2, 2])), 1e-9)

        # ground= shifts the local height reference; zero AGL stays calm.
        shifted = SpatialWind(self.CONFIG, 5).sample(
            [[0.0, 0.0, 1.0], [0.0, 0.0, 3.5]],
            0.0, 0.0, 0.0, 1.0,
        )
        self.assertEqual(float(shifted[0, 2]), 0.0)
        self.assertAlmostEqual(float(shifted[1, 2]), float(got[1, 2]),
                               places=12)

    def test_updraft_is_off_when_list_is_absent_or_empty(self):
        positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]])
        absent = SpatialWind({}, 5).sample(positions, 0.0, 0.0, 0.0, 0.0)
        empty = SpatialWind({"thermal_updrafts": []}, 5).sample(
            positions, 0.0, 0.0, 0.0, 0.0
        )
        np.testing.assert_array_equal(absent, np.zeros_like(absent))
        np.testing.assert_array_equal(empty, np.zeros_like(empty))


if __name__ == "__main__":
    unittest.main()
