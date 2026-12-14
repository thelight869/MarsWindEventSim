"""Regression tests for the optional aloft wind and lofted diagnostics.

Contract:
* ``field.aloft_wind`` adds a horizontal wind that is zero at
  ground-relative height <= ``base_height_m``, reaches ``speed_m_s`` at
  ``base_height_m + transition_m`` and blends with smoothstep in between.
* It is an addition to the prescribed surface wind and follows ``direction``.
* ``ParticleDynamics`` reports ``diagnostics["lofted"]`` only when
  ``loft_height_m`` is configured.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dynamics import ParticleDynamics, SpatialWind  # noqa: E402

ALOFT = {
    "speed_m_s": 2.4,
    "base_height_m": 1.7,
    "transition_m": 3.2,
}


class AloftWindTests(unittest.TestCase):
    def test_profile_is_ground_relative_and_follows_direction(self):
        heights = np.array([0.0, 1.7, 3.3, 4.9, 10.0])
        ground = 100.0
        points = np.column_stack([
            np.zeros(len(heights)), np.zeros(len(heights)), ground + heights,
        ])
        wind = SpatialWind({"aloft_wind": ALOFT}, 4).sample(
            points, 0.0, 0.0, 90.0, ground
        )
        np.testing.assert_allclose(wind[:, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(
            wind[:, 1], [0.0, 0.0, 1.2, 2.4, 2.4], atol=1e-12
        )
        np.testing.assert_allclose(wind[:, 2], 0.0, atol=1e-12)

        along_x = SpatialWind({"aloft_wind": ALOFT}, 4).sample(
            [[0.0, 0.0, 6.0]], 0.0, 0.0, 0.0
        )
        np.testing.assert_allclose(along_x, [[2.4, 0.0, 0.0]], atol=1e-12)

    def test_aloft_wind_adds_to_surface_wind_and_is_absent_by_default(self):
        config = {"aloft_wind": ALOFT}
        surface = SpatialWind(config, 4).sample(
            [[0.0, 0.0, 0.0]], 0.0, 1.0, 90.0
        )
        high = SpatialWind(config, 4).sample(
            [[0.0, 0.0, 6.0]], 0.0, 1.0, 90.0
        )
        np.testing.assert_allclose(surface, [[0.0, 1.0, 0.0]], atol=1e-12)
        np.testing.assert_allclose(high, [[0.0, 3.4, 0.0]], atol=1e-12)

        plain = SpatialWind({}, 4).sample(
            [[0.0, 0.0, 6.0]], 0.0, 0.0, 90.0
        )
        np.testing.assert_array_equal(plain, np.zeros((1, 3)))


class LoftedDiagnosticTests(unittest.TestCase):
    DUST = {"capacity": 4, "origin": [0.0, 0.0, 2.0],
            "spread": [0.0, 0.0, 0.0]}
    DYNAMICS = {"diameter_um": [100, 200], "initial_airborne_fraction": 1.0,
                "field": {}}

    def test_lofted_count_appears_only_with_loft_height(self):
        lofted = ParticleDynamics(
            self.DUST, {**self.DYNAMICS, "loft_height_m": 1.0}, 7
        )
        positions = lofted.step(0.0, 0.0, 0.0, 1.0)
        diagnostics = lofted.diagnostics
        self.assertEqual(positions.shape, (4, 3))
        self.assertIn("lofted", diagnostics)
        self.assertEqual(diagnostics["lofted"], 4)
        self.assertEqual(diagnostics["lofted"], diagnostics["airborne"])
        self.assertGreaterEqual(diagnostics["max_height_m"], 1.0)

        plain = ParticleDynamics(self.DUST, self.DYNAMICS, 7)
        plain.step(0.0, 0.0, 0.0, 1.0)
        self.assertNotIn("lofted", plain.diagnostics)
        self.assertNotIn("max_height_m", plain.diagnostics)


if __name__ == "__main__":
    unittest.main()
