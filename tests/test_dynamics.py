"""Contract tests for the stage-1 wind and drag core (``src/dynamics.py``).

Only observable API behaviour is pinned here:

* ``SpatialWind(config, seed).sample(positions, time, speed, direction, ground)``
  returns an ``(N, 3)`` array in m/s, with direction in degrees where 0 blows
  toward +X and 90 toward +Y.  An empty config is uniform, unattenuated wind.
* ``sphere_drag_rate(slip_speed, diameter, *, rho_air, mu_air, rho_particle)``
  is the drag acceleration per unit slip speed; it reduces to
  ``18 * mu / (rho_particle * diameter**2)`` at low Reynolds number and is
  zero in vacuum.

These tests intentionally avoid naming config keys that are not part of the
handed-over contract (the contract fixes only the default origin ``[0, 0]``).
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dynamics import ParticleDynamics, SpatialWind, sphere_drag_rate  # noqa: E402


def wind_of(config, positions, time=0.0, speed=0.0, direction=0.0,
            ground=0.0, seed=1234):
    """Construct a fresh field so each assertion sees the same seeded state."""
    return SpatialWind(config, seed).sample(
        positions, time, speed, direction, ground
    )


class SpatialWindDirectionTests(unittest.TestCase):
    def test_empty_config_is_uniform_and_follows_degrees(self):
        positions = np.array([
            [0.0, 0.0, 0.0],
            [3.0, -4.0, 2.0],
            [-100.0, 25.0, -0.5],
            [0.0, 0.0, 500.0],
        ])
        speed = 4.0
        for direction in (0.0, 90.0, 180.0, -90.0, 45.0, 135.0):
            angle = math.radians(direction)
            expected = np.zeros_like(positions)
            expected[:, 0] = speed * math.cos(angle)
            expected[:, 1] = speed * math.sin(angle)
            got = wind_of({}, positions, time=1.7, speed=speed,
                          direction=direction)
            self.assertEqual(got.shape, positions.shape)
            np.testing.assert_allclose(got, expected, atol=1e-12)

        single = wind_of({}, [[1.0, 2.0, 3.0]], speed=2.5, direction=90.0)
        self.assertEqual(single.shape, (1, 3))
        np.testing.assert_allclose(single, [[0.0, 2.5, 0.0]], atol=1e-12)

        # Without turbulence or vortices the field is stationary in time.
        early = wind_of({}, positions, time=0.0, speed=3.0, direction=30.0)
        late = wind_of({}, positions, time=10_000.0, speed=3.0,
                       direction=30.0)
        np.testing.assert_array_equal(early, late)

    def test_gust_boost_decays_with_height_and_return_current_is_broader(self):
        front = {
            "center_xy_m": [0, 0], "along_sigma_m": 2, "speed_boost_m_s": 8,
            "updraft_m_s": 2, "speed_height_m": 2, "return_flow_width_factor": 2,
        }
        points = [[0, 0, 0.25], [0, 0, 4], [2, 0, 1], [-4, 0, 1]]
        wind = wind_of({"gust_fronts": [front]}, points, speed=7)
        self.assertGreater(wind[0, 0], wind[1, 0])
        self.assertGreater(wind[2, 2], 0)
        self.assertAlmostEqual(wind[3, 2], -0.5 * wind[2, 2])


class SpatialWindDecayTests(unittest.TestCase):
    def test_decay_follows_the_rotated_wind_direction(self):
        config = {"decay_length_m": 10.0, "floor_fraction": 0.2}
        speed = 5.0
        positions = np.array([
            [0.0, 0.0, 0.0],    # origin: no attenuation
            [0.0, 10.0, 0.0],   # one decay length downwind (+Y)
            [0.0, 40.0, 0.0],   # four decay lengths downwind
            [10.0, 0.0, 0.0],   # crosswind: no attenuation
            [-10.0, 0.0, 0.0],  # crosswind: no attenuation
            [0.0, -5.0, 0.0],   # upwind: no attenuation
        ])
        scale = lambda distance: 0.2 + 0.8 * math.exp(-distance / 10.0)
        expected_y = np.array([
            speed,
            speed * scale(10.0),
            speed * scale(40.0),
            speed,
            speed,
            speed,
        ])
        got = wind_of(config, positions, speed=speed, direction=90.0)
        np.testing.assert_allclose(got[:, 0], 0.0, atol=1e-12)
        np.testing.assert_allclose(got[:, 1], expected_y, rtol=1e-9,
                                   atol=1e-12)

    def test_floor_fraction_one_disables_decay(self):
        config = {"decay_length_m": 1.0, "floor_fraction": 1.0}
        positions = [[0.0, 0.0, 0.0], [0.0, 1_000.0, 0.0]]
        got = wind_of(config, positions, speed=2.0, direction=90.0)
        np.testing.assert_allclose(got, [[0.0, 2.0, 0.0]] * 2, atol=1e-12)


class SpatialWindShearTests(unittest.TestCase):
    def test_shear_is_height_above_ground_and_floored(self):
        config = {"shear_length_m": 2.0, "shear_floor_fraction": 0.25}
        speed = 8.0
        heights = np.array([0.0, 0.5, 1.0, 2.0, 8.0, 100.0])
        positions = np.zeros((len(heights), 3))
        positions[:, 2] = heights
        got = wind_of(config, positions, speed=speed, direction=0.0)[:, 0]

        self.assertAlmostEqual(got[0], 0.25 * speed, places=9)
        self.assertTrue(np.all(np.diff(got) > 0.0), got)
        self.assertLess(got[3], speed)  # still below the free stream
        self.assertAlmostEqual(got[-1], speed, places=6)

        # ground= shifts the reference plane, not the profile.
        shifted = wind_of(config, [[0.0, 0.0, 1.0], [0.0, 0.0, 3.0],
                                   [0.0, 0.0, 51.0]],
                          speed=speed, ground=1.0)
        reference = wind_of(config, [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0],
                                     [0.0, 0.0, 50.0]],
                            speed=speed)
        np.testing.assert_allclose(shifted, reference, atol=1e-12)


class SpatialWindVortexTests(unittest.TestCase):
    def test_vortex_swirl_is_tangential_with_right_handed_chirality(self):
        # A positive vortex speed rotates counter-clockwise about +Z.
        config = {"vortices": [{
            "center_m": [5.0, 5.0, 2.0],
            "radius_m": 2.0,
            "speed_m_s": 3.0,
        }]}
        center = np.array([5.0, 5.0, 2.0])
        offsets = np.array([
            [2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [-2.0, 0.0, 0.0],
            [0.0, -2.0, 0.0],
            [1.0, 1.0, 0.0],
        ])
        tangents = np.array([
            [0.0, 1.0],
            [-1.0, 0.0],
            [0.0, -1.0],
            [1.0, 0.0],
            [-1.0, 1.0],
        ]) / np.sqrt(2.0)
        got = wind_of(config, center + offsets, speed=0.0, direction=0.0)

        np.testing.assert_allclose(got[:, 2], 0.0, atol=1e-12)
        for offset, tangent, velocity in zip(offsets, tangents, got[:, :2]):
            radial = offset[:2] / np.linalg.norm(offset[:2])
            self.assertAlmostEqual(float(velocity @ radial), 0.0, places=9)
            self.assertGreater(float(velocity @ tangent), 0.0)

    def test_vortex_strength_sign_reverses_swirl(self):
        vortex = {
            "center_m": [0.0, 0.0, 0.0],
            "radius_m": 1.0,
            "speed_m_s": 1.5,
        }
        positions = np.array([
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [-0.5, 0.5, 0.25],
        ])
        forward = wind_of({"vortices": [vortex]}, positions,
                          speed=0.0, direction=0.0)
        backward = wind_of(
            {"vortices": [dict(vortex, speed_m_s=-1.5)]},
            positions, speed=0.0, direction=0.0,
        )
        self.assertGreater(np.max(np.abs(forward)), 0.0)
        np.testing.assert_allclose(backward, -forward, atol=1e-12)


class SpatialWindTurbulenceTests(unittest.TestCase):
    def test_turbulence_is_seeded_and_seed_sensitive(self):
        config = {
            "turbulence_m_s": 0.9,
            "turbulence_length_m": 2.0,
            "turbulence_period_s": 0.8,
        }
        positions = np.random.default_rng(99).uniform(-10.0, 10.0, (32, 3))

        first = wind_of(config, positions, time=0.3, speed=5.0,
                        direction=20.0, seed=7)
        replay = wind_of(config, positions, time=0.3, speed=5.0,
                         direction=20.0, seed=7)
        other_seed = wind_of(config, positions, time=0.3, speed=5.0,
                             direction=20.0, seed=8)
        np.testing.assert_array_equal(first, replay)
        self.assertGreater(float(np.max(np.abs(first - other_seed))), 1e-6)

        turbulent_perturbation = first - wind_of(
            {}, positions, time=0.3, speed=5.0, direction=20.0, seed=7
        )
        self.assertGreater(float(np.max(np.abs(turbulent_perturbation))),
                           1e-6)

        # turbulence_m_s = 0 must restore the unperturbed field exactly.
        quiet = wind_of({"turbulence_m_s": 0.0}, positions, time=0.3,
                        speed=5.0, direction=20.0, seed=7)
        np.testing.assert_array_equal(
            quiet, wind_of({}, positions, time=0.3, speed=5.0,
                           direction=20.0, seed=7)
        )


class SphereDragRateTests(unittest.TestCase):
    RHO_AIR = 0.020   # low-density Martian-like air
    MU_AIR = 1.2e-5
    RHO_PARTICLE = 3000.0

    def drag(self, slip_speed, diameter, **overrides):
        params = {
            "rho_air": self.RHO_AIR,
            "mu_air": self.MU_AIR,
            "rho_particle": self.RHO_PARTICLE,
        }
        params.update(overrides)
        return sphere_drag_rate(slip_speed, diameter, **params)

    def test_low_reynolds_limit_is_stokes(self):
        diameter = 100e-6
        expected = 18.0 * self.MU_AIR / (
            self.RHO_PARTICLE * diameter * diameter
        )
        # slip = 1 nm/s keeps Re ~ 1e-10, far inside the Stokes regime.
        rate = float(self.drag(1e-9, diameter))
        self.assertAlmostEqual(rate, expected, delta=expected * 1e-4)

    def test_stokes_rate_scales_inversely_with_diameter_squared(self):
        diameters = np.array([50e-6, 100e-6, 200e-6])
        rates = self.drag(np.full(3, 1e-9), diameters)
        self.assertEqual(rates.shape, (3,))
        np.testing.assert_allclose(rates[0] / rates[1], 4.0, rtol=1e-4)
        np.testing.assert_allclose(rates[1] / rates[2], 4.0, rtol=1e-4)

    def test_vacuum_has_no_drag(self):
        rates = self.drag(np.array([0.0, 5.0, 50.0]), 200e-6, rho_air=0.0)
        np.testing.assert_array_equal(rates, np.zeros(3))
        self.assertEqual(float(self.drag(12.0, 5e-4, rho_air=0.0)), 0.0)


class GrainLifecycleTests(unittest.TestCase):
    dust = {"origin": [0, 0, 0.4], "spread": [0, 0, 0], "capacity": 48}

    def test_inertia_depends_on_grain_diameter(self):
        fine, coarse = (ParticleDynamics(self.dust, {
            "diameter_um": [diameter, diameter], "gravity_m_s2": 0,
            "initial_airborne_fraction": 1,
        }, 42) for diameter in (100, 500))
        for model in (fine, coarse):
            model.step(0, 0, 0, 1)
            model.step(0.1, 7, 0, 1)
        self.assertGreater(fine.velocity[0, 0], 2 * coarse.velocity[0, 0])
        for model in (fine, coarse):
            peak = model.velocity[0, 0]
            model.step(0.05, 0, 0, 1)
            self.assertGreater(model.velocity[0, 0], 0)
            self.assertLess(model.velocity[0, 0], peak)

    def test_coarse_grains_settle_faster_to_the_local_bed(self):
        def ground(x, y):
            return 2 + 0.16 * x

        fine, coarse = (ParticleDynamics(self.dust, {
            "diameter_um": [diameter, diameter], "initial_airborne_fraction": 1,
        }, 42, ground) for diameter in (100, 500))
        for model in (fine, coarse):
            model.step(0, 0, 0, 1)
            model.step(0.6, 0, 0, 1)
        self.assertEqual(coarse.diagnostics["bed"], 48)
        self.assertGreater(fine.diagnostics["airborne"], 0)
        fine.step(2, 0, 0, 1)
        np.testing.assert_allclose(fine.position[:, 2], 2 + fine.diameter / 2)
        np.testing.assert_array_equal(fine.velocity, np.zeros((48, 3)))

    def test_wind_lifts_settles_and_lifts_same_reservoir(self):
        def run(model):
            model.step(0, 1, 0, 1)
            for speed, seconds in ((1, 0.75), (8, 1), (0, 2.5), (8, 1)):
                for _ in range(round(seconds * 48)):
                    previous = model.diagnostics["airborne"]
                    positions = model.step(1 / 48, speed, 0, 1)
                    row = model.diagnostics
                    self.assertEqual(row["airborne"] + row["bed"], 48)
                    self.assertEqual(len(positions), previous + row["entrained"] - row["deposited"] - row["outflow"])
                    if speed < 2:
                        self.assertEqual(row["entrained"], 0)
                yield dict(model.diagnostics), positions

        cfg = {"entrainment": {"rate_hz": 12}}
        first = list(run(ParticleDynamics(self.dust, cfg, 101)))
        second = list(run(ParticleDynamics(self.dust, cfg, 101)))
        for (a, pos_a), (b, pos_b) in zip(first, second):
            self.assertEqual(a, b)
            np.testing.assert_array_equal(pos_a, pos_b)
        quiet, gust, settled, gust_again = [row["airborne"] for row, _ in first]
        self.assertEqual((quiet, settled), (0, 0))
        self.assertGreater(min(gust, gust_again), 0)

    def test_outflow_returns_a_grain_to_source_bed(self):
        config = {"domain_m": [-0.1, 0.1, -1, 1], "initial_airborne_fraction": 1,
                  "entrainment": {"rate_hz": 0}, "gravity_m_s2": 0}
        model = ParticleDynamics(self.dust, config, 42)
        model.step(0, 5, 0, 1)
        model.step(0.9, 5, 0, 1)
        self.assertEqual(model.diagnostics["outflow"], 48)
        self.assertEqual(model.diagnostics["bed"], 48)
        np.testing.assert_array_equal(model.position[:, :2], np.zeros((48, 2)))


if __name__ == "__main__":
    unittest.main()
