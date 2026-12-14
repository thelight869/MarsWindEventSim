"""Tests for the NumPy dust/wind core (``src/wind.py``) and experiment matrix."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.wind import Dust, wind_at  # noqa: E402  (path setup must run first)


def make_config(**overrides):
    config = {
        "origin": [0.0, 0.0, 0.4],
        "spread": [1.5, 1.0, 0.4],
        "lifetime": [0.8, 2.2],
        "capacity": 900,
        "diffusion": 0.18,
    }
    config.update(overrides)
    return config


class DustConfigTests(unittest.TestCase):
    def test_default_config_bounds_emission_box(self):
        dust = Dust({}, seed=42)
        positions = dust.step(0.1, 0.0, 0.0, 1.0)
        self.assertEqual(positions.shape, (900, 3))
        self.assertTrue(np.all(positions[:, 2] >= 0.0))
        self.assertTrue(np.all(np.abs(positions[:, 0]) <= 1.5 + 1e-12))
        self.assertTrue(np.all(np.abs(positions[:, 1]) <= 1.0 + 1e-12))
        self.assertTrue(np.all(positions[:, 2] <= 0.8 + 1e-12))

    def test_invalid_config_raises(self):
        with self.assertRaises(ValueError):
            Dust({"spread": [-1.0, 1.0, 0.4]}, 0)
        with self.assertRaises(ValueError):
            Dust({"lifetime": [2.0, 1.0]}, 0)
        with self.assertRaises(ValueError):
            Dust({"capacity": -1}, 0)
        with self.assertRaises(ValueError):
            Dust({"diffusion": -0.1}, 0)


class DustStepTests(unittest.TestCase):
    def test_same_seed_replays_identical_frames(self):
        def run(seed):
            dust = Dust(make_config(), seed)
            frames = []
            for index in range(20):
                concentration = 0.4 + 0.5 * (index % 3) / 2.0
                frames.append(dust.step(0.1, 2.0, 45.0, concentration))
            return frames

        first_run = run(7)
        second_run = run(7)
        other_run = run(8)
        for expected, actual in zip(first_run, second_run):
            np.testing.assert_array_equal(expected, actual)
        self.assertFalse(np.array_equal(first_run[-1], other_run[-1]))

    def test_concentration_sets_particle_count(self):
        dust = Dust(make_config(), 3)
        for concentration, expected in (
            (0.0, 0),
            (0.3, 270),
            (0.5, 450),
            (1.0, 900),
        ):
            frame = dust.step(0.1, 2.0, 30.0, concentration)
            self.assertEqual(frame.shape, (expected, 3))
        self.assertEqual(dust.step(0.1, 0.0, 120.0, 0.2).shape, (180, 3))

    def test_capacity_caps_particles(self):
        dust = Dust(make_config(capacity=50), 1)
        self.assertEqual(dust.step(0.1, 4.0, 0.0, 1.0).shape, (50, 3))

    def test_zero_concentration_empties_cloud(self):
        dust = Dust(make_config(), 4)
        self.assertEqual(dust.step(0.1, 2.0, 0.0, 1.0).shape, (900, 3))
        self.assertEqual(dust.step(0.1, 2.0, 0.0, 0.0).shape, (0, 3))
        self.assertEqual(dust.step(0.1, 2.0, 0.0, 0.0).shape, (0, 3))

    def test_zero_speed_freezes_particles_at_constant_concentration(self):
        dust = Dust(make_config(), 11)
        first = dust.step(0.1, 0.0, 0.0, 0.6)
        for _ in range(5):
            np.testing.assert_array_equal(dust.step(0.1, 0.0, 0.0, 0.6), first)

    def test_wind_stop_freezes_current_particles(self):
        dust = Dust(make_config(diffusion=0.0), 5)
        dust.step(0.1, 0.0, 0.0, 0.8)
        for _ in range(10):
            dust.step(0.1, 3.0, 0.0, 0.8)
        frozen = dust.step(0.1, 0.0, 0.0, 0.8)
        for _ in range(5):
            np.testing.assert_array_equal(dust.step(0.1, 0.0, 0.0, 0.8), frozen)

    def test_rest_steps_do_not_advance_random_stream(self):
        config = make_config(diffusion=0.0, lifetime=[10.0, 10.0], capacity=32)
        rested = Dust(config, 4)
        for _ in range(4):
            rested.step(0.1, 0.0, 0.0, 1.0)
        after_rest = rested.step(0.1, 2.0, 0.0, 1.0)

        direct = Dust(config, 4)
        direct_first = direct.step(0.1, 2.0, 0.0, 1.0)

        np.testing.assert_array_equal(after_rest, direct_first)

    def test_motion_follows_direction_convention(self):
        config = make_config(diffusion=0.0, lifetime=[10.0, 10.0], capacity=10)
        along_x = Dust(config, 1)
        x_before = along_x.step(0.1, 0.0, 0.0, 1.0)
        x_after = along_x.step(0.2, 2.0, 0.0, 1.0)
        np.testing.assert_allclose(x_after - x_before, np.tile([0.4, 0.0, 0.0], (len(x_before), 1)), atol=1e-12)

        along_y = Dust(config, 1)
        y_before = along_y.step(0.1, 0.0, 0.0, 1.0)
        y_after = along_y.step(0.2, 2.0, 90.0, 1.0)
        np.testing.assert_allclose(y_after - y_before, np.tile([0.0, 0.4, 0.0], (len(y_before), 1)), atol=1e-12)

    def test_step_inputs_can_change_between_calls(self):
        config = make_config(diffusion=0.0, lifetime=[10.0, 10.0], capacity=20)
        dust = Dust(config, 2)
        dust.step(0.1, 0.0, 0.0, 1.0)
        frame_1 = dust.step(0.1, 1.0, 0.0, 1.0)
        frame_2 = dust.step(0.1, 4.0, 0.0, 1.0)
        np.testing.assert_allclose(frame_2 - frame_1, np.tile([0.4, 0.0, 0.0], (len(frame_1), 1)), atol=1e-12)
        frame_3 = dust.step(0.1, 4.0, 90.0, 1.0)
        np.testing.assert_allclose(frame_3 - frame_2, np.tile([0.0, 0.4, 0.0], (len(frame_2), 1)), atol=1e-12)

    def test_short_lifetime_recycles_particles_at_emitter(self):
        config = make_config(diffusion=0.0, lifetime=[0.05, 0.05], capacity=64)
        dust = Dust(config, 9)
        frames = [dust.step(0.1, 6.0, 0.0, 1.0) for _ in range(5)]
        for frame in frames:
            self.assertEqual(frame.shape, (64, 3))
            self.assertTrue(np.all(np.abs(frame[:, 0]) <= 1.5 + 1e-12))
        self.assertFalse(np.array_equal(frames[0], frames[1]))

    def test_continuous_wind_moves_and_recycles(self):
        dust = Dust(make_config(), 21)
        first = dust.step(0.1, 3.0, 0.0, 1.0)
        last = first
        for _ in range(30):
            last = dust.step(0.1, 3.0, 0.0, 1.0)
        self.assertEqual(last.shape, (900, 3))
        self.assertTrue(np.all(np.isfinite(last)))
        self.assertGreater(float(np.mean(last[:, 0])), float(np.mean(first[:, 0])))

    def test_positions_stay_above_ground(self):
        dust = Dust(make_config(diffusion=2.0), 33)
        frame = dust.step(0.1, 1.0, 30.0, 1.0)
        for _ in range(50):
            frame = dust.step(0.1, 1.0, 30.0, 1.0)
        self.assertTrue(np.all(frame[:, 2] >= 0.0))

    def test_invalid_step_arguments_raise(self):
        dust = Dust({}, 0)
        with self.assertRaises(ValueError):
            dust.step(-0.1, 1.0, 0.0, 0.5)
        with self.assertRaises(ValueError):
            dust.step(0.1, -1.0, 0.0, 0.5)
        with self.assertRaises(ValueError):
            dust.step(0.1, 1.0, 0.0, 1.5)
        with self.assertRaises(ValueError):
            dust.step(0.1, 1.0, 0.0, -0.1)
        with self.assertRaises(ValueError):
            dust.step(0.1, float("nan"), 0.0, 0.5)


class WindAtTests(unittest.TestCase):
    def setUp(self):
        self.schedule = [
            {
                "time": 0.0,
                "speed": 0.0,
                "direction": 0.0,
                "concentration": 0.2,
                "linear": False,
            },
            {
                "time": 1.0,
                "speed": 6.0,
                "direction": 0.0,
                "concentration": 1.0,
                "linear": True,
            },
            {
                "time": 2.0,
                "speed": 3.0,
                "direction": 90.0,
                "concentration": 0.4,
                "linear": True,
            },
        ]

    def test_clamps_outside_schedule(self):
        self.assertEqual(wind_at(self.schedule, -5.0), (0.0, 0.0, 0.2))
        self.assertEqual(wind_at(self.schedule, 10.0), (3.0, 90.0, 0.4))

    def test_step_segment_holds_until_next_node(self):
        self.assertEqual(wind_at(self.schedule, 0.5), (0.0, 0.0, 0.2))
        self.assertEqual(wind_at(self.schedule, 0.999), (0.0, 0.0, 0.2))

    def test_exact_node_time_returns_node_values(self):
        self.assertEqual(wind_at(self.schedule, 0.0), (0.0, 0.0, 0.2))
        self.assertEqual(wind_at(self.schedule, 1.0), (6.0, 0.0, 1.0))
        self.assertEqual(wind_at(self.schedule, 2.0), (3.0, 90.0, 0.4))

    def test_linear_segment_interpolates(self):
        speed, direction, concentration = wind_at(self.schedule, 1.5)
        self.assertAlmostEqual(speed, 4.5)
        self.assertAlmostEqual(direction, 45.0)
        self.assertAlmostEqual(concentration, 0.7)

    def test_direction_uses_shortest_circular_arc(self):
        schedule = [
            {
                "time": 0.0,
                "speed": 1.0,
                "direction": 350.0,
                "concentration": 1.0,
                "linear": True,
            },
            {
                "time": 2.0,
                "speed": 1.0,
                "direction": 10.0,
                "concentration": 1.0,
                "linear": False,
            },
        ]
        _, direction, _ = wind_at(schedule, 1.0)
        wrapped = ((direction - 0.0 + 180.0) % 360.0) - 180.0
        self.assertAlmostEqual(wrapped, 0.0, places=9)

        tie = [
            schedule[0] | {"direction": 0.0},
            schedule[1] | {"direction": 180.0},
        ]
        self.assertAlmostEqual(wind_at(tie, 1.0)[1], 90.0)

    def test_single_node_schedule_is_constant(self):
        schedule = [
            {
                "time": 0.0,
                "speed": 2.0,
                "direction": 270.0,
                "concentration": 0.5,
                "linear": False,
            }
        ]
        for time in (-1.0, 0.0, 5.0):
            self.assertEqual(wind_at(schedule, time), (2.0, 270.0, 0.5))

    def test_invalid_schedules_raise(self):
        with self.assertRaises(ValueError):
            wind_at([], 0.0)

        duplicate = [
            {
                "time": 0.0,
                "speed": 1.0,
                "direction": 0.0,
                "concentration": 1.0,
                "linear": False,
            },
            {
                "time": 0.0,
                "speed": 2.0,
                "direction": 0.0,
                "concentration": 1.0,
                "linear": False,
            },
        ]
        with self.assertRaises(ValueError):
            wind_at(duplicate, 0.0)

        with self.assertRaises(ValueError):
            wind_at(
                [{"time": 0.0, "speed": 1.0, "direction": 0.0}],
                0.0,
            )
        with self.assertRaises(ValueError):
            wind_at(
                [
                    {
                        "time": 0.0,
                        "speed": 1.0,
                        "direction": 0.0,
                        "concentration": 2.0,
                    }
                ],
                0.0,
            )
        with self.assertRaises(ValueError):
            wind_at(
                [
                    {
                        "time": 0.0,
                        "speed": -1.0,
                        "direction": 0.0,
                        "concentration": 1.0,
                    }
                ],
                0.0,
            )


class ExperimentsFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "configs" / "experiments.json"
        with cls.path.open(encoding="utf-8") as handle:
            cls.config = json.load(handle)

    def test_file_is_object_with_eight_experiments(self):
        self.assertIsInstance(self.config, dict)
        experiments = self.config["experiments"]
        self.assertIsInstance(experiments, list)
        self.assertEqual(len(experiments), 8)
        names = [experiment["name"] for experiment in experiments]
        self.assertEqual(len(set(names)), 8)

    def test_shared_metadata(self):
        for experiment in self.config["experiments"]:
            self.assertEqual(
                set(experiment), {"name", "seed", "seconds", "schedule"}
            )
            self.assertIsInstance(experiment["name"], str)
            self.assertTrue(experiment["name"])
            self.assertEqual(experiment["seed"], 42)
            self.assertEqual(experiment["seconds"], 3.0)
            self.assertTrue(experiment["schedule"])
            self.assertEqual(experiment["schedule"][0]["time"], 0.0)
            self.assertLessEqual(experiment["schedule"][-1]["time"], 3.0)

    def test_schedules_are_well_formed(self):
        for experiment in self.config["experiments"]:
            schedule = experiment["schedule"]
            times = [node["time"] for node in schedule]
            self.assertEqual(times, sorted(times))
            for earlier, later in zip(times, times[1:]):
                self.assertLess(earlier, later)
            for node in schedule:
                self.assertEqual(
                    set(node),
                    {"time", "speed", "direction", "concentration", "linear"},
                )
                self.assertIsInstance(node["linear"], bool)
                self.assertGreaterEqual(node["speed"], 0.0)
                self.assertGreaterEqual(node["concentration"], 0.0)
                self.assertLessEqual(node["concentration"], 1.0)
                for key in ("time", "speed", "direction", "concentration"):
                    self.assertTrue(math.isfinite(node[key]))

    def test_requested_scenarios_are_present(self):
        experiments = self.config["experiments"]

        def speeds(experiment):
            return [node["speed"] for node in experiment["schedule"]]

        def endpoints(experiment):
            schedule = experiment["schedule"]
            return schedule[0], schedule[-1]

        self.assertTrue(any(all(value == 0.0 for value in speeds(e)) for e in experiments))
        self.assertTrue(any(all(value == 1.0 for value in speeds(e)) for e in experiments))
        self.assertTrue(any(all(value == 3.0 for value in speeds(e)) for e in experiments))
        self.assertTrue(any(all(value == 6.0 for value in speeds(e)) for e in experiments))

        self.assertTrue(
            any(
                first["speed"] == 1.0
                and last["speed"] == 6.0
                and first["linear"] is False
                for first, last in map(endpoints, experiments)
            )
        )
        self.assertTrue(
            any(
                first["speed"] == 6.0
                and last["speed"] == 1.0
                and first["linear"] is True
                for first, last in map(endpoints, experiments)
            )
        )
        self.assertTrue(
            any(
                abs(first["direction"] - 0.0) < 1e-12
                and abs(last["direction"] - 180.0) < 1e-12
                and first["linear"] is False
                for first, last in map(endpoints, experiments)
            )
        )
        self.assertTrue(
            any(
                first["speed"] == 3.0
                and last["speed"] == 3.0
                and first["concentration"] != last["concentration"]
                for first, last in map(endpoints, experiments)
            )
        )


class ExperimentRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "configs" / "experiments.json").open(encoding="utf-8") as handle:
            cls.config = json.load(handle)

    def test_every_experiment_runs_for_three_seconds(self):
        dt = 0.1
        for experiment in self.config["experiments"]:
            with self.subTest(name=experiment["name"]):
                dust = Dust({}, experiment["seed"])
                schedule = experiment["schedule"]
                frames = []
                for index in range(30):
                    time = index * dt
                    speed, direction, concentration = wind_at(schedule, time)
                    expected = int(round(900 * concentration))
                    frame = dust.step(dt, speed, direction, concentration)
                    self.assertEqual(frame.shape, (expected, 3))
                    self.assertTrue(np.all(np.isfinite(frame)))
                    self.assertTrue(np.all(frame[:, 2] >= 0.0))
                    frames.append(frame)

                self.assertEqual(len(frames), 30)
                if all(node["speed"] == 0.0 for node in schedule):
                    for frame in frames[1:]:
                        np.testing.assert_array_equal(frame, frames[0])
                else:
                    self.assertFalse(np.array_equal(frames[0], frames[-1]))


if __name__ == "__main__":
    unittest.main()
