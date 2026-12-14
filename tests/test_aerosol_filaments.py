"""Regression tests for velocity-aligned aerosol filaments in ``src/aerosol``.

The camera below is the one used by ``tests/test_aerosol_optics.py``: it looks
toward +Y with +Z up, so world +X projects to screen horizontal.

Filament isolation uses ``parcel_optical_depth = 0`` (the existing base-fog
peak); the optional ``filaments.peak_optical_depth`` still renders streaks.
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.aerosol import AerosolOptics  # noqa: E402

CAMERA = {
    "width": 60,
    "height": 36,
    "position": [0, 0, 1],
    "target": [0, 10, 1],
    "hfov": 60,
}
DEPTH = np.full((36, 60), 20.0)
PARCEL = np.array([[0.0, 6.0, 1.0]])
SCALES = [1.0]
FILAMENTS = {"length_m": 0.30, "width_m": 0.04, "peak_optical_depth": 0.2}


def optics(parcel_peak, filament_peak=0.2):
    return AerosolOptics(CAMERA, {
        "sample_divisor": 1,
        "parcel_sigma_m": [0.08, 0.08, 0.2],
        "parcel_optical_depth": parcel_peak,
        "scatter_rgb": [184, 132, 98],
        "filaments": dict(FILAMENTS, peak_optical_depth=filament_peak),
    })


def axis_ratio(image):
    """sqrt(major/second-moment variance) of nonnegative optical depth."""
    total = float(image.sum())
    if total <= 0:
        return 0.0
    rows, columns = np.indices(image.shape)
    x = (image * columns).sum() / total
    y = (image * rows).sum() / total
    var_x = (image * (columns - x) ** 2).sum() / total
    var_y = (image * (rows - y) ** 2).sum() / total
    return math.sqrt(float(var_x / var_y)) if var_y > 0 else math.inf


class AerosolFilamentTests(unittest.TestCase):
    def test_no_velocity_or_zero_horizontal_velocity_adds_no_filament(self):
        field = optics(0.0)
        still = field.opacity(PARCEL, SCALES, DEPTH)
        zero = field.opacity(PARCEL, SCALES, DEPTH, [[0.0, 0.0, 0.0]])
        vertical = field.opacity(PARCEL, SCALES, DEPTH, [[0.0, 0.0, 10.0]])
        np.testing.assert_array_equal(still, np.zeros((36, 60), np.float64))
        np.testing.assert_array_equal(zero, still)
        np.testing.assert_array_equal(vertical, still)

    def test_plus_x_velocity_forms_a_horizontal_filament(self):
        field = optics(0.0)
        opacity = field.opacity(PARCEL, SCALES, DEPTH, [[20.0, 0.0, 0.0]])
        self.assertGreater(float(opacity.max()), 0.0)
        self.assertGreater(axis_ratio(opacity), 3.0)

    def test_fast_filament_has_a_larger_axis_ratio_than_baseline(self):
        field = optics(0.11)
        baseline = field.opacity(PARCEL, SCALES, DEPTH)
        slow = field.opacity(PARCEL, SCALES, DEPTH, [[1.0, 0.0, 0.0]])
        fast = field.opacity(PARCEL, SCALES, DEPTH, [[20.0, 0.0, 0.0]])
        baseline_ratio = axis_ratio(baseline)
        self.assertGreater(axis_ratio(fast), axis_ratio(slow))
        self.assertGreater(axis_ratio(fast), 2.0 * baseline_ratio)


if __name__ == "__main__":
    unittest.main()
