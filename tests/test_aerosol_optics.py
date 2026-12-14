import unittest

import numpy as np

from src.aerosol import AerosolOptics


class AerosolOpticsTests(unittest.TestCase):
    def setUp(self):
        camera = {"width": 60, "height": 36, "position": [0, 0, 1], "target": [0, 10, 1], "hfov": 60}
        self.optics = AerosolOptics(camera, {"sample_divisor": 1, "parcel_sigma_m": [0.5, 0.25, 0.2],
                                             "parcel_optical_depth": 0.11, "scatter_rgb": [184, 132, 98]})
        self.parcel = np.array([[0, 6, 1]])
        self.depth = np.full((36, 60), 20.0)

    def test_geometry_in_front_blocks_the_dust(self):
        self.depth[:, :30] = 2
        opacity = self.optics.opacity(self.parcel, [1], self.depth)
        self.assertTrue(np.any(opacity[:, 30:] > 0))
        self.assertFalse(np.any(opacity[:, :30]))

    def test_optical_depth_adds_before_converting_to_transmittance(self):
        single = self.optics.opacity(self.parcel, [1], self.depth)
        double = self.optics.opacity(np.repeat(self.parcel, 2, axis=0), [1, 1], self.depth)
        np.testing.assert_allclose(1 - double, (1 - single)**2, atol=1e-7)

    def test_sky_telemetry_uses_unobstructed_depth_rays(self):
        camera = {"width": 60, "height": 36, "position": [0, 0, 1], "target": [0, 10, 1], "hfov": 60}
        optics = AerosolOptics(camera, {"sample_divisor": 1, "parcel_sigma_m": [0.5, 0.25, 0.2],
                                      "parcel_optical_depth": 0.3, "scatter_rgb": [184, 132, 98],
                                      "sky": {"horizon_rgb": [233, 186, 144], "zenith_rgb": [183, 132, 101]}})
        rgb = np.full((36, 60, 3), 130, dtype=np.uint8)
        hdr = np.ones((36, 60, 3), dtype=np.float32)
        self.depth[:, :30] = np.inf
        self.depth[:, 30:] = 2.0
        still, _ = optics.composite(rgb, hdr.copy(), self.depth, np.empty((0, 3)), [])
        dusty, _ = optics.composite(rgb, hdr.copy(), self.depth, self.parcel, [1])
        self.assertEqual(optics.sky_diagnostics["sky_pixel_fraction"], 0.5)
        self.assertGreater(optics.sky_diagnostics["sky_dust_fraction"], 0)
        np.testing.assert_array_equal(still[:, 30:], dusty[:, 30:])
        self.assertTrue(np.any(still[:, :30] != dusty[:, :30]))
