"""Perspective CPU preview. All particles occupy the shared 3D world."""
import math

import numpy as np
from PIL import Image, ImageDraw


def unit(vector):
    return vector / np.linalg.norm(vector)


class PreviewScene:
    def __init__(self, config):
        self.w = config["width"]
        self.h = config["height"]
        self.position = np.array(config["position"], dtype=float)
        forward = unit(np.array(config["target"]) - self.position)
        right = unit(np.cross(forward, [0, 0, 1]))
        up = np.cross(right, forward)
        self.rotation = np.stack([right, up, forward]).T
        self.focal = self.w / 2 / math.tan(math.radians(config["hfov"] / 2))
        y, x = np.indices((self.h, self.w))
        camera_ray = np.stack([(x - self.w / 2) / self.focal,
                               (self.h / 2 - y) / self.focal, np.ones_like(x)], axis=-1)
        ray = camera_ray @ self.rotation.T
        dz = ray[..., 2]
        self.depth = np.where(dz < -0.001, -self.position[2] / np.minimum(dz, -0.001), np.inf)
        ground_range = np.minimum(self.depth, 160)
        gx = self.position[0] + ray[..., 0] * ground_range
        gy = self.position[1] + ray[..., 1] * ground_range
        rng = np.random.default_rng(20)
        texture = (7 * np.sin(3.4 * gx + gy) * np.cos(gy * 3) +
                   8 * np.cos(0.8 * gy + gx) + rng.normal(0, 3, gx.shape))
        hills = 0.04 + 0.020 * np.sin(ray[..., 0] * 15) + 0.009 * np.cos(ray[..., 0] * 32)
        sky = np.where((dz < hills)[..., None], [149, 92, 61], [177, 119, 83])
        ground = np.array([155, 89, 54]) + texture[..., None]
        haze = np.clip(ground_range[..., None] / 140, 0, 0.8)
        backdrop = np.where(np.isfinite(self.depth)[..., None],
                            ground * (1 - haze) + [156, 98, 66] * haze, sky)
        self.background = np.uint8(np.clip(backdrop, 0, 255))
        for cx, cy, size in zip(rng.uniform(-18, 18, 115), rng.uniform(-3, 26, 115),
                                rng.uniform(0.08, 0.65, 115)):
            self._rock(ray, np.array([cx, cy, size * 0.24]), size)

    def _rock(self, rays, center, size):
        offset = self.position - center
        scaled_ray = rays / [1, 1, 0.58]
        scaled_offset = offset / [1, 1, 0.58]
        a = np.sum(scaled_ray ** 2, axis=-1)
        b = scaled_ray @ scaled_offset
        c = scaled_offset @ scaled_offset - size ** 2
        discriminant = b ** 2 - a * c
        depth = (-b - np.sqrt(np.maximum(discriminant, 0))) / a
        mask = (discriminant > 0) & (depth > 0) & (depth < self.depth)
        if not np.any(mask):
            return
        normal = scaled_offset + depth[mask, None] * scaled_ray[mask]
        shade = np.clip(0.72 + normal @ np.array([-0.3, -0.18, 0.32]) / size, 0.35, 1.2)
        self.background[mask] = np.clip(shade[:, None] * [132, 78, 58], 0, 255)
        self.depth[mask] = depth[mask]

    def render(self, particles, dust):
        frame = Image.fromarray(self.background)
        draw = ImageDraw.Draw(frame, "RGBA")
        local = (particles - self.position) @ self.rotation
        opacity = round(255 * dust["opacity"])
        color = (*dust["color"], opacity)
        for horizontal, vertical, depth in local[np.argsort(-local[:, 2])]:
            if depth <= 0.05:
                continue
            x = self.w / 2 + self.focal * horizontal / depth
            y = self.h / 2 - self.focal * vertical / depth
            if not (0 <= x < self.w and 0 <= y < self.h and depth < self.depth[int(y), int(x)]):
                continue
            radius = max(0.65, dust["radius"] * self.focal / depth)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        return np.asarray(frame)
