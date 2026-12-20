"""Render advected subpixel dust parcels as optical depth along camera rays."""
import numpy as np
from PIL import Image

from .events import srgb_to_linear


def linear_to_rgb(linear):
    linear = np.clip(linear, 0, 1)
    encoded = np.where(linear <= 0.0031308, linear * 12.92,
                       1.055 * linear**(1 / 2.4) - 0.055)
    return np.rint(encoded * 255).astype(np.uint8)


class AerosolOptics:
    """Gaussian dust parcels with depth occlusion and single-scattering color."""

    def __init__(self, camera, config):
        self.width, self.height = camera["width"], camera["height"]
        self.factor = int(config.get("sample_divisor", 3))
        if self.factor < 1:
            raise ValueError("sample_divisor must be positive")
        self.eye = np.asarray(camera["position"], dtype=float)
        forward = np.asarray(camera["target"], dtype=float) - self.eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        self.basis = np.stack((right, np.cross(right, forward), forward), axis=1)
        self.tan_half_fov = np.tan(np.deg2rad(camera["hfov"]) / 2)
        self.sigma_x, self.sigma_y, self.sigma_depth = map(float, config["parcel_sigma_m"])
        self.peak = float(config["parcel_optical_depth"])
        self.filaments = config.get("filaments")
        self.tint = srgb_to_linear(np.asarray(config["scatter_rgb"], dtype=np.uint8))
        self.exposure = float(config.get("display_exposure", 1))
        self.saturation = float(config.get("display_saturation", 1))
        self.scatter_loss = float(config.get("scatter_loss",0))
        self.volume = None
        self.radiance = None
        self.sky_background = None
        self.sky_colors = None
        self.sky_mask = None
        self.sky_diagnostics = {}
        if "sky" in config:
            sky = config["sky"]
            self.sky_colors = srgb_to_linear(np.array([sky["horizon_rgb"], sky["zenith_rgb"]], dtype=np.uint8))
            focal = self.width / (2 * self.tan_half_fov)
            x, y = np.meshgrid((np.arange(self.width) - (self.width - 1) / 2) / focal,
                               ((self.height - 1) / 2 - np.arange(self.height)) / focal)
            self.sky_rays = np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float32)
            self.sky_rays /= np.linalg.norm(self.sky_rays, axis=-1, keepdims=True)
            self.set_view(self.eye, self.basis)
        self.radiance_scale = None

    def set_view(self, eye, basis):
        """Use the rendered camera axes expressed in the dust coordinate frame."""
        if self.sky_colors is not None and (self.sky_background is None or not np.array_equal(self.basis[2], basis[2])):
            vertical = self.sky_rays @ np.asarray(basis[2], dtype=np.float32)
            altitude = np.arcsin(np.clip(vertical, -1, 1))
            blend = np.clip(altitude / np.deg2rad(36), 0, 1)[..., None]
            low, high = self.sky_colors
            self.sky_background = low + blend * (high - low)
        self.eye = np.asarray(eye)
        self.basis = np.asarray(basis)

    def opacity(self, positions, scales, depth, velocities=None):
        positions = np.asarray(positions, dtype=float)
        depth_low = depth[::self.factor, ::self.factor]
        h, w = depth_low.shape
        rays = np.where(np.isfinite(depth_low) & (depth_low > 0), depth_low, np.inf)
        tau = np.zeros((h, w), dtype=np.float32)
        focal = w / (2 * self.tan_half_fov)
        local = (positions - self.eye) @ self.basis
        axes = None
        if self.filaments and velocities is not None:
            velocities = np.asarray(velocities, dtype=float)
            if velocities.shape != positions.shape:
                raise ValueError("Aerosol positions and velocities must have the same shape")
            horizontal = np.linalg.norm(velocities[:, :2], axis=1)
            projected = velocities @ self.basis
            rays_xy = local[:, :2] / np.maximum(local[:, 2:], 0.15)
            axes = (projected[:, :2] - rays_xy * projected[:, 2:]) * [1, -1]
            angles = np.arctan2(axes[:, 1], axes[:, 0])
            axes = np.column_stack((np.cos(angles), np.sin(angles), horizontal))
        for i, ((x, y, z), scale) in enumerate(zip(local, scales, strict=True)):
            if z <= 0.15:
                continue
            cx, cy = (w - 1) / 2 + focal * x / z, (h - 1) / 2 - focal * y / z
            scale = np.clip(scale, 0.68, 1.42)
            sx = np.clip(focal * self.sigma_x * scale / z, 0.55, w / 3)
            sy = np.clip(focal * self.sigma_y * scale / z, 0.55, h / 3)
            rx, ry = sx, sy
            filament = axes is not None and axes[i, 2] > 0 and self.filaments["peak_optical_depth"] > 0
            if filament:
                cosine, sine, speed = axes[i]
                motion = speed / (speed + 1.8)
                long = np.clip(focal * self.filaments["length_m"] * (0.6 + motion) * scale / z, 0.6, w / 3)
                thin = np.clip(focal * self.filaments["width_m"] * scale / z, 0.55, h / 3)
                rx = max(rx, np.hypot(long * cosine, thin * sine))
                ry = max(ry, np.hypot(long * sine, thin * cosine))
            x0, x1 = max(0, int(np.floor(cx - 3 * rx))), min(w, int(np.ceil(cx + 3 * rx + 1)))
            y0, y1 = max(0, int(np.floor(cy - 3 * ry))), min(h, int(np.ceil(cy + 3 * ry + 1)))
            if x0 >= x1 or y0 >= y1:
                continue
            u, v = np.arange(x0, x1)[None, :] - cx, np.arange(y0, y1)[:, None] - cy
            half_depth = 2 * self.sigma_depth * scale
            front = np.clip((rays[y0:y1, x0:x1] - z + half_depth) / (2 * half_depth), 0, 1)
            density = self.peak * (np.exp(-0.5 * (v / sy)**2) * np.exp(-0.5 * (u / sx)**2))
            if filament:
                along = (u * cosine + v * sine) / long
                across = (-u * sine + v * cosine) / thin
                contrast = 1.0
                if self.filaments.get("size_contrast"):
                    contrast = (0.12 + 0.88 * np.clip((scale - 0.92) / 0.39, 0, 1)**2)
                density += (self.filaments["peak_optical_depth"] * motion * contrast *
                            np.exp(-0.5 * (along**2 + across**2)))
            tau[y0:y1, x0:x1] += scale * front * density
        if self.factor > 1:
            tau = np.asarray(Image.fromarray(tau).resize((self.width, self.height), Image.Resampling.BILINEAR))
        if self.volume is not None:
            volume = self.volume
            tau = (1-volume.weight)*tau + volume.weight*volume.integrate(self, depth)
            self.sky_diagnostics.update(volume_mass=float(volume.c.sum(dtype=float)*volume.h**3),
                                        volume_in=volume.added, volume_out=volume.lost)
        self.tau = tau
        return -np.expm1(-tau)

    def composite(self, rgb, hdr, depth, particles, scales, velocities=None):
        display = srgb_to_linear(rgb)
        if self.sky_background is not None:
            self.sky_mask = ~np.isfinite(depth) | (depth <= 0) | (depth >= 4000)
        if self.radiance_scale is None and (len(particles) or self.sky_mask is not None):
            terrain = ~self.sky_mask if self.sky_mask is not None and np.any(~self.sky_mask) else slice(None)
            self.radiance_scale = (np.median(np.mean(hdr[terrain], axis=-1)) /
                                   max(np.median(np.mean(display[terrain], axis=-1)), 1e-6))
            self.radiance = self.tint * self.radiance_scale
        if self.sky_mask is not None and np.any(self.sky_mask):
            display[self.sky_mask] = self.sky_background[self.sky_mask]
            hdr[self.sky_mask] = self.sky_background[self.sky_mask] * self.radiance_scale
        if (len(particles) or self.volume is not None):
            alpha = self.opacity(particles, scales, depth, velocities)[..., None]
            light = np.exp(-self.scatter_loss*alpha**2) if self.scatter_loss else 1.
            hdr = hdr + (light*self.radiance - hdr) * alpha
            display = display + (light*self.tint - display) * alpha
        if self.sky_mask is not None:
            sky_alpha = alpha[..., 0][self.sky_mask] if (len(particles) or self.volume is not None) and np.any(self.sky_mask) else np.zeros(1)
            self.sky_diagnostics = {**self.sky_diagnostics, "sky_pixel_fraction": float(self.sky_mask.mean()),
                                    "sky_dust_fraction": float(np.mean(sky_alpha >= 0.025)),
                                    "sky_mean_opacity": float(np.mean(sky_alpha))}
        gray = display @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)
        display = (gray[..., None] + self.saturation * (display - gray[..., None])) * self.exposure
        return linear_to_rgb(display), np.ascontiguousarray(hdr, dtype=np.float32)
