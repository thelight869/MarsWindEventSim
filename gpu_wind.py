"""Static parameter snapshot of WindField for the V9.7 fixed-view experiment."""
import math
import torch as np
import numpy as cpu

class DeviceWind:
    def __init__(self, field, device='cuda:0'):
        self.device=device
        def pack(x):
            if isinstance(x,cpu.ndarray):return np.as_tensor(x,dtype=np.float64,device=device)
            if isinstance(x,(list,tuple)):return tuple(pack(a) for a in x)
            return x
        for k,v in vars(field).items():setattr(self,k,pack(v))

    def sample(self, positions, time, speed, direction, ground=0.0):
        points = positions
        angle = math.radians(direction)
        heading = points.new_tensor([math.cos(angle), math.sin(angle)])
        side = np.stack((-heading[1],heading[0]))
        height = np.clamp_min(points[:, 2] - ground, 0)
        scale = points.new_full((len(points),),speed)
        front_updraft = points.new_zeros(len(points))
        # Finite, advecting non-vortical gust fronts, representing the
        # passage of a convective outflow. Amplitudes are prescribed.
        for center, travel, width, span, boost, rise, depth, return_width, speed_height in self.gust_fronts:
            offset = points[:, :2] - center
            along = (offset @ heading - travel * time) / width
            across = offset @ side / span
            cross_envelope = np.exp(-0.5 * across**2)
            speed_envelope = np.exp(-0.5 * (height / speed_height)**2) if speed_height else 1
            scale += boost * np.exp(-0.5 * along**2) * cross_envelope * speed_envelope
            # A broader return current spreads the compensating descent
            # over a longer distance while preserving its integrated strength.
            vertical_width = np.where(along < 0, along.new_full((),return_width), 1.0)
            vertical_offset = along / vertical_width
            vertical = rise / vertical_width * vertical_offset * np.exp(0.5 - 0.5 * vertical_offset**2)
            front_updraft += (vertical * cross_envelope * np.exp(-0.5 * (height / depth)**2)
                              * -np.expm1(-height / 0.12))
        if self.length:
            along = np.clamp_min((points[:, :2] - self.origin) @ heading, 0)
            scale *= self.floor + (1 - self.floor) * np.exp(-along / self.length)
        if self.shear:
            scale *= self.shear_floor - (1 - self.shear_floor) * np.expm1(-height / self.shear)
        if self.aloft_speed:
            blend = np.clip((height - self.aloft_base) / self.aloft_width, 0, 1)
            scale += self.aloft_multiplier * self.aloft_speed * (blend**2 * (3 - 2 * blend))
        wind = np.zeros_like(points)
        wind[:, :2] = scale[:, None] * heading
        wind[:, 2] = front_updraft
        # A hemispherical obstacle gives a first approximation to flow around
        # a surface boulder. Its inviscid exterior is augmented by a prescribed
        # downstream velocity deficit; this is a kinematic model, not CFD.
        for center, radius, wake_length, deficit, mixing in self.obstacles:
            offset = np.column_stack((points[:, :2] - center, height))
            radial = np.linalg.norm(offset, axis=1)
            direction_vector = offset / np.clamp_min(radial[:, None], 1e-9)
            coupling = (radius / np.clamp_min(radial, radius))**3
            along = offset[:, :2] @ heading
            projection = direction_vector[:, :2] @ heading
            correction = np.column_stack((np.broadcast_to(heading, (len(points), 2)),
                                           points.new_zeros(len(points))))
            correction = (correction - 3 * projection[:, None] * direction_vector) * 0.5
            wind += scale[:, None] * coupling[:, None] * correction
            lateral2 = np.clamp_min(np.sum(offset**2, axis=1) - along**2, 0)
            downstream = np.clamp_min(along - radius, 0)
            width = radius + 0.20 * downstream
            wake = deficit * np.exp(-downstream / wake_length - lateral2 / (2 * width**2))
            wake *= along > radius
            wind[:, :2] -= (scale * wake)[:, None] * heading
            # Entrain adjacent flow into the velocity-deficit region. The
            # mixing term decays with the wake and acts outside the solid.
            lateral = offset[:, :2] @ side
            transition = -np.expm1(-downstream / radius)
            transverse = -scale * mixing * wake * transition * lateral / width
            wind[:, :2] += transverse[:, None] * side
        for center, axis, radius, strength in self.vortices:
            rel = (points - center) / radius
            wind += (strength * np.exp(0.5 - np.sum(rel**2, axis=1) / 2))[:, None] * np.linalg.cross(axis.expand_as(rel), rel)
        if self.gust:
            phase = points @ self.waves + time * self.omega + self.phase
            if self.advection:
                # Frozen eddies transported by a fixed reference current.
                phase -= time * self.advection * self.eddy_current @ self.waves[:2]
            wind += np.sin(phase) @ self.amplitudes
        if self.thermals and self.thermal_multiplier:
            for center, radius, depth, strength in self.thermals:
                radial = np.sum(((points[:, :2] - center) / radius)**2, axis=1)
                rise = -np.expm1(-height / 0.15)
                wind[:, 2] += self.thermal_multiplier * strength * rise * np.exp(-(radial + (height / depth)**2) / 2)
        for center, radius, _, _, _ in self.obstacles:
            inside = np.sum((points[:, :2] - center)**2, axis=1) + height**2 < radius**2
            wind[inside] = 0
        return wind
