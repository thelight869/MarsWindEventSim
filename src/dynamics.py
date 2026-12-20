"""Prescribed wind and one-way coupled spherical grains in SI units."""
import math

import numpy as np

from .wind import DEFAULT_CONFIG, _vector


def _parameter(config, key, default, lower=0.0, upper=math.inf, *, positive=False):
    value = float(config.get(key, default))
    if not math.isfinite(value) or not lower <= value <= upper or (positive and value == 0):
        raise ValueError(f"Invalid {key}: {value}")
    return value


class SpatialWind:
    """Wind-aligned attenuation, smooth vertical shear, vortices and coherent gusts."""

    def __init__(self, config, seed):
        self.origin = _vector(config.get("origin_xy_m", [0, 0]), "origin_xy_m", 2)
        self.length = _parameter(config, "decay_length_m", 0)
        self.floor = _parameter(config, "floor_fraction", 0, upper=1)
        self.shear = _parameter(config, "shear_length_m", 0)
        self.shear_floor = _parameter(config, "shear_floor_fraction", 0, upper=1)
        self.eddy_current = _vector(config.get("eddy_current_xy_m_s", [0, 0]), "eddy current", 2)
        self.advection = _parameter(config, "eddy_advection_fraction", 0, upper=1)
        self.gust = _parameter(config, "turbulence_m_s", 0)
        aloft = config.get("aloft_wind", {})
        self.aloft_speed = _parameter(aloft, "speed_m_s", 0)
        self.aloft_base = _parameter(aloft, "base_height_m", 2)
        self.aloft_width = _parameter(aloft, "transition_m", 3, positive=True)
        self.aloft_multiplier = 1.0
        self.thermal_multiplier = 1.0
        self.vortices = []
        self.thermals = []
        self.obstacles = []
        self.gust_fronts = []
        for front in config.get("gust_fronts", []):
            center = _vector(front["center_xy_m"], "center_xy_m", 2)
            travel = _parameter(front, "travel_speed_m_s", 6)
            width = _parameter(front, "along_sigma_m", 3, positive=True)
            span = _parameter(front, "cross_sigma_m", 8, positive=True)
            boost = _parameter(front, "speed_boost_m_s", 8)
            rise = _parameter(front, "updraft_m_s", 1.5)
            depth = _parameter(front, "height_m", 5, positive=True)
            return_width = _parameter(front, "return_flow_width_factor", 1, lower=1)
            speed_height = _parameter(front, "speed_height_m", 0)
            self.gust_fronts.append((center, travel, width, span, boost, rise, depth, return_width, speed_height))
        for obstacle in config.get("obstacles", []):
            center = _vector(obstacle["center_xy_m"], "center_xy_m", 2)
            radius = _parameter(obstacle, "radius_m", 0.5, positive=True)
            depth = _parameter(obstacle, "wake_length_m", 4 * radius, positive=True)
            deficit = _parameter(obstacle, "wake_deficit", 0.55, upper=1)
            mixing = _parameter(obstacle, "wake_mixing", 0, upper=1)
            self.obstacles.append((center, radius, depth, deficit, mixing))
        for thermal in config.get("thermal_updrafts", []):
            center = _vector(thermal["center_xy_m"], "center_xy_m", 2)
            radius = _parameter(thermal, "radius_m", 2, positive=True)
            height = _parameter(thermal, "height_m", 3, positive=True)
            strength = _parameter(thermal, "speed_m_s", 0)
            self.thermals.append((center, radius, height, strength))
        for vortex in config.get("vortices", []):
            center = _vector(vortex["center_m"], "center_m", 3)
            axis = _vector(vortex.get("axis", [0, 0, 1]), "axis", 3)
            norm = np.linalg.norm(axis)
            if norm == 0:
                raise ValueError("Vortex axis must be nonzero")
            radius = _parameter(vortex, "radius_m", 1, positive=True)
            strength = _parameter(vortex, "speed_m_s", 0, lower=-math.inf)
            self.vortices.append((center, axis / norm, radius, strength))
        rng = np.random.default_rng(seed)
        waves = rng.normal(size=(3, 6))
        waves /= np.linalg.norm(waves, axis=0)
        length = _parameter(config, "turbulence_length_m", 1.5, positive=True)
        period = _parameter(config, "turbulence_period_s", 1.1, positive=True)
        self.waves = waves * (2 * np.pi / length) * rng.uniform(0.5, 1.5, 6)
        self.omega = 2 * np.pi / period * rng.uniform(0.6, 1.4, 6)
        self.phase = rng.uniform(0, 2 * np.pi, 6)
        amplitudes = np.cross(waves.T, rng.normal(size=(6, 3)))
        self.amplitudes = amplitudes * (self.gust / np.sqrt(np.sum(amplitudes**2) / 2))

        # Optional band-limited velocity field for a fixed westward current.
        # Each mode is transverse to its physical wave vector, so it adds no
        # continuous-space divergence. No brightness or concentration modulation.
        bands = config.get("turbulence_bands")
        if bands is not None:
            specs = np.asarray(bands, dtype=float)
            if (specs.ndim != 2 or specs.shape[1] != 4 or not len(specs)
                    or not np.isfinite(specs).all() or np.any(specs <= 0)):
                raise ValueError("Expected positive [wavelength, stretch, period, energy] bands")
            energy = specs[:,3].sum()
            vectors, rates, coeffs = [], [], []
            for length, stretch, period, weight in specs:
                k = rng.normal(size=(4,3))
                k /= np.linalg.norm(k,axis=1,keepdims=True)
                k *= (2*np.pi/length)*rng.uniform(.85,1.15,(4,1))
                k[:,0] /= stretch
                polar = np.cross(k,rng.normal(size=(4,3)))
                polar /= np.linalg.norm(polar,axis=1,keepdims=True)
                vectors.append(k)
                rates.append((2*np.pi/period)*rng.uniform(-1,1,4))
                coeffs.append(polar*self.gust*np.sqrt(2*weight/(4*energy)))
            self.waves = np.concatenate(vectors).T
            self.omega = np.concatenate(rates)
            self.phase = rng.uniform(0,2*np.pi,len(self.omega))
            self.amplitudes = np.concatenate(coeffs)

    def sample(self, positions, time, speed, direction, ground=0.0):
        points = np.asarray(positions, dtype=float)
        angle = math.radians(direction)
        heading = np.array([math.cos(angle), math.sin(angle)])
        side = np.array([-heading[1], heading[0]])
        height = np.maximum(points[:, 2] - ground, 0)
        scale = np.full(len(points), speed, dtype=float)
        front_updraft = np.zeros(len(points))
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
            vertical_width = np.where(along < 0, return_width, 1.0)
            vertical_offset = along / vertical_width
            vertical = rise / vertical_width * vertical_offset * np.exp(0.5 - 0.5 * vertical_offset**2)
            front_updraft += (vertical * cross_envelope * np.exp(-0.5 * (height / depth)**2)
                              * -np.expm1(-height / 0.12))
        if self.length:
            along = np.maximum((points[:, :2] - self.origin) @ heading, 0)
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
            direction_vector = offset / np.maximum(radial[:, None], 1e-9)
            coupling = (radius / np.maximum(radial, radius))**3
            along = offset[:, :2] @ heading
            projection = direction_vector[:, :2] @ heading
            correction = np.column_stack((np.broadcast_to(heading, (len(points), 2)),
                                           np.zeros(len(points))))
            correction = (correction - 3 * projection[:, None] * direction_vector) * 0.5
            wind += scale[:, None] * coupling[:, None] * correction
            lateral2 = np.maximum(np.sum(offset**2, axis=1) - along**2, 0)
            downstream = np.maximum(along - radius, 0)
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
            wind += (strength * np.exp(0.5 - np.sum(rel**2, axis=1) / 2))[:, None] * np.cross(axis, rel)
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


def sphere_drag_rate(slip_speed, diameter, *, rho_air, mu_air, rho_particle, mean_free_path_m=0.0):
    """Return drag acceleration per unit slip speed, including the Stokes limit."""
    slip = np.asarray(slip_speed, dtype=float)
    diameter = np.asarray(diameter, dtype=float)
    if rho_air == 0:
        return np.zeros(np.broadcast_shapes(slip.shape, diameter.shape))
    reynolds = rho_air * diameter * slip / mu_air
    stokes = 18 * mu_air / (rho_particle * diameter**2)
    if mean_free_path_m:
        knudsen = 2 * mean_free_path_m / diameter
        stokes = stokes / (1 + knudsen * (1.257 + 0.4 * np.exp(-1.1 / knudsen)))
    return np.where(reynolds < 1000, stokes * (1 + 0.15 * reynolds**0.687),
                    3 * rho_air * 0.44 * slip / (4 * rho_particle * diameter))


class ParticleDynamics:
    """Finite grain reservoir with bed contact, wind lift and open lateral bounds."""

    def __init__(self, dust_cfg, dynamics_cfg, seed, ground=None):
        cfg = dynamics_cfg
        self.rng = np.random.default_rng(seed)
        self.field = SpatialWind(cfg.get("field", {}), np.random.SeedSequence([seed, 1]))
        self.ground = ground
        dust = DEFAULT_CONFIG | dust_cfg
        self.capacity = int(dust["capacity"])
        self.origin = _vector(dust["origin"], "origin", 3)
        self.spread = _vector(dust["spread"], "spread", 3)
        lo, hi = _vector(cfg.get("diameter_um", [100, 500]), "diameter_um", 2)
        self.domain = _vector(cfg.get("domain_m", [-25, 25, -25, 25]), "domain_m", 4)
        lower, upper = self.domain[::2], self.domain[1::2]
        if (self.capacity < 0 or np.any(self.spread < 0) or not (0 < lo <= hi)
                or np.any(lower >= upper) or np.any(self.origin[:2] - self.spread[:2] < lower)
                or np.any(self.origin[:2] + self.spread[:2] > upper)):
            raise ValueError("Invalid grain sizes, capacity, source or domain bounds")
        self.drag = {
            "rho_air": _parameter(cfg, "air_density_kg_m3", 0.020),
            "mu_air": _parameter(cfg, "air_viscosity_pa_s", 1.2e-5, positive=True),
            "rho_particle": _parameter(cfg, "particle_density_kg_m3", 3000, positive=True),
            "mean_free_path_m": _parameter(cfg, "mean_free_path_m", 0),
        }
        self.gravity = _parameter(cfg, "gravity_m_s2", 3.71)
        self.max_step = _parameter(cfg, "max_step_s", 1 / 240, positive=True)
        lift = cfg.get("entrainment", {})
        self.threshold = _parameter(lift, "threshold_m_s", 3.5, positive=True)
        self.rate = _parameter(lift, "rate_hz", 3)
        self.launch = _parameter(lift, "launch_speed_m_s", 1, positive=True)
        self.ref_height = _parameter(lift, "reference_height_m", 0.12)
        self.ref_size = _parameter(lift, "reference_diameter_um", 220, positive=True) * 1e-6
        self.lift_size_exponent = _parameter(lift, "size_exponent", 0.5)
        self.injection_height = _parameter(lift, "injection_height_m", 0)
        self.initial_fraction = _parameter(cfg, "initial_airborne_fraction", 0, upper=1)
        inflow = cfg.get("background_inflow", {})
        self.ribbon = _parameter(inflow, "ribbon_fraction", 0, upper=1)
        self.ribbon_y = _vector(inflow.get("ribbon_y_m", [lower[1], upper[1]]), "ribbon bounds", 2)
        if not lower[1] <= self.ribbon_y[0] < self.ribbon_y[1] <= upper[1]:
            raise ValueError("Suspended dust ribbon outside domain")
        self.open_reservoir = inflow.get("replace_deposition", False)
        self.inflow_fraction = _parameter(inflow, "fraction", 0, upper=1)
        self.seed_background_domain = inflow.get("initialize_across_domain", False)
        self.inflow_heights = _vector(inflow.get("height_range_m", [0.3, 3.0]),
                                      "inflow height range", 2)
        self.inflow_strip = _parameter(inflow, "boundary_strip_m", 0.15, positive=True)
        if self.inflow_fraction and (self.inflow_heights[0] <= 0
                or self.inflow_heights[1] < self.inflow_heights[0]
                or self.inflow_strip >= np.min(upper - lower)):
            raise ValueError("Invalid suspended dust inflow bounds")
        self.loft_height = _parameter(cfg, "loft_height_m", 0)
        self.split = math.sqrt(lo * hi) * 1e-6
        self.diameter = np.exp(self.rng.uniform(np.log(lo * 1e-6), np.log(hi * 1e-6), self.capacity))
        spread = _parameter(lift, "threshold_spread_fraction", 0, upper=0.9)
        self.lift_factor = self.rng.uniform(1 - spread, 1 + spread, self.capacity) if spread else np.ones(self.capacity)
        self.mass_kg = (np.pi / 6) * self.drag["rho_particle"] * self.diameter**3
        self.position = np.empty((self.capacity, 3))
        self.velocity = np.zeros_like(self.position)
        self.airborne = np.zeros(self.capacity, dtype=bool)
        self.count = 0
        self.time = 0.0
        self.first = True
        self.diagnostics = {}
        self.render_scales = np.empty(0)
        self.render_velocities = np.empty((0, 3))

    def _ground(self, positions):
        if self.ground is None:
            return np.zeros(len(positions))
        return np.broadcast_to(self.ground(positions[:, 0], positions[:, 1]), (len(positions),))

    def _place_on_source(self, indices):
        xy = self.origin[:2] + self.rng.uniform(-1, 1, (len(indices), 2)) * self.spread[:2]
        self.position[indices, :2] = xy
        self.position[indices, 2] = self._ground(xy) + self.diameter[indices] / 2
        self.velocity[indices] = 0
        self.airborne[indices] = False

    def _feed_ribbon(self, xy, direction):
        # Finite crosswind extent of a second upstream dust supply.
        if self.ribbon and abs(math.cos(math.radians(direction))) > .707107:
            selected = self.rng.random(len(xy)) < self.ribbon
            xy[selected, 1] = self.rng.uniform(*self.ribbon_y, selected.sum())

    def _replenish_outflow(self, indices, speed, direction):
        """Replace departing representative parcels at the upwind boundary or bed."""
        background = indices < round(self.capacity * self.inflow_fraction)
        self._place_on_source(indices[~background])
        incoming = indices[background]
        if not len(incoming):
            return
        angle = math.radians(direction)
        heading = np.array([math.cos(angle), math.sin(angle)])
        axis = int(np.argmax(np.abs(heading)))
        lower, upper = self.domain[::2], self.domain[1::2]
        xy = self.rng.uniform(lower, upper, (len(incoming), 2))
        self._feed_ribbon(xy, direction)
        distance = self.rng.uniform(0, self.inflow_strip, len(incoming))
        xy[:, axis] = lower[axis] + distance if heading[axis] >= 0 else upper[axis] - distance
        ground = self._ground(xy)
        heights = self.rng.uniform(*self.inflow_heights, len(incoming))
        self.position[incoming] = np.column_stack((xy, ground + heights))
        self.velocity[incoming] = self.field.sample(self.position[incoming], self.time, speed, direction, ground)
        self.airborne[incoming] = True

    def _advance(self, dt, speed, direction):
        bed = np.flatnonzero(~self.airborne[:self.count])
        now = self.time + dt / 2
        if len(bed) and self.rate and self.drag["rho_air"] > 0:
            probes = self.position[bed].copy()
            ground = self._ground(probes)
            probes[:, 2] = ground + self.ref_height
            wind = self.field.sample(probes, now, speed, direction, ground)
            critical = self.threshold * self.lift_factor[bed] * (self.diameter[bed] / self.ref_size)**self.lift_size_exponent
            excess = np.maximum(np.sum(wind[:, :2]**2, axis=1) / critical**2 - 1, 0)
            lifted = bed[self.rng.random(len(bed)) < -np.expm1(-self.rate * excess * dt)]
            self.airborne[lifted] = True
            self.position[lifted, 2] += self.injection_height + 1e-6
            self.velocity[lifted, 2] = self.launch
        else:
            lifted = ()

        air = np.flatnonzero(self.airborne[:self.count])
        position = self.position[air]
        velocity = self.velocity[air]
        wind = self.field.sample(position, now, speed, direction, self._ground(position))
        slip = wind - velocity
        rate = sphere_drag_rate(np.linalg.norm(slip, axis=1), self.diameter[air], **self.drag)
        q = rate * dt
        blend = -np.expm1(-q)
        gravity_factor = np.divide(blend, q, out=np.ones_like(q), where=q > 0)
        next_velocity = velocity + slip * blend[:, None]
        next_velocity[:, 2] -= self.gravity * dt * gravity_factor
        if self.drag["mean_free_path_m"]:
            # Integrate the frozen-wind solution analytically for stiff micron-size grains.
            gravity_position = 0.5 - q / 6 + q**2 / 24
            np.divide(1 - gravity_factor, q, out=gravity_position, where=q > 1e-3)
            position += (wind - slip * gravity_factor[:, None]) * dt
            position[:, 2] -= self.gravity * dt**2 * gravity_position
        else:
            position += (velocity + next_velocity) * (dt / 2)
        # Resolve particle contact with the same hemispherical solid proxy
        # used by the local wind field. Remove the inward normal velocity.
        for center, radius, _, _, _ in self.field.obstacles:
            ground = self._ground(position)
            offset = np.column_stack((position[:, :2] - center, position[:, 2] - ground))
            radial = np.linalg.norm(offset, axis=1)
            hit = (radial < radius) & (radial > 1e-9)
            normal = offset[hit] / radial[hit, None]
            position[hit] += (radius - radial[hit] + 1e-6)[:, None] * normal
            inward = np.minimum(np.sum(next_velocity[hit] * normal, axis=1), 0)
            next_velocity[hit] -= inward[:, None] * normal
        low = self.domain[::2]
        high = self.domain[1::2]
        outside = np.any((position[:, :2] < low) | (position[:, :2] > high), axis=1)
        floor = self._ground(position) + self.diameter[air] / 2
        contact = (position[:, 2] <= floor) & ~outside
        position[contact, 2] = floor[contact]
        next_velocity[contact] = 0
        self.position[air] = position
        self.velocity[air] = next_velocity
        self.airborne[air[contact]] = False
        outflow_count = np.count_nonzero(outside)
        if self.open_reservoir:
            # A deposited parcel leaves the suspended population. A fresh
            # parcel enters from upstream, never at the point of contact.
            outside |= contact & (air < round(self.capacity * self.inflow_fraction))
        if np.any(outside):
            self._replenish_outflow(air[outside], speed, direction)
        self.time += dt
        return np.array([len(lifted), np.count_nonzero(contact), outflow_count])

    def step(self, dt, speed, direction, concentration):
        if not all(map(math.isfinite, (dt, speed, direction, concentration))) or dt < 0 or speed < 0:
            raise ValueError("Expected finite wind controls and finite nonnegative dt and speed")
        target = round(self.capacity * np.clip(concentration, 0, 1))
        if target > self.count:
            self._place_on_source(np.arange(self.count, target))
        self.count = target
        if self.first:
            size = round(target * self.initial_fraction)
            background = min(target, round(self.capacity * self.inflow_fraction)) if self.seed_background_domain else 0
            size = max(size, background)
            if background:
                xy = self.rng.uniform(self.domain[::2], self.domain[1::2], (background, 2))
                self._feed_ribbon(xy, direction)
                ground = self._ground(xy)
                height = self.rng.uniform(*self.inflow_heights, background)
                self.position[:background] = np.column_stack((xy, ground + height))
                self.velocity[:background] = self.field.sample(
                    self.position[:background], self.time, speed, direction, ground)
            self.airborne[:size] = True
            heights = self.origin[2] + self.rng.uniform(-1, 1, size) * self.spread[2]
            self.position[background:size, 2] += np.maximum(heights[background:], 1e-6)
            self.first = False
        changes = np.zeros(3, dtype=int)
        steps = math.ceil(dt / self.max_step)
        for _ in range(steps):
            changes += self._advance(dt / steps, speed, direction)
        air = np.flatnonzero(self.airborne[:target])
        position = self.position[air]
        heights = position[:, 2] - self._ground(position)
        self.render_scales = np.sqrt(self.diameter[air] / self.ref_size)
        self.render_velocities = self.velocity[air]
        horizontal = np.linalg.norm(self.render_velocities[:, :2], axis=1)
        fine = self.diameter[air] <= self.split
        self.diagnostics = {
            "population": target, "airborne": len(air), "bed": target - len(air),
            "entrained": int(changes[0]), "deposited": int(changes[1]), "outflow": int(changes[2]),
            "fine_airborne": int(np.count_nonzero(fine)), "coarse_airborne": int(np.count_nonzero(~fine)),
            "mean_height_m": float(heights.mean()) if len(air) else None,
            "fine_speed_m_s": float(horizontal[fine].mean()) if np.any(fine) else None,
            "coarse_speed_m_s": float(horizontal[~fine].mean()) if np.any(~fine) else None,
        }
        if self.loft_height:
            self.diagnostics["lofted"] = int(np.count_nonzero(heights >= self.loft_height))
            self.diagnostics["max_height_m"] = float(heights.max()) if len(air) else None
        return position
