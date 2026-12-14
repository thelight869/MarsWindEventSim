"""Deterministic dust-particle and wind-schedule core for the Mars wind PoC.

World convention
----------------
* Coordinates are metres, Z points up, the ground is ``z = 0``.
* Wind direction is in degrees in the XY plane: ``0`` blows toward ``+X``
  and ``90`` toward ``+Y``.
* The simulation is driven externally.  Callers advance it with a fixed
  ``dt`` and may change speed, direction and concentration on every step.

Particles are emitted from an axis-aligned rectangle centred on ``origin``
with half-widths ``spread``.  A particle lives for a random duration drawn
from ``lifetime`` (uniform), is advected with the current wind, performs a
small random walk scaled by ``diffusion`` and is re-emitted at the source
when it dies.  The number of live particles is
``round(capacity * concentration)``.

Determinism
-----------
All randomness comes from ``numpy.random.default_rng(seed)``.  The same seed
combined with the same sequence of ``step`` calls produces bit-identical
frames.  A step with ``speed == 0`` does not advance particle age, does not
diffuse and does not draw random numbers, so a resting frame with constant
concentration is stable.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping

import numpy as np

__all__ = ["Dust", "wind_at"]

DEFAULT_CONFIG = {
    "origin": [0.0, 0.0, 0.4],
    "spread": [1.5, 1.0, 0.4],
    "lifetime": [0.8, 2.2],
    "capacity": 900,
    "diffusion": 0.18,
}

_NODE_KEYS = ("time", "speed", "direction", "concentration")


def _vector(value, name: str, size: int) -> np.ndarray:
    """Return ``value`` as a finite float vector of exactly ``size`` entries."""
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size != size:
        raise ValueError(f"{name} must contain {size} values, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


class Dust:
    """A fixed-capacity, seeded dust cloud advanced by explicit wind steps.

    Parameters
    ----------
    config:
        Mapping with the documented keys ``origin``, ``spread``, ``lifetime``,
        ``capacity`` and ``diffusion``.  Missing keys fall back to
        :data:`DEFAULT_CONFIG`.
    seed:
        Seed for ``numpy.random.default_rng``; equal seeds replay equal runs.
    """

    def __init__(self, config: dict, seed: int):
        if config is None:
            config = {}
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(config)

        origin = _vector(cfg["origin"], "origin", 3)
        spread = _vector(cfg["spread"], "spread", 3)
        if np.any(spread < 0.0):
            raise ValueError("spread must be non-negative")
        lifetime = _vector(cfg["lifetime"], "lifetime", 2)
        if lifetime[0] < 0.0 or lifetime[1] < lifetime[0]:
            raise ValueError("lifetime must be an ordered pair of non-negative values")

        try:
            capacity = int(cfg["capacity"])
        except (TypeError, ValueError) as exc:
            raise ValueError("capacity must be an integer") from exc
        if capacity < 0:
            raise ValueError("capacity must be non-negative")

        diffusion = float(cfg["diffusion"])
        if not math.isfinite(diffusion) or diffusion < 0.0:
            raise ValueError("diffusion must be finite and non-negative")

        self.origin = origin
        self.spread = spread
        self.lifetime = (float(lifetime[0]), float(lifetime[1]))
        self.capacity = capacity
        self.diffusion = diffusion
        self.seed = int(seed)

        self._rng = np.random.default_rng(self.seed)
        self._positions = np.zeros((0, 3), dtype=float)
        self._ages = np.zeros(0, dtype=float)
        self._lifetimes = np.zeros(0, dtype=float)

    # -- state helpers -------------------------------------------------
    def _spawn_positions(self, count: int) -> np.ndarray:
        offsets = self._rng.uniform(-1.0, 1.0, size=(count, 3))
        positions = self.origin + offsets * self.spread
        np.maximum(positions[:, 2], 0.0, out=positions[:, 2])
        return positions

    def _spawn_lifetimes(self, count: int) -> np.ndarray:
        low, high = self.lifetime
        if high == low:
            return np.full(count, low, dtype=float)
        return self._rng.uniform(low, high, size=count)

    def _grow(self, count: int) -> None:
        self._positions = np.vstack([self._positions, self._spawn_positions(count)])
        self._ages = np.concatenate([self._ages, np.zeros(count, dtype=float)])
        self._lifetimes = np.concatenate(
            [self._lifetimes, self._spawn_lifetimes(count)]
        )

    def _trim(self, count: int) -> None:
        self._positions = self._positions[:count].copy()
        self._ages = self._ages[:count].copy()
        self._lifetimes = self._lifetimes[:count].copy()

    def _reconcile_count(self, concentration: float) -> None:
        target = int(round(self.capacity * concentration))
        target = max(0, min(self.capacity, target))
        current = len(self._positions)
        if target < current:
            self._trim(target)
        elif target > current:
            self._grow(target - current)

    # -- simulation ----------------------------------------------------
    def step(
        self,
        dt: float,
        speed: float,
        direction: float,
        concentration: float,
    ) -> np.ndarray:
        """Advance the cloud by ``dt`` seconds and return a ``(N, 3)`` copy.

        ``speed`` is in m/s and must be non-negative, ``direction`` is in
        degrees, and ``concentration`` must lie in ``[0, 1]``.  The particle
        count follows ``concentration * capacity`` immediately; speed and
        direction only affect particles that are alive and moving.
        """
        dt = float(dt)
        speed = float(speed)
        direction = float(direction)
        concentration = float(concentration)

        if not math.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and non-negative")
        if not math.isfinite(speed) or speed < 0.0:
            raise ValueError("speed must be finite and non-negative")
        if not math.isfinite(direction):
            raise ValueError("direction must be finite")
        if not math.isfinite(concentration) or not 0.0 <= concentration <= 1.0:
            raise ValueError("concentration must be within [0, 1]")

        self._reconcile_count(concentration)

        if speed > 0.0 and dt > 0.0 and len(self._positions):
            angle = math.radians(direction)
            self._positions[:, 0] += speed * math.cos(angle) * dt
            self._positions[:, 1] += speed * math.sin(angle) * dt
            self._ages += dt

            if self.diffusion > 0.0:
                sigma = self.diffusion * math.sqrt(dt)
                self._positions += self._rng.normal(
                    0.0, sigma, size=self._positions.shape
                )
                np.maximum(self._positions[:, 2], 0.0, out=self._positions[:, 2])

            expired = self._ages >= self._lifetimes
            if np.any(expired):
                count = int(expired.sum())
                self._positions[expired] = self._spawn_positions(count)
                self._ages[expired] = 0.0
                self._lifetimes[expired] = self._spawn_lifetimes(count)

        return self._positions.copy()


def wind_at(
    schedule: list[dict], time: float
) -> tuple[float, float, float]:
    """Return ``(speed, direction, concentration)`` at ``time`` seconds.

    Nodes are sorted by ``time`` (which must be strictly increasing) and the
    function clamps to the first/last node outside the schedule.  A node whose
    ``linear`` flag is true interpolates toward the next node, wrapping the
    direction along the shortest circular arc; otherwise its values are held
    until the next node and then jump.  Exactly on a node the node's own
    values are returned.  The returned direction is normalised to ``[0, 360)``.
    """
    if not schedule:
        raise ValueError("schedule must contain at least one node")
    time = float(time)
    if not math.isfinite(time):
        raise ValueError("time must be finite")

    nodes = []
    for node in schedule:
        if not isinstance(node, Mapping):
            raise TypeError("each schedule node must be a mapping")
        try:
            values = tuple(float(node[key]) for key in _NODE_KEYS)
        except KeyError as exc:
            raise ValueError(f"schedule node is missing key {exc.args[0]!r}") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError("schedule node values must be finite")
        node_time, speed, direction, concentration = values
        if speed < 0.0:
            raise ValueError("schedule speed must be non-negative")
        if not 0.0 <= concentration <= 1.0:
            raise ValueError("schedule concentration must be within [0, 1]")
        nodes.append(
            (node_time, speed, direction, concentration, bool(node.get("linear", False)))
        )

    nodes.sort(key=lambda node: node[0])
    times = [node[0] for node in nodes]
    for earlier, later in zip(times, times[1:]):
        if later <= earlier:
            raise ValueError("schedule node times must be strictly increasing")

    if time <= times[0]:
        node = nodes[0]
        return (node[1], node[2] % 360.0, node[3])
    if time >= times[-1]:
        node = nodes[-1]
        return (node[1], node[2] % 360.0, node[3])

    index = bisect.bisect_right(times, time) - 1
    start = nodes[index]
    end = nodes[index + 1]

    if not start[4]:
        return (start[1], start[2] % 360.0, start[3])

    fraction = (time - times[index]) / (times[index + 1] - times[index])
    speed = start[1] + (end[1] - start[1]) * fraction
    concentration = start[3] + (end[3] - start[3]) * fraction
    delta = (end[2] - start[2]) % 360.0
    if delta > 180.0:
        delta -= 360.0
    direction = (start[2] + delta * fraction) % 360.0
    return (float(speed), float(direction), float(concentration))
