"""Shared fixed-step acquisition for the preview and Isaac renderer."""
import csv
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .dynamics import ParticleDynamics
from .events import EVENT_DTYPE, ContrastSensor, event_image, srgb_to_linear
from .wind import Dust, wind_at

ROOT = Path(__file__).absolute().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class Lab:
    def __init__(self, config, renderer, seed, sensor=None):
        self.config = config
        self.renderer = renderer
        self.dust = (ParticleDynamics(config["dust"], config["dynamics"], seed,
                                      getattr(renderer, "ground_height", None))
                     if "dynamics" in config else Dust(config["dust"], seed))
        self.sensor = sensor or ContrastSensor(config["camera"]["threshold"])
        self.step_index = 0
        self.volume = None
        if "volume" in config:
            from .volume import DustVolume
            self.volume = DustVolume(self.dust, config["volume"])
        if getattr(renderer, "aerosol", None) is not None:
            renderer.aerosol.volume = self.volume

    @property
    def dynamics(self):
        diagnostics = getattr(self.dust, "diagnostics", None)
        optics = getattr(self.renderer, "aerosol", None)
        if diagnostics is not None and optics is not None and optics.sky_diagnostics:
            extra = {}
            if self.volume is not None and self.volume.bed_source:
                v = self.volume
                extra = dict(bed_emitted=v.bed_emitted, upstream=v.added-v.bed_emitted,
                             wind_peak=float(v.ref_speed.max()), wind_mean=float(v.ref_speed.mean()),
                             above_threshold=float(((v.excess>0)&v.erodible).mean()))
            return {**diagnostics, **optics.sky_diagnostics, **extra}
        return diagnostics

    def _render(self, particles):
        if hasattr(self.renderer, "set_particle_scales"):
            self.renderer.set_particle_scales(getattr(self.dust, "render_scales", None))
        if hasattr(self.renderer, "set_particle_velocities"):
            self.renderer.set_particle_velocities(getattr(self.dust, "render_velocities", None))
        return self.renderer.render(particles, self.config["dust"])

    def warm_up(self, frames, wind):
        if frames:
            particles = self.dust.step(0, *wind)
            for _ in range(frames):
                self._render(particles)

    def step(self, wind):
        first = self.step_index == 0
        hz = self.config["hz"]
        seconds = self.step_index / hz
        timestamp = round(seconds * 1_000_000)
        dt = 0 if first else 1 / hz
        if hasattr(self.renderer, "advance"):
            self.renderer.advance(dt)
        particles = self.dust.step(dt, *wind)
        if self.volume is not None:
            self.volume.step(dt, *wind)
        self.particles = particles
        rgb = self._render(particles)
        linear = getattr(self.renderer, "linear_rgb", None)
        events = self.sensor.sample(srgb_to_linear(rgb) if linear is None else linear, timestamp)
        self.step_index += 1
        return timestamp, rgb, events, len(particles)


def comparison(rgb, events, label, *, rgb_brightness=1.0, show_coverage=False):
    h, w = rgb.shape[:2]
    frame = Image.new("RGB", (2 * w, h + 31), (26, 20, 18))
    rgb_image = Image.fromarray(rgb)
    if rgb_brightness != 1.0:
        tone = [round(255 * (value / 255) ** (1 / rgb_brightness)) for value in range(256)]
        rgb_image = rgb_image.point(tone * 3)
    frame.paste(rgb_image, (0, 31))
    rendered_events = event_image(events, (h, w))
    frame.paste(Image.fromarray(rendered_events), (w, 31))
    draw = ImageDraw.Draw(frame)
    draw.text((8, 9), "RGB  " + label, fill="#ffe4cc")
    caption = f"Events  {len(events):,}"
    if show_coverage:
        active = np.count_nonzero((rendered_events[..., 0] == 255) | (rendered_events[..., 2] == 255))
        caption += f"   Pixels {active / (h * w):.1%}"
    draw.text((w + 8, 9), caption + "   red + / cyan -", fill="#ffe4cc")
    return frame


class Recording:
    def __init__(self, path, config, experiment, backend):
        self.path = path
        path.mkdir(parents=True, exist_ok=False)
        self.config = deepcopy(config)
        self.experiment = experiment
        self.events = []
        self.rows = []
        self.poses = []
        self.camera_poses = []
        self.live_controls = []
        self.dynamics = []
        self.frames = []
        self.preview_count = 0
        self.best_preview = None
        self.preview_stride = max(1, config["hz"] // config.get("preview_hz", 16))
        self.preview_pngs = path / "preview_frames" if config.get("save_preview_pngs") else None
        self.rgb_pngs = path / "rgb_frames" if config.get("save_rgb_frames") else None
        if self.preview_pngs is not None:
            self.preview_pngs.mkdir()
        if self.rgb_pngs is not None:
            self.rgb_pngs.mkdir()
        write_json(path / "camera_config.json", config["camera"])
        scene = config.get("scene") if backend.startswith("isaac_sim_") else "procedural_preview"
        write_json(path / "environment_config.json",
                   {"dust": config["dust"], "experiment": experiment, "hz": config["hz"],
                    "backend": backend, "scene": scene,
                    "scene_anchor_world_m": config.get("scene_anchor_world_m") if scene != "procedural_preview" else None,
                    "time_unit": "microseconds", "rover": config.get("rover"),
                    **({"warmup_frames": config["warmup_frames"]} if "warmup_frames" in config else {}),
                    **({"dynamics": config["dynamics"]} if "dynamics" in config else {}),
                    "labels": "programmed wind setpoints; 0 deg +X; 90 deg +Y"})

    def add(self, result, wind, radius, *, pose=None, chase_rgb=None, dynamics=None, camera_pose=None, controls=None):
        timestamp, rgb, events, count = result
        self.rows.append((timestamp, *wind, count, radius, len(events)))
        if pose is not None:
            self.poses.append((timestamp, *pose))
        if camera_pose is not None:
            self.camera_poses.append((timestamp, *camera_pose))
        if controls is not None:
            self.live_controls.append({"t_us": timestamp, **controls})
        if dynamics is not None:
            self.dynamics.append({"t_us": timestamp, **dynamics})
        if self.rgb_pngs is not None:
            Image.fromarray(rgb).save(self.rgb_pngs / f"{timestamp:012d}.png", compress_level=1)
        if len(events):
            self.events.append(events)
        if (len(self.rows) - 1) % self.preview_stride == 0:
            label = f"{timestamp / 1e6:.2f}s  {wind[0]:g} m/s  {wind[1]:g} deg  c={wind[2]:.2f}"
            if dynamics is not None:
                label = f"{timestamp / 1e6:.2f}s   Wind {wind[0]:.2f} m/s   Air {count}   Bed {dynamics['bed']}"
            frame = comparison(rgb, events, label, rgb_brightness=1.7 if pose is not None else 1.0,
                               show_coverage=pose is not None or dynamics is not None)
            if chase_rgb is not None:
                width = chase_rgb.shape[1]
                layout = Image.new("RGB", (frame.width + width, frame.height), (26, 20, 18))
                layout.paste(Image.fromarray(chase_rgb), (0, 31))
                layout.paste(frame, (width, 0))
                ImageDraw.Draw(layout).text((8, 9), "Chase camera", fill="#ffe4cc")
                frame = layout
            if self.preview_pngs is not None:
                frame.save(self.preview_pngs / f"{self.preview_count:06d}.png", compress_level=1)
                self.preview_count += 1
                score = (bool(dynamics and dynamics["airborne"]), len(events))
                if self.best_preview is None or score > self.best_preview[0]:
                    self.best_preview = (score, frame)
            else:
                self.frames.append(frame)

    def finish(self, video=True):
        events = np.concatenate(self.events) if self.events else np.empty(0, dtype=EVENT_DTYPE)
        np.savez_compressed(self.path / "events.npz", **{key: events[key] for key in EVENT_DTYPE.names})
        with (self.path / "wind_labels.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("t_us", "speed_m_s", "direction_deg", "concentration", "particles", "radius_m", "events"))
            writer.writerows(self.rows)
        if self.dynamics:
            with (self.path / "dynamics_samples.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.dynamics[0])
                writer.writeheader()
                writer.writerows(self.dynamics)
        if self.poses:
            with (self.path / "rover_poses.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("t_us", "rover_x_m", "rover_y_m", "rover_z_m", "yaw_deg",
                                 "command_speed_m_s", "command_turn_deg_s",
                                 "camera_x_m", "camera_y_m", "camera_z_m",
                                 "actual_speed_m_s", "odometer_m", "terrain_limited"))
                writer.writerows(self.poses)
        if self.camera_poses:
            with (self.path / "camera_poses.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("t_us", "x_m", "y_m", "z_m", "right_x", "right_y", "right_z",
                                 "up_x", "up_y", "up_z", "forward_x", "forward_y", "forward_z"))
                writer.writerows(self.camera_poses)
        if self.live_controls:
            with (self.path / "live_controls.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.live_controls[0])
                writer.writeheader()
                writer.writerows(self.live_controls)
        if self.best_preview is not None:
            self.best_preview[1].save(self.path / "comparison.png")
        if self.frames:
            stride = self.preview_stride
            best = max(range(len(self.frames)), key=lambda i: (
                bool(self.dynamics and self.dynamics[i * stride]["airborne"]), self.rows[i * stride][-1]))
            self.frames[best].save(self.path / "comparison.png")
            if video and self.preview_pngs is None:
                duration = round(1000 / self.config["hz"] * stride)
                self.frames[0].save(self.path / "preview.gif", save_all=True,
                                    append_images=self.frames[1:], duration=duration, loop=0)
        return {"name": self.experiment["name"], "events": len(events), "frames": len(self.rows)}


def batch(config, experiments, output, renderer_factory, backend, sensor_factory=None):
    output.mkdir(parents=True, exist_ok=False)
    renderer = renderer_factory(config["camera"])
    rover = getattr(renderer, "rover", None)
    summary = []
    try:
        template = config
        for experiment in experiments:
            config = template
            if template.get("lateral_inlet"):
                from .inlet import plan_inlet
                if experiment.get("rover_schedule"):
                    raise ValueError("Lateral inlet preflight requires a fixed camera")
                config = plan_inlet(template,[item["direction"] for item in experiment["schedule"]])
            name = experiment["name"]
            if not name.replace("_", "").replace("-", "").isalnum():
                raise ValueError(f"Invalid experiment name: {name!r}")
            lab = Lab(config, renderer, experiment["seed"],
                      None if sensor_factory is None else sensor_factory(config["camera"]))
            recording = Recording(output / name, config, experiment, backend)
            log_luminance_path = None
            if config.get("save_log_luminance_frames"):
                log_luminance_path = recording.path / "log_luminance_frames"
                log_luminance_path.mkdir()
                luminance_weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            reference_threshold = config.get("event_reference_threshold")
            reference = None if reference_threshold is None else (
                sensor_factory({**config["camera"], "threshold": reference_threshold})
                if sensor_factory is not None else ContrastSensor(reference_threshold))
            threshold_rows = []
            samples = round(experiment["seconds"] * config["hz"]) + 1
            commands = []
            if rover is not None:
                rover.reset()
                commands = sorted(experiment.get("rover_schedule", []), key=lambda entry: entry["time"],
                                  reverse=True)
            lab.warm_up(config.get("warmup_frames", 0), wind_at(experiment["schedule"], 0))
            if config["camera"].get("cache_static_background"):
                renderer.freeze_static_background()
            for index in range(samples):
                time = index / config["hz"]
                wind = wind_at(experiment["schedule"], time)
                if rover is not None:
                    command = next((entry for entry in commands if time >= entry["time"]), None)
                    rover.command(*(command["speed"], command["turn"]) if command else (0, 0))
                result = lab.step(wind)
                if log_luminance_path is not None:
                    hdr = renderer.linear_rgb
                    luminance = np.log(hdr @ luminance_weights + np.float32(1e-5))
                    np.save(log_luminance_path / f"{result[0]:012d}.npy", luminance)
                if reference is not None:
                    timestamp, rgb, events, _ = result
                    hdr = getattr(renderer, "linear_rgb", None)
                    reference_events = reference.sample(srgb_to_linear(rgb) if hdr is None else hdr, timestamp)
                    threshold_rows.append((timestamp, len(reference_events), len(events)))
                pose = renderer.rover_pose() if rover is not None else None
                mounted = rover is not None and getattr(renderer, "aerosol", None) is not None
                if lab.volume is not None and config.get("save_volume_every", 0) and index % config["save_volume_every"] == 0:
                    grids = recording.path / "volume"
                    grids.mkdir(exist_ok=True)
                    np.savez_compressed(grids / f"{index:06d}.npz", extinction=lab.volume.c,
                                         lower=lab.volume.lo, cell=lab.volume.h,
                                         velocity=lab.volume.v.astype(np.float16))
                if config.get("save_optical_depth"):
                    dest = recording.path / "optical_depth"
                    dest.mkdir(exist_ok=True)
                    np.save(dest / f"{index:06d}.npy", renderer.aerosol.tau.astype(np.float16))
                    if index == 0 and getattr(renderer, "_background_frozen", False):
                        rgb0, hdr0, depth0 = renderer._static_background
                        np.savez(recording.path / "background.npz", rgb=rgb0, hdr=hdr0, depth=depth0,
                                 eye=renderer.aerosol.eye, basis=renderer.aerosol.basis)
                recording.add(result, wind, config["dust"]["radius"], pose=pose,
                              chase_rgb=renderer.chase_rgb if rover is not None else None, dynamics=lab.dynamics,
                              camera_pose=renderer.camera_pose() if mounted else None)
            result = recording.finish()
            optics = getattr(renderer, "aerosol", None)
            if optics is not None and optics.sky_mask is not None:
                Image.fromarray(optics.sky_mask.astype(np.uint8) * 255).save(recording.path / "sky_mask.png")
            if reference is not None:
                with (recording.path / "threshold_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("t_us", f"events_at_{reference_threshold:g}",
                                     f"events_at_{config['camera']['threshold']:g}"))
                    writer.writerows(threshold_rows)
            summary.append(result)
            print(result, flush=True)
    finally:
        if hasattr(renderer, "close"):
            renderer.close()
    write_json(output / "metadata.json", {"backend": backend, "recordings": summary})
