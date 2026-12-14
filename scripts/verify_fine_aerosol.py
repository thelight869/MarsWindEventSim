"""Verify the fine dust capture and isolate the modeled thermal contribution."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from src.dynamics import ParticleDynamics
from src.lab import ROOT, read_json, write_json
from src.terrain import MarsTerrain
from verify_particle_dynamics import check_capture, read_rows


def verify(path):
    metadata = read_json(path / "metadata.json")
    assert metadata["backend"].startswith("isaac_sim_5.1/evis")
    (run,) = metadata["recordings"]
    folder = path / run["name"]
    env = read_json(folder / "environment_config.json")
    camera = read_json(folder / "camera_config.json")
    labels, ticks, coverage = check_capture(folder, run)
    states = read_rows(folder / "dynamics_samples.csv")
    assert len(ticks) == len(states) == run["frames"]
    assert np.array_equal(ticks, [int(row["t_us"]) for row in states])
    assert np.array_equal(ticks, [round(i * 1e6 / env["hz"]) for i in range(len(ticks))])
    assert camera["aerosol"]["parcel_optical_depth"] > 0
    assert 0 < env["dynamics"]["diameter_um"][0] < env["dynamics"]["diameter_um"][1] < 20
    assert float(labels[-1]["speed_m_s"]) == 0
    assert run["events"] > 0
    cfg = env["dynamics"]
    terrain = MarsTerrain((ROOT / env["scene"]).with_name("terrain.json"))
    x0, y0, z0 = env["scene_anchor_world_m"]

    def ground(x, y):
        return terrain.elevation(x + x0, y + y0) - z0

    clear_field = {**cfg, "field": {**cfg["field"], "thermal_updrafts": []}}
    warm, clear = (ParticleDynamics(env["dust"], setup, env["experiment"]["seed"], ground)
                   for setup in (cfg, clear_field))
    if cfg.get("loft_height_m"):
        lofted = [[], []]
    else:
        lofted = None
    for i, (row, state) in enumerate(zip(labels, states, strict=True)):
        controls = tuple(float(row[key]) for key in ("speed_m_s", "direction_deg", "concentration"))
        dt = 1 / env["hz"] if i else 0
        warm.step(dt, *controls)
        clear.step(dt, *controls)
        if lofted is not None:
            for series, model in zip(lofted, (warm, clear), strict=True):
                series.append(model.diagnostics["lofted"])
        for key, value in warm.diagnostics.items():
            assert (state[key] == "" if value is None else np.isclose(float(state[key]), value, atol=1e-8))
        assert int(row["particles"]) == warm.diagnostics["airborne"]
    assert warm.diagnostics["airborne"] > clear.diagnostics["airborne"] > 0
    assert warm.diagnostics["mean_height_m"] > clear.diagnostics["mean_height_m"]

    frames = sorted((folder / "preview_frames").glob("*.png"))
    assert len(frames) > 1
    for frame in frames:
        with Image.open(frame) as image:
            assert image.size == (2 * camera["width"], 31 + camera["height"])
            image.verify()

    def rgb_frame(index):
        with Image.open(frames[index]) as image:
            return np.asarray(image)[31:, :camera["width"]].astype(np.float32)

    before, gust, after = (rgb_frame(i) for i in (0, round(2.4 / (ticks[-1] / 1e6) * (len(frames) - 1)), -1))
    diff = [np.mean(np.abs(frame - before), axis=-1) for frame in (gust, after)]
    mean_change = [float(change.mean()) for change in diff]
    assert min(mean_change) > 1.0, mean_change
    plume = (ticks >= 1_450_000) & (ticks <= 2_750_000)
    report = {
        "frames": len(ticks),
        "preview_frames": len(frames),
        "events": run["events"],
        "wind_stop_s": 4.35,
        "late_timestamp_s": ticks[-1] / 1e6,
        "late_airborne_with_and_without_thermal": [model.diagnostics["airborne"] for model in (warm, clear)],
        "late_height_m_with_and_without_thermal": [model.diagnostics["mean_height_m"] for model in (warm, clear)],
        "rgb_mean_absolute_difference_gust_late_vs_initial_8bit": mean_change,
        "mean_gust_event_pixel_fraction": float(coverage[plume].mean()),
    }
    threshold_path = folder / "threshold_comparison.csv"
    if threshold_path.is_file():
        threshold = f"events_at_{camera['threshold']:g}"
        paired = read_rows(threshold_path)
        assert np.array_equal(ticks, [int(row["t_us"]) for row in paired])
        reference, = set(paired[0]) - {"t_us", threshold}
        assert np.array_equal([int(row[threshold]) for row in paired], [int(row["events"]) for row in labels])
        reference_total, current_total = (sum(int(row[key]) for row in paired) for key in (reference, threshold))
        assert 0 < current_total < reference_total
        report["paired_threshold_total"] = {reference: reference_total, threshold: current_total}
        report["paired_event_reduction_fraction"] = 1 - current_total / reference_total
    sky_path = folder / "sky_mask.png"
    if camera["aerosol"].get("sky"):
        assert lofted is not None
        with Image.open(sky_path) as mask:
            sky = np.asarray(mask.convert("L")) > 127
        sky_fraction = np.array([float(row["sky_pixel_fraction"]) for row in states])
        sky_dust = np.array([float(row["sky_dust_fraction"]) for row in states])
        assert sky.mean() > 0.08 and np.isclose(sky.mean(), sky_fraction[-1])
        assert sky_dust[0] == 0 and sky_dust.max() > 0.08
        assert max(lofted[0]) > max(lofted[1])
        sky_index = int(np.argmax(sky_dust))
        visible = rgb_frame(round(sky_index * (len(frames) - 1) / (len(ticks) - 1)))
        sky_delta = float(np.mean(np.abs(visible - before)[sky]))
        assert sky_delta > 1
        indices = np.flatnonzero(warm.airborne[:warm.count])
        points = warm.position[indices]
        aloft = indices[points[:, 2] - ground(*points[:, :2].T) >= warm.loft_height]
        assert len(aloft)
        azimuth = np.deg2rad(float(labels[-1]["direction_deg"]))
        last_speed = float(np.mean(warm.velocity[aloft, :2] @ [np.cos(azimuth), np.sin(azimuth)]))
        assert last_speed > 0.5
        report.update({"sky_pixel_fraction": float(sky.mean()), "peak_sky_dust_fraction": float(sky_dust.max()),
                       "peak_sky_dust_time_s": float(ticks[sky_index] / 1e6),
                       "sky_rgb_mean_absolute_difference_8bit": sky_delta,
                       "loft_threshold_m": warm.loft_height,
                       "peak_loft_counts_with_and_without_thermal": [max(series) for series in lofted],
                       "late_loft_counts_with_and_without_thermal": [series[-1] for series in lofted],
                       "late_aloft_downwind_m_s": last_speed})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = verify(args.dataset)
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report, indent=2))
