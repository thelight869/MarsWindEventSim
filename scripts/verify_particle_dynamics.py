"""Check the fixed-camera RTX run and replay its prescribed field on the CPU."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from src.dynamics import ParticleDynamics, SpatialWind
from src.lab import ROOT, read_json, write_json
from src.terrain import MarsTerrain


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check_capture(folder, run):
    camera = read_json(folder / "camera_config.json")
    rows = read_rows(folder / "wind_labels.csv")
    ticks = np.array([int(row["t_us"]) for row in rows])
    with np.load(folder / "events.npz", allow_pickle=False) as events:
        x, y, t, p = (events[key] for key in ("x", "y", "t", "p"))
    assert len(x) == len(y) == len(t) == len(p) == run["events"]
    assert (x.dtype, y.dtype, t.dtype, p.dtype) == (np.uint16, np.uint16, np.int64, np.int8)
    assert np.all(x < camera["width"]) and np.all(y < camera["height"])
    assert np.all(np.isin(p, [-1, 1]))
    assert np.all(np.diff(t) >= 0) and np.all((t > 0) & (t <= ticks[-1]))
    buckets = np.searchsorted(ticks, t, side="left")
    assert np.array_equal(np.bincount(buckets, minlength=len(rows)), [int(row["events"]) for row in rows])
    pixels = camera["width"] * camera["height"]
    unique = np.unique(buckets * pixels + y.astype(int) * camera["width"] + x)
    coverage = np.bincount(unique // pixels, minlength=len(rows)) / pixels
    return rows, ticks, coverage


def plot_run(path, time, speed, states, coverage, control_coverage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#293740", "axes.edgecolor": "#8e9ca2", "text.color": "#293740",
                         "xtick.color": "#47565f", "ytick.color": "#47565f", "font.size": 10})
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 6.5), layout="constrained")
    axes[0].set_title("Mars wind pulse   |   Main Crater, fixed event camera", loc="left", fontsize=15, pad=12)
    for ax in axes:
        ax.axvspan(1.4, 3.1, color="#f2e6d5", alpha=0.65, linewidth=0)
        ax.grid(axis="y", color="#dfe5e8", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].plot(time, speed, color="#364f62", linewidth=2)
    axes[0].set_ylabel("Wind setpoint\n(m/s)")
    axes[0].text(1.46, 6.2, "8 m/s hold", color="#754b2c")
    axes[1].stackplot(time, [int(row["fine_airborne"]) for row in states],
                      [int(row["coarse_airborne"]) for row in states], colors=["#297f86", "#d47f4a"],
                      labels=["100–224 µm", "224–500 µm"])
    axes[1].set_ylabel("Airborne grains")
    axes[1].legend(loc="upper right", frameon=False, ncols=2)
    axes[2].plot(time, coverage * 100, color="#984e31", linewidth=1.4, label="Wind and sand")
    axes[2].plot(time, control_coverage * 100, color="#617681", linewidth=1,
                 alpha=0.85, label="Empty bed")
    axes[2].set_ylabel("Event pixels (%)")
    axes[2].set_xlabel("Simulation time (s)")
    axes[2].legend(loc="upper right", frameon=False)
    axes[2].set_xlim(time[0], time[-1])
    for ax in axes:
        ax.set_ylim(bottom=0)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def verify(path, plot=None):
    metadata = read_json(path / "metadata.json")
    assert metadata["backend"].startswith("isaac_sim_5.1/evis")
    captures = {run["name"]: run for run in metadata["recordings"]}
    run = captures["gust_decay_settling"]
    control = captures["empty_bed_control"]
    folder = path / run["name"]
    env = read_json(folder / "environment_config.json")
    assert env["warmup_frames"] > 0
    states = read_rows(folder / "dynamics_samples.csv")
    control_states = read_rows(path / control["name"] / "dynamics_samples.csv")
    rows, ticks, coverage = check_capture(folder, run)
    control_rows, control_ticks, control_coverage = check_capture(path / control["name"], control)
    assert len(ticks) == len(states) == len(control_states) == run["frames"] == control["frames"]
    assert len(ticks) == round(env["experiment"]["seconds"] * env["hz"]) + 1
    assert np.array_equal(ticks, [round(i * 1e6 / env["hz"]) for i in range(len(rows))])
    assert np.array_equal(ticks, [int(row["t_us"]) for row in states])
    assert np.array_equal(ticks, control_ticks)
    assert np.array_equal(ticks, [int(row["t_us"]) for row in control_states])
    assert all(int(row[key]) == 0 for row in control_states
               for key in ("population", "airborne", "entrained", "deposited", "outflow"))
    assert all(row[key] == control_row[key] for row, control_row in zip(rows, control_rows, strict=True)
               for key in ("speed_m_s", "direction_deg"))

    terrain = MarsTerrain((ROOT / env["scene"]).with_name("terrain.json"))
    ax, ay, az = env["scene_anchor_world_m"]

    def ground(x, y):
        return terrain.elevation(x + ax, y + ay) - az

    cfg = env["dynamics"]
    seed = env["experiment"]["seed"]
    original = ParticleDynamics(env["dust"], cfg, seed, ground)
    uniform = ParticleDynamics(env["dust"], {**cfg, "field": {**cfg["field"], "decay_length_m": 0}},
                               seed, ground)
    downstream = np.full((2, len(ticks)), np.nan)
    previous = 0
    for i, (row, state) in enumerate(zip(rows, states, strict=True)):
        wind = tuple(float(row[key]) for key in ("speed_m_s", "direction_deg", "concentration"))
        dt = 1 / env["hz"] if i else 0
        positions = original.step(dt, *wind)
        for key, expected in original.diagnostics.items():
            if expected is None:
                assert state[key] == "", (i, key, state[key])
            else:
                assert np.isclose(float(state[key]), expected, atol=1e-9), (i, key, state[key], expected)
        d = original.diagnostics
        assert len(positions) == int(row["particles"]) == d["airborne"]
        assert d["airborne"] + d["bed"] == d["population"]
        if i:
            assert d["airborne"] == previous + d["entrained"] - d["deposited"] - d["outflow"]
        previous = d["airborne"]
        uniform_positions = uniform.step(dt, *wind)
        for j, points in enumerate((positions, uniform_positions)):
            if len(points):
                downstream[j, i] = np.quantile(points[:, 0], 0.9)

    airborne = np.array([int(state["airborne"]) for state in states])
    speed = np.array([float(row["speed_m_s"]) for row in rows])
    plateau = (ticks >= 1_400_000) & (ticks <= 3_100_000)
    still = ticks <= 500_000
    settled = ticks >= 6_500_000
    assert not airborne[still].any() and not airborne[settled].any()
    assert np.count_nonzero(airborne[plateau]) == np.count_nonzero(plateau)
    assert sum(int(state["deposited"]) for state in states) > 0
    assert coverage[plateau].mean() > control_coverage[plateau].mean(), (
        coverage[plateau].mean(), control_coverage[plateau].mean())
    p90 = np.mean(downstream[:, plateau], axis=1)
    assert p90[0] < p90[1]
    with Image.open(folder / "comparison.png") as image:
        image.verify()
    preview_frames = folder / "preview_frames"
    if preview_frames.is_dir():
        frames = sorted(preview_frames.glob("*.png"))
        assert len(frames) > 1
        for frame in frames:
            with Image.open(frame) as image:
                image.verify()
    else:
        with Image.open(folder / "preview.gif") as image:
            assert image.n_frames > 1
    field = SpatialWind({**cfg["field"], "vortices": [], "turbulence_m_s": 0}, seed)
    x_line = np.asarray([cfg["field"]["origin_xy_m"][0], cfg["field"]["origin_xy_m"][0] + 10])
    heights = ground(x_line, np.zeros(2))
    line_points = np.column_stack((x_line, np.zeros(2), heights + cfg["entrainment"]["reference_height_m"]))
    if plot:
        plot_run(plot, ticks / 1e6, speed, states, coverage, control_coverage)
    return {
        "frames": len(rows), "events": run["events"], "peak_airborne": int(max(airborne)),
        "control_events": control["events"], "population": int(states[-1]["population"]),
        "first_lift_s": float(ticks[np.flatnonzero(airborne)[0]] / 1e6),
        "last_airborne_s": float(ticks[np.flatnonzero(airborne)[-1]] / 1e6),
        "mean_plateau_pixel_coverage": float(coverage[plateau].mean()),
        "mean_plateau_control_pixel_coverage": float(control_coverage[plateau].mean()),
        "mean_initial_pixel_coverage": float(coverage[still].mean()),
        "mean_settled_pixel_coverage": float(coverage[settled].mean()),
        "plateau_mean_downstream_p90_m_decay_uniform": p90.tolist(),
        "mean_flow_10m_probe_m_s": field.sample(line_points, 2, float(speed.max()), 0, heights)[:, 0].tolist(),
        **{key: sum(int(state[key]) for state in states) for key in ("entrained", "deposited", "outflow")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = verify(args.dataset, args.plot)
    if args.report:
        write_json(args.report, result)
    print(json.dumps(result, indent=2))
