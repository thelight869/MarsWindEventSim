"""Validate and summarize the paired Jezero wind-decay pilot."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.verify_dataset import motion
from src.lab import read_json
from src.wind import wind_at


def analyze_recording(folder, design, entry):
    camera = read_json(folder / "camera_config.json")
    environment = read_json(folder / "environment_config.json")
    assert environment["experiment"] == design
    hz = 48
    assert environment["hz"] == hz and camera["threshold"] == 0.24
    with (folder / "wind_labels.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == entry["frames"] == 289
    times = np.arange(len(rows)) / hz
    ticks = np.array([int(row["t_us"]) for row in rows])
    assert np.array_equal(ticks, np.rint(times * 1e6))
    fields = ("speed_m_s", "direction_deg", "concentration")
    wind = np.array([[float(row[key]) for key in fields] for row in rows])
    assert np.allclose(wind, [wind_at(design["schedule"], time) for time in times], rtol=0, atol=1e-10)
    assert all(int(row["particles"]) == 336 for row in rows)

    with np.load(folder / "events.npz", allow_pickle=False) as raw:
        x, y, t, p = (raw[key] for key in ("x", "y", "t", "p"))
    height, width = camera["height"], camera["width"]
    assert (height, width) == (216, 384)
    assert len(x) == len(y) == len(t) == len(p) == entry["events"]
    assert np.all(x < width) and np.all(y < height) and np.all(np.isin(p, [-1, 1]))
    assert np.all(np.diff(t) >= 0)
    frame = np.searchsorted(ticks, t)
    assert np.array_equal(ticks[frame], t)
    event_counts = np.bincount(frame, minlength=len(rows))
    assert np.array_equal(event_counts, [int(row["events"]) for row in rows])
    area = width * height
    unique_pixels = np.unique(frame * area + y.astype(np.int64) * width + x)
    fractions = np.bincount(unique_pixels // area, minlength=len(rows)) / area * 100

    metrics = {key: [] for key in ("wind", "shift", "event_count", "coverage")}
    for start in range(1, 6):
        left, right = start * 1_000_000, (start + 1) * 1_000_000
        window = (ticks > left) & (ticks <= right)
        metrics["wind"].append(float(wind[window, 0].mean()))
        metrics["event_count"].append(float(event_counts[window].mean()))
        metrics["coverage"].append(float(fractions[window].mean()))
        metrics["shift"].append(None if entry["name"] == "still" else
                                motion(x, y, t, p, ticks, left, right + 1, (height, width), max_shift=18))
    return metrics


def analyze(dataset):
    design = read_json(PROJECT / "configs/experiments-wind-decay.json")["experiments"]
    observed = read_json(dataset / "metadata.json")["recordings"]
    assert [entry["name"] for entry in observed] == [entry["name"] for entry in design]
    series = {entry["name"]: analyze_recording(dataset / entry["name"], run, entry)
              for run, entry in zip(design, observed, strict=True)}
    seeds = sorted({run["seed"] for run in design if run["name"] != "still"})
    means = {}
    for group in ("constant", "decay"):
        values = [series[f"{group}_{seed}"] for seed in seeds]
        means[group] = {key: np.mean([item[key] for item in values], axis=0).tolist() for key in values[0]}
    paired_tail_delta = {
        str(seed): {key: series[f"decay_{seed}"][key][-1] - series[f"constant_{seed}"][key][-1]
                    for key in ("shift", "event_count", "coverage")}
        for seed in seeds
    }
    return {"window_s": [[start, start + 1] for start in range(1, 6)], "series": series,
            "means": means, "paired_tail_delta": paired_tail_delta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.dataset), indent=2))
