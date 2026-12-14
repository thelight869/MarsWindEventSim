"""Reconstruct the seeded particle geometry using the recorded wind commands."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from src.lab import read_json
from src.wind import Dust


def replay(recording):
    environment = read_json(recording / "environment_config.json")
    camera = read_json(recording / "camera_config.json")
    dust_cfg = environment["dust"]
    seed = environment["experiment"]["seed"]
    hz = environment["hz"]
    dust = Dust(dust_cfg, seed)
    with (recording / "wind_labels.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    position = np.asarray(camera["position"], dtype=float)
    forward = np.asarray(camera["target"], dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    basis = np.stack([right, up, forward], axis=1)
    half_width = np.tan(np.deg2rad(camera["hfov"]) / 2)
    half_height = half_width * camera["height"] / camera["width"]
    p90, in_view = [], []
    for index, row in enumerate(rows):
        wind = tuple(float(row[key]) for key in ("speed_m_s", "direction_deg", "concentration"))
        step = dust.step(1 / hz if index else 0, *wind)
        assert len(step) == int(row["particles"])
        p90.append(float(np.percentile(step[:, 0] - dust_cfg["origin"][0], 90)))
        local = (step - position) @ basis
        h, v, z = local.T
        in_view.append(int(np.count_nonzero((z > 0.015) & (np.abs(h) < half_width * z) &
                                           (np.abs(v) < half_height * z))))
    ticks = np.array([int(row["t_us"]) for row in rows])
    assert np.array_equal(ticks, np.rint(np.arange(len(rows)) * 1_000_000 / hz))
    p90, in_view = np.asarray(p90), np.asarray(in_view)
    summaries = []
    for start in range(1, 6):
        selected = (ticks > start * 1_000_000) & (ticks <= (start + 1) * 1_000_000)
        summaries.append({"start_s": start, "end_s": start + 1,
                          "mean_downwind_p90_m": float(p90[selected].mean()),
                          "mean_particles_in_frustum": float(in_view[selected].mean())})
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    design = read_json(args.dataset / "metadata.json")
    print(json.dumps({entry["name"]: replay(args.dataset / entry["name"])
                      for entry in design["recordings"]}, indent=2))
