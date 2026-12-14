import csv
import json
from pathlib import Path

import numpy as np


root = Path("datasets/isaac-crater-rover/crater_rover_drive")
with (root / "rover_poses.csv").open(newline="", encoding="utf-8") as stream:
    pose = list(csv.DictReader(stream))
with (root / "wind_labels.csv").open(newline="", encoding="utf-8") as stream:
    wind = list(csv.DictReader(stream))
ticks = np.array([int(row["t_us"]) for row in pose])
assert np.array_equal(ticks, [int(row["t_us"]) for row in wind])
assert len(ticks) == 385 and ticks[0] == 0 and ticks[-1] == 8_000_000
xyz = np.array([[float(row[f"rover_{axis}_m"]) for axis in "xyz"] for row in pose])
camera = np.array([[float(row[f"camera_{axis}_m"]) for axis in "xyz"] for row in pose])
mount_offset = np.linalg.norm(camera - xyz, axis=1)
assert np.ptp(mount_offset) < 1e-6
assert np.linalg.norm(xyz[-1] - xyz[0]) > 3
assert np.linalg.norm(camera[-1] - camera[0]) > 3
assert np.ptp([float(row["yaw_deg"]) for row in pose]) > 15
assert np.all(xyz[ticks >= 5_250_000] == xyz[-1])
booked = np.array([int(row["events"]) for row in wind])
with np.load(root / "events.npz", allow_pickle=False) as events:
    indices = np.searchsorted(ticks, events["t"])
    assert np.array_equal(ticks[indices], events["t"])
    assert np.all(events["x"] < 384) and np.all(events["y"] < 216)
    assert np.array_equal(np.unique(events["p"]), [-1, 1])
    assert np.array_equal(np.bincount(indices, minlength=len(ticks)), booked)
phases = {
    "parked_without_dust": (1_100_000, 1_490_000),
    "moving_without_dust": (2_500_000, 5_150_000),
    "parked_with_dust": (6_400_000, 8_010_000),
}
means = {key: float(booked[(ticks >= interval[0]) & (ticks < interval[1])].mean())
         for key, interval in phases.items()}
assert means["moving_without_dust"] > 4 * means["parked_without_dust"], means
assert max(int(row["particles"]) for row in wind if row["t_us"] != "8000000" and
           int(row["t_us"]) < 6_000_000) == 0
assert min(int(row["particles"]) for row in wind if int(row["t_us"]) >= 6_400_000) > 0
result = {
    "samples": len(ticks),
    "total_events": int(booked.sum()),
    "rover_displacement_m": float(np.linalg.norm(xyz[-1] - xyz[0])),
    "camera_displacement_m": float(np.linalg.norm(camera[-1] - camera[0])),
    "heading_start_and_end_deg": [float(pose[0]["yaw_deg"]), float(pose[-1]["yaw_deg"])],
    "mean_events_per_frame": means,
}
print(json.dumps(result, ensure_ascii=False, indent=2))
