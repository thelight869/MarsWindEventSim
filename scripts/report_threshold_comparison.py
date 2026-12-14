"""Verify paired RTX recordings and generate the same-time visual comparison."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))

from scripts.verify_dataset import motion
from src.events import EVENT_DTYPE
from src.lab import comparison, read_json, write_json


root = Path(sys.argv[1])
metadata = read_json(root / "metadata.json")
assert metadata["paired_hdr_frames"]
tables = []
samples = []
metrics = {}
for entry in metadata["recordings"]:
    folder = root / entry["name"]
    camera = read_json(folder / "camera_config.json")
    width, height = camera["width"], camera["height"]
    with (folder / "wind_labels.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ticks = np.array([int(row.pop("t_us")) for row in rows])
    booked = np.array([int(row.pop("events")) for row in rows])
    tables.append((ticks, rows))
    assert len(ticks) == entry["frames"] == 145 and ticks[-1] == 3_000_000
    with np.load(folder / "events.npz", allow_pickle=False) as data:
        raw = np.empty(entry["events"], dtype=EVENT_DTYPE)
        for field in EVENT_DTYPE.names:
            raw[field] = data[field]
    x, y, t, p = (raw[field] for field in EVENT_DTYPE.names)
    assert x.max() < width and y.max() < height
    assert np.all(np.diff(t) >= 0) and np.array_equal(np.unique(p), [-1, 1])
    indices = np.searchsorted(ticks, t)
    assert np.array_equal(ticks[indices], t)
    assert np.array_equal(np.bincount(indices, minlength=len(ticks)), booked)
    active = np.unique(indices * width * height + y.astype(np.int64) * width + x)
    covered = np.bincount(active // (width * height), minlength=len(ticks))
    selected = ticks > 1_000_000
    metrics[entry["name"]] = {
        "threshold": camera["threshold"], "total_events": len(t),
        "events_per_sample_1_to_3s": float(booked[selected].mean()),
        "active_pixels_pct_1_to_3s": float(100 * covered[selected].mean() / (width * height)),
        "horizontal_shift_px_per_2_samples": motion(x, y, t, p, ticks, 1_000_000, 2_950_000, (height, width)),
    }
    samples.append((camera["threshold"], raw[t == 2_000_000]))

assert len(tables) == 2 and np.array_equal(tables[0][0], tables[1][0]) and tables[0][1] == tables[1][1]
with Image.open(root / "threshold_0.16" / "preview.gif") as video:
    video.seek(32)
    rgb = np.asarray(video.convert("RGB"))[31:, :width]
panels = [comparison(rgb, events, f"2.00s   EVIS C={threshold:.2f}",
                     rgb_brightness=1.7, show_coverage=True) for threshold, events in samples]
figure = Image.new("RGB", (panels[0].width, sum(panel.height for panel in panels)))
figure.paste(panels[0], (0, 0))
figure.paste(panels[1], (0, panels[0].height))
figure.save(root / "threshold_comparison_2s.png")
write_json(root / "verification.json", metrics)
print(metrics)
