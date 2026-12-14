"""Inspect a recorded suite and test frame/event/label alignment."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def motion(x, y, t, p, ticks, start, end, shape, max_shift=10):
    """Estimate horizontal event displacement from same-polarity frame correlations."""
    height, width = shape
    images = np.zeros((len(ticks), height, width, 2), dtype=np.uint8)
    index = np.searchsorted(ticks, t, side="left")
    images[index, y, x, (p > 0).astype(np.int8)] = 1.0
    rows = np.flatnonzero((ticks > start) & (ticks < end))
    pad = max_shift + 2
    a = images[rows[:-2]][:, :, pad:-pad, :]
    scores = []
    for shift in range(-max_shift, max_shift + 1):
        b = images[rows[2:]][:, :, pad + shift:width - pad + shift, :]
        scores.append(int(np.count_nonzero(a & b)))
    return int(np.argmax(scores) - max_shift)


def check_run(path):
    data = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    assert len(data["recordings"]) == 8, "Expected eight recordings"
    results = {}
    settled = {}
    for rec in data["recordings"]:
        name = rec["name"]
        folder = path / name
        with (folder / "wind_labels.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ticks = np.array([int(r["t_us"]) for r in rows])
        assert len(rows) == rec["frames"] == 145
        assert ticks[0] == 0 and ticks[-1] == 3_000_000 and np.all(np.diff(ticks) > 0)
        if name == "low_to_high_step":
            assert float(rows[71]["speed_m_s"]) == 1 and float(rows[72]["speed_m_s"]) == 6
        if name == "high_to_low_linear":
            assert np.isclose(float(rows[72]["speed_m_s"]), 3.5)
        if name == "concentration_step_at_3":
            assert int(rows[71]["particles"]) < int(rows[72]["particles"])
            assert all(float(r["speed_m_s"]) == 3 for r in rows)

        camera = json.loads((folder / "camera_config.json").read_text(encoding="utf-8"))
        shape = camera["height"], camera["width"]
        with np.load(folder / "events.npz", allow_pickle=False) as f:
            assert set(f.files) == {"x", "y", "t", "p"}
            x, y, t, p = (f[k] for k in ("x", "y", "t", "p"))
        assert len(x) == len(y) == len(t) == len(p) == rec["events"]
        assert x.dtype == np.uint16 and y.dtype == np.uint16 and t.dtype == np.int64 and p.dtype == np.int8
        assert np.all(x < shape[1]) and np.all(y < shape[0]) and np.all(np.isin(p, [-1, 1]))
        assert np.all(np.diff(t) >= 0) and np.all((t > 0) & (t <= ticks[-1]))
        intervals = np.searchsorted(ticks, t, side="left")
        assert np.array_equal(np.bincount(intervals, minlength=len(rows)), [int(r["events"]) for r in rows])
        if name == "still" and data["backend"].startswith("cpu_"):
            assert len(t) == 0, "CPU render must be identical with all particles frozen"
        elif name != "still":
            assert len(t) > 0 and len(np.unique(p)) == 2
        with Image.open(folder / "comparison.png") as picture:
            picture.verify()
        with Image.open(folder / "preview.gif") as video:
            assert video.n_frames > 1
        settled[name] = sum(int(row["events"]) for row in rows if int(row["t_us"]) >= 1_000_000)
        results[name] = {"events": len(t), "frames": len(rows), "events_from_1s": settled[name]}
        if name in ("low_1", "medium_3", "high_6"):
            results[name]["event_dx_px_per_2_samples"] = motion(x, y, t, p, ticks, 350_000, 1_400_000, shape)
        if name == "direction_step_0_to_180":
            before = motion(x, y, t, p, ticks, 350_000, 1_400_000, shape)
            after = motion(x, y, t, p, ticks, 1_850_000, 2_900_000, shape)
            assert before > 0 and after < 0, (before, after)
            results[name]["event_dx_px_per_2_samples"] = [before, after]
    speeds = [results[name]["event_dx_px_per_2_samples"] for name in ("low_1", "medium_3", "high_6")]
    assert 0 < speeds[0] < speeds[1] < speeds[2], speeds
    assert all(count > 4 * settled["still"] for name, count in settled.items() if name != "still"), settled
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_run(args.dataset), indent=2))
