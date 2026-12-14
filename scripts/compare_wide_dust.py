"""Validate and render the previous and wider dust recordings together."""
import csv
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.verify_dataset import motion
from src.events import EVENT_DTYPE
from src.lab import comparison, read_json, write_json


def read_recording(folder):
    camera = read_json(folder / "camera_config.json")
    shape = camera["height"], camera["width"]
    with (folder / "wind_labels.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ticks = np.array([int(row["t_us"]) for row in rows])
    assert len(ticks) == 145 and ticks[-1] == 3_000_000
    with np.load(folder / "events.npz", allow_pickle=False) as data:
        events = np.empty(len(data["t"]), dtype=EVENT_DTYPE)
        for field in EVENT_DTYPE.names:
            events[field] = data[field]
    x, y, t, p = (events[field] for field in EVENT_DTYPE.names)
    indices = np.searchsorted(ticks, t)
    assert np.array_equal(ticks[indices], t)
    assert np.all(np.diff(t) >= 0) and np.array_equal(np.unique(p), [-1, 1])
    assert x.max() < shape[1] and y.max() < shape[0]
    counts = np.bincount(indices, minlength=len(ticks))
    assert np.array_equal(counts, [int(row["events"]) for row in rows])
    pixels_per_frame = shape[0] * shape[1]
    active = np.unique(indices * pixels_per_frame + y.astype(np.int64) * shape[1] + x)
    coverage = np.bincount(active // pixels_per_frame, minlength=len(ticks))
    settled = ticks > 1_000_000
    span = np.percentile(x[t > 1_000_000], [10, 90])
    metrics = {
        "threshold": camera["threshold"], "particles": int(rows[-1]["particles"]),
        "events_per_sample": float(counts[settled].mean()),
        "active_pixels_percent": float(100 * coverage[settled].mean() / pixels_per_frame),
        "horizontal_event_span_p10_p90_px": span.tolist(),
        "horizontal_event_shift_px_per_2_samples": motion(x, y, t, p, ticks, 1_000_000, 2_950_000, shape),
    }
    return events, metrics


def make_comparison(previous, wider, target):
    folders = (previous, wider)
    names = ("Previous dust", "Wider, sparse dust")
    streams, metrics = zip(*(read_recording(folder) for folder in folders))
    assert all(item["threshold"] == 0.24 for item in metrics)
    frame_size = (768, 494)
    encoder_command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-n",
                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "768x494", "-r", "16", "-i", "-",
                       "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", str(target)]
    with (Image.open(previous / "preview.gif") as old_preview,
          Image.open(wider / "preview.gif") as new_preview,
          subprocess.Popen(encoder_command, stdin=subprocess.PIPE) as encoder):
        assert old_preview.n_frames == new_preview.n_frames == 49
        for index in range(old_preview.n_frames):
            tick = round(index * 1_000_000 / 16)
            frame = Image.new("RGB", frame_size)
            for row, (name, events, gif) in enumerate(zip(names, streams, (old_preview, new_preview), strict=True)):
                gif.seek(index)
                rgb = np.asarray(gif.convert("RGB"))[31:, :384]
                start = np.searchsorted(events["t"], tick)
                end = np.searchsorted(events["t"], tick, side="right")
                panel = comparison(rgb, events[start:end], f"{index / 16:.2f}s   {name}",
                                   rgb_brightness=1.7, show_coverage=True)
                frame.paste(panel, (0, row * 247))
            if index == 32:
                frame.save(target.with_suffix(".png"))
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        assert encoder.wait() == 0
    decoded = imageio_ffmpeg.read_frames(str(target))
    assert next(decoded)["size"] == frame_size and sum(1 for _ in decoded) == 49
    result = dict(zip(("previous", "wide"), metrics, strict=True))
    write_json(target.with_suffix(".json"), result)
    print(result)


if __name__ == "__main__":
    make_comparison(*(Path(arg) for arg in sys.argv[1:]))
