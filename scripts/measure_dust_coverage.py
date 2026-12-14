"""Measure the spatial footprint of RTX dust events on the gust plateau.

Both positional arguments are single-recording folders that contain
``camera_config.json``, ``wind_labels.csv`` and ``events.npz``.  Event times
are microseconds and pixel coordinates are zero-indexed.  The measurement
window is the inclusive interval 1.4-3.1 s.

The command prints a JSON report to stdout and optionally writes it with
``--output``.  Missing input files are reported per recording; the exit code
is 2 when a required file is missing and 0 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

WINDOW_START_US = 1_400_000
WINDOW_END_US = 3_100_000
REQUIRED_FILES = ("camera_config.json", "wind_labels.csv", "events.npz")

DEFINITIONS = {
    "time": (
        "Event and label times are integer microseconds. The window is the "
        "inclusive interval [1400000, 3100000] us."
    ),
    "span": (
        "P05/P95 are the 5th/95th percentiles of zero-indexed event pixel x "
        "(horizontal) and y (vertical) inside the window. span_px is "
        "P95-P05 in pixels; span_fraction divides that span by the camera "
        "width (x) or height (y). Both are null when the window has no events."
    ),
    "regions_3x3": (
        "Nine equal-width bins over the frame, row-major starting at the "
        "top-left. counts are window event counts; fractions divide by the "
        "window event total and are null when no events were recorded."
    ),
    "active_pixel_fraction": (
        "For every wind_labels sample whose t_us lies in the window, assign "
        "each event with searchsorted(ticks, t, side='left'), count its "
        "unique (x, y) pixels, divide by width*height, then average over the "
        "window samples. This is the mean per-sample active-pixel fraction."
    ),
    "sparse": (
        "With zero window events P05/P95 and region fractions are null, "
        "region counts are zero and the mean active-pixel fraction is 0. With "
        "only a few events the quantiles are still computed from every window "
        "event, so they can collapse to one row/column and should not be read "
        "as a smooth spatial distribution."
    ),
    "totals": (
        "events_total counts events inside the window; "
        "events_total_recording counts the whole events.npz."
    ),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_labels(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "t_us" not in rows[0]:
        raise ValueError("wind_labels.csv has no t_us column")
    ticks = np.array([int(row["t_us"]) for row in rows], dtype=np.int64)
    if np.any(np.diff(ticks) < 0):
        raise ValueError("wind_labels.csv t_us is not sorted")
    return ticks


def load_events(path: Path):
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in ("x", "y", "t") if key not in data]
        if missing:
            raise ValueError(f"events.npz lacks {', '.join(missing)}")
        x = data["x"].astype(np.int64)
        y = data["y"].astype(np.int64)
        t = data["t"].astype(np.int64)
    if not (len(x) == len(y) == len(t)):
        raise ValueError("events.npz x/y/t lengths differ")
    return x, y, t


def analyse(folder: Path, slot: str) -> dict:
    folder = folder.resolve()
    files = {name: (folder / name).is_file() for name in REQUIRED_FILES}
    missing = [name for name, present in files.items() if not present]
    result = {
        "slot": slot,
        "label": f"{folder.parent.name}/{folder.name}",
        "path": str(folder),
        "files": files,
        "missing": missing,
        "errors": [],
        "notes": [],
        "resolution": None,
        "window": {
            "start_us": WINDOW_START_US,
            "end_us": WINDOW_END_US,
            "inclusive": True,
        },
        "samples_in_window": None,
        "events_total": None,
        "events_total_recording": None,
        "quantiles_defined": False,
        "span_px": {"x": None, "y": None},
        "span_fraction": {"x": None, "y": None},
        "regions_3x3": {"counts": None, "fractions": None},
        "active_pixel_fraction": {
            "mean": None,
            "samples_with_events": None,
            "min": None,
            "max": None,
        },
    }
    if missing:
        result["notes"].append(
            "Missing required file(s): " + ", ".join(missing)
            + "; statistics that depend on them are null."
        )

    width = height = None
    camera = None
    if files["camera_config.json"]:
        try:
            camera = read_json(folder / "camera_config.json")
            width = int(camera["width"])
            height = int(camera["height"])
            if width <= 0 or height <= 0:
                raise ValueError("width and height must be positive")
            result["resolution"] = {
                "width": width,
                "height": height,
                "pixels": width * height,
            }
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            result["errors"].append(f"camera_config.json: {exc}")
            width = height = None

    ticks = None
    if files["wind_labels.csv"]:
        try:
            ticks = read_labels(folder / "wind_labels.csv")
        except (KeyError, TypeError, ValueError, csv.Error) as exc:
            result["errors"].append(f"wind_labels.csv: {exc}")

    events = None
    if files["events.npz"]:
        try:
            events = load_events(folder / "events.npz")
        except Exception as exc:  # corrupt/truncated npz or wrong schema
            result["errors"].append(f"events.npz: {exc}")

    if ticks is not None:
        sample_mask = (ticks >= WINDOW_START_US) & (ticks <= WINDOW_END_US)
        result["samples_in_window"] = int(np.count_nonzero(sample_mask))

    if events is None:
        return result

    x, y, t = events
    result["events_total_recording"] = int(len(t))
    in_window = (t >= WINDOW_START_US) & (t <= WINDOW_END_US)
    xw, yw, tw = x[in_window], y[in_window], t[in_window]
    total = len(xw)
    result["events_total"] = total

    xc = yc = None
    if width is not None and height is not None:
        xc = np.clip(xw, 0, width - 1)
        yc = np.clip(yw, 0, height - 1)
        if total:
            outside = (xw < 0) | (xw >= width) | (yw < 0) | (yw >= height)
            if np.any(outside):
                result["errors"].append(
                    f"{int(np.count_nonzero(outside))} window events lie "
                    "outside the configured image; they are clamped to the "
                    "nearest border pixel"
                )

    if total:
        result["quantiles_defined"] = True
        qx = np.quantile(xw, [0.05, 0.95])
        qy = np.quantile(yw, [0.05, 0.95])
        result["span_px"] = {
            "x": {
                "p05": float(qx[0]),
                "p95": float(qx[1]),
                "span": float(qx[1] - qx[0]),
            },
            "y": {
                "p05": float(qy[0]),
                "p95": float(qy[1]),
                "span": float(qy[1] - qy[0]),
            },
        }
        if width is not None and height is not None:
            result["span_fraction"] = {
                "x": float(qx[1] - qx[0]) / width,
                "y": float(qy[1] - qy[0]) / height,
            }

    if xc is not None:
        if total:
            column = np.minimum((xc * 3) // width, 2)
            row = np.minimum((yc * 3) // height, 2)
            counts = np.bincount(row * 3 + column, minlength=9).reshape(3, 3)
            result["regions_3x3"] = {
                "counts": counts.astype(int).tolist(),
                "fractions": (counts / total).tolist(),
            }
        else:
            result["regions_3x3"] = {
                "counts": [[0] * 3 for _ in range(3)],
                "fractions": None,
            }

    if (ticks is not None and xc is not None
            and result["samples_in_window"]):
        chosen = np.flatnonzero(
            (ticks >= WINDOW_START_US) & (ticks <= WINDOW_END_US)
        )
        first = int(chosen[0])
        last = int(chosen[-1])
        indices = np.searchsorted(ticks, tw, side="left")
        usable = (indices >= first) & (indices <= last)
        if np.any(~usable):
            result["errors"].append(
                f"{int(np.count_nonzero(~usable))} window events could not be "
                "assigned to a window sample and were excluded from the "
                "active-pixel fraction"
            )
        ordinal = indices[usable] - first
        pixels = width * height
        keys = (
            ordinal * pixels
            + yc[usable] * width
            + xc[usable]
        )
        unique = np.unique(keys)
        per_sample = np.bincount(unique // pixels,
                                 minlength=len(chosen))[:len(chosen)]
        fractions = per_sample / pixels
        result["active_pixel_fraction"] = {
            "mean": float(fractions.mean()),
            "samples_with_events": int(np.count_nonzero(per_sample)),
            "min": float(fractions.min()),
            "max": float(fractions.max()),
        }

    if total == 0:
        result["notes"].append(
            "No events in the window. P05/P95 spans and region fractions are "
            "null; region counts are zero. The active-pixel fraction is 0 "
            "over the window samples when labels and camera metadata exist."
        )
    elif total < 100:
        result["notes"].append(
            f"Sparse window ({total} events). P05/P95 are computed from all "
            "window events and may coincide; treat the span as a coarse "
            "occupancy indicator, not a smooth distribution."
        )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs=2, type=Path,
                        metavar=("OLD_FOLDER", "NEW_FOLDER"))
    parser.add_argument("--output", type=Path,
                        help="optional path for the JSON report")
    args = parser.parse_args(argv)

    report = {
        "window": {
            "start_us": WINDOW_START_US,
            "end_us": WINDOW_END_US,
            "inclusive": True,
        },
        "definitions": DEFINITIONS,
        "recordings": [
            analyse(args.folders[0], "old"),
            analyse(args.folders[1], "new"),
        ],
    }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 2 if any(rec["missing"] for rec in report["recordings"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
