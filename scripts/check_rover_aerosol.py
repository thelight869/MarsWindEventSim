"""Validate one rover-mounted aerosol recording and return a JSON report.

The recording folder must contain ``events.npz``, ``wind_labels.csv``,
``rover_poses.csv``, ``dynamics_samples.csv`` and ``camera_config.json``.
``live_controls.csv`` is optional.

Mandatory checks: at least one event, events aligned to the shared frame
timeline and pixel bounds, identical t_us axes across wind/pose/dynamics,
vehicle displacement, moving onboard camera, populated sky/lofted diagnostics.

Exit code is 0 when there are no failures and 1 otherwise (the JSON is still
printed).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REQUIRED = (
    "events.npz",
    "wind_labels.csv",
    "rover_poses.csv",
    "dynamics_samples.csv",
    "camera_config.json",
)
LIVE_FIELDS = (
    "event_threshold",
    "lift_threshold_m_s",
    "thermal_multiplier",
    "aloft_multiplier",
)


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def column(rows, name):
    return np.array([float(row[name]) for row in rows], dtype=float)


def check(folder: Path) -> dict:
    folder = folder.resolve()
    files = {name: (folder / name).is_file() for name in REQUIRED}
    live_path = folder / "live_controls.csv"
    files["live_controls.csv"] = live_path.is_file()
    missing = [name for name in REQUIRED if not files[name]]
    failures = []
    warnings = []
    if missing:
        failures.append("missing required file(s): " + ", ".join(missing))

    report = {
        "ok": False,
        "recording": str(folder),
        "files": files,
        "missing": missing,
        "failures": failures,
        "warnings": warnings,
        "checks": {},
    }

    camera = None
    if files["camera_config.json"]:
        try:
            camera = json.loads((folder / "camera_config.json").read_text(encoding="utf-8"))
            width, height = int(camera["width"]), int(camera["height"])
            if width <= 0 or height <= 0:
                raise ValueError("non-positive resolution")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            failures.append(f"camera_config.json: {exc}")
            camera = None
    if camera is not None:
        report["checks"]["camera_config"] = {
            "width": int(camera["width"]),
            "height": int(camera["height"]),
            "hfov": camera.get("hfov"),
        }

    wind = poses = states = None
    ticks = None
    if files["wind_labels.csv"]:
        try:
            wind = read_rows(folder / "wind_labels.csv")
            ticks = np.array([int(row["t_us"]) for row in wind], dtype=np.int64)
            if len(ticks) == 0 or np.any(np.diff(ticks) <= 0):
                raise ValueError("t_us must be non-empty and strictly increasing")
        except (KeyError, TypeError, ValueError, csv.Error) as exc:
            failures.append(f"wind_labels.csv: {exc}")
    if files["rover_poses.csv"]:
        try:
            poses = read_rows(folder / "rover_poses.csv")
            pose_ticks = np.array([int(row["t_us"]) for row in poses], dtype=np.int64)
        except (KeyError, TypeError, ValueError, csv.Error) as exc:
            failures.append(f"rover_poses.csv: {exc}")
            poses = None
    if files["dynamics_samples.csv"]:
        try:
            states = read_rows(folder / "dynamics_samples.csv")
            state_ticks = np.array([int(row["t_us"]) for row in states], dtype=np.int64)
        except (KeyError, TypeError, ValueError, csv.Error) as exc:
            failures.append(f"dynamics_samples.csv: {exc}")
            states = None

    if ticks is not None and poses is not None and states is not None:
        same = (np.array_equal(ticks, pose_ticks)
                and np.array_equal(ticks, state_ticks))
        report["checks"]["timeline"] = {
            "frames": int(len(ticks)),
            "start_us": int(ticks[0]),
            "end_us": int(ticks[-1]),
            "unique_dt_us": sorted({int(value) for value in np.diff(ticks)}),
            "wind_pose_dynamics_equal": bool(same),
            "pose_frames": int(len(pose_ticks)),
            "dynamics_frames": int(len(state_ticks)),
        }
        if not same:
            failures.append("wind_labels, rover_poses and dynamics_samples t_us axes differ")

    if files["events.npz"]:
        try:
            with np.load(folder / "events.npz", allow_pickle=False) as data:
                keys = set(data.files)
                if not {"x", "y", "t", "p"} <= keys:
                    raise ValueError("events.npz lacks x/y/t/p")
                x = data["x"]
                y = data["y"]
                t = data["t"]
                p = data["p"]
            if not (len(x) == len(y) == len(t) == len(p)):
                raise ValueError("events.npz x/y/t/p lengths differ")
            events = {"total": int(len(t)), "pixels": int(len(np.unique(
                y.astype(np.int64) * (int(camera["width"]) if camera else 1)
                + x.astype(np.int64)
            )))}
            if len(t) == 0:
                failures.append("events.npz contains no events")
            if not np.all(np.isin(p, [-1, 1])):
                failures.append("event polarity outside {-1, +1}")
            if not np.all(np.diff(t) >= 0):
                failures.append("event t_us is not sorted")
            if camera is not None:
                if not (np.all(x >= 0) and np.all(x < int(camera["width"]))
                        and np.all(y >= 0) and np.all(y < int(camera["height"]))):
                    failures.append("event pixels outside camera bounds")
                events["x_range"] = [int(x.min()), int(x.max())] if len(x) else None
                events["y_range"] = [int(y.min()), int(y.max())] if len(y) else None
            if ticks is not None and len(t):
                if not (np.all(t > 0) and np.all(t <= ticks[-1])):
                    failures.append("event t_us outside (0, last frame]")
                buckets = np.searchsorted(ticks, t, side="left")
                if np.any(buckets >= len(ticks)):
                    failures.append("event t_us maps past the frame timeline")
                counts = np.bincount(buckets, minlength=len(ticks))
                expected = np.array([int(row["events"]) for row in wind], dtype=np.int64)
                events["frames_with_events"] = int(np.count_nonzero(counts))
                events["per_frame_counts_match"] = bool(np.array_equal(counts, expected))
                events["label_events_total"] = int(expected.sum())
                if not events["per_frame_counts_match"]:
                    failures.append("per-frame event counts do not match wind_labels.csv")
                if events["label_events_total"] != len(t):
                    failures.append("sum of wind_labels events differs from events.npz")
            report["checks"]["events"] = events
        except Exception as exc:
            failures.append(f"events.npz: {exc}")

    if poses:
        try:
            rover = np.column_stack([column(poses, key) for key in
                                     ("rover_x_m", "rover_y_m", "rover_z_m")])
            cam = np.column_stack([column(poses, key) for key in
                                   ("camera_x_m", "camera_y_m", "camera_z_m")])
            rover_move = float(np.linalg.norm(rover[-1, :2] - rover[0, :2]))
            rover_path = float(np.sum(np.linalg.norm(np.diff(rover[:, :2], axis=0), axis=1)))
            cam_move = float(np.linalg.norm(cam[-1] - cam[0]))
            report["checks"]["rover"] = {
                "start_xyz_m": rover[0].tolist(),
                "end_xyz_m": rover[-1].tolist(),
                "planar_displacement_m": rover_move,
                "planar_path_length_m": rover_path,
            }
            report["checks"]["onboard_camera"] = {
                "start_xyz_m": cam[0].tolist(),
                "end_xyz_m": cam[-1].tolist(),
                "displacement_m": cam_move,
            }
            if rover_move <= 0.1 and rover_path <= 0.1:
                failures.append("rover did not move")
            if cam_move <= 0.05:
                failures.append("onboard camera did not move")
        except (KeyError, TypeError, ValueError) as exc:
            failures.append(f"rover_poses.csv columns: {exc}")

    if states:
        try:
            lofted = np.array([int(row["lofted"]) for row in states], dtype=np.int64)
            airborne = np.array([int(row["airborne"]) for row in states], dtype=np.int64)
            sky_px = column(states, "sky_pixel_fraction")
            sky_dust = column(states, "sky_dust_fraction")
            heights = np.array([
                float(row["max_height_m"]) if row["max_height_m"] not in ("", None)
                else np.nan for row in states
            ], dtype=float)
            peak_loft = int(lofted.max())
            report["checks"]["sky"] = {
                "mean_sky_pixel_fraction": float(sky_px.mean()),
                "peak_sky_dust_fraction": float(sky_dust.max()),
                "peak_time_s": float(ticks[int(np.argmax(sky_dust))] / 1e6)
                if ticks is not None else None,
            }
            report["checks"]["lofted"] = {
                "peak_count": peak_loft,
                "peak_height_m": float(np.nanmax(heights)) if np.any(np.isfinite(heights)) else None,
                "first_loft_time_s": float(ticks[np.flatnonzero(lofted > 0)[0]] / 1e6)
                if peak_loft and ticks is not None else None,
                "counts_never_exceed_airborne": bool(np.all(lofted <= airborne)),
            }
            if peak_loft <= 0:
                failures.append("no lofted grains reported")
            if not np.all(lofted <= airborne):
                failures.append("lofted count exceeds airborne count")
            if not (np.all((sky_px >= 0) & (sky_px <= 1))
                    and np.all((sky_dust >= 0) & (sky_dust <= 1))):
                failures.append("sky fractions outside [0, 1]")
            if sky_px.mean() <= 0:
                failures.append("sky_pixel_fraction is empty")
            if sky_dust.max() <= 0:
                failures.append("no aerosol in the sky")
        except (KeyError, TypeError, ValueError) as exc:
            failures.append(f"dynamics_samples.csv columns: {exc}")

    if live_path.is_file() and ticks is not None:
        try:
            live = read_rows(live_path)
            live_ticks = np.array([int(row["t_us"]) for row in live], dtype=np.int64)
            aligned = np.array_equal(ticks, live_ticks)
            entries = {}
            for field in LIVE_FIELDS:
                if not live or field not in live[0]:
                    entries[field] = {"values": None, "changed": None,
                                      "error": "missing column"}
                    warnings.append(f"live_controls.csv lacks {field}")
                    continue
                values = sorted({float(row[field]) for row in live})
                entries[field] = {"values": values, "changed": len(values) > 1}
            changes = [entry["changed"] for entry in entries.values()
                       if entry["changed"] is not None]
            report["checks"]["live_controls"] = {
                "frames": int(len(live)),
                "t_us_aligned": bool(aligned),
                "parameters": entries,
                "any_changes": any(changes),
                "batch_mode_no_changes": bool(changes and not any(changes)),
            }
            if not aligned:
                failures.append("live_controls.csv t_us does not match the frame timeline")
        except (KeyError, TypeError, ValueError, csv.Error) as exc:
            failures.append(f"live_controls.csv: {exc}")

    report["ok"] = not failures
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path,
                        help="optional path for the JSON report")
    args = parser.parse_args(argv)
    report = check(args.recording)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
