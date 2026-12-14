"""Draw paired-run metrics and the prescribed wind curves."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(event_rows, geometry, dataset, output):
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(8.5, 8), layout="constrained")
    fig.suptitle("Wind decay and the dust response", x=0.06, ha="left", fontsize=19, fontweight="bold")
    axes[0].set_title("Jezero, fixed camera  ·  3 paired seeds  ·  shading shows the range across seeds",
                      loc="left", fontsize=10, color="#465266")
    colors = {"constant": "#22648a", "decay": "#b84b25"}
    labels = {"constant": "Constant wind", "decay": "Decaying wind"}
    windows = np.arange(1.5, 6, 1)
    for condition, color in colors.items():
        folder = dataset / f"{condition}_42"
        with (folder / "wind_labels.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        axes[0].plot([int(r["t_us"]) / 1e6 for r in rows],
                     [float(r["speed_m_s"]) for r in rows], label=labels[condition], color=color, linewidth=2.2)
        names = [name for name in event_rows if name.startswith(condition + "_")]
        assert len(names) == 3
        observations = [
            [[entry["mean_downwind_p90_m"] for entry in geometry[name]] for name in names],
            [event_rows[name]["shift"] for name in names],
            [event_rows[name]["event_count"] for name in names],
        ]
        for axis, values in zip(axes[1:], observations, strict=True):
            trial = np.asarray(values)
            axis.fill_between(windows, trial.min(axis=0), trial.max(axis=0), color=color, alpha=0.17)
            axis.plot(windows, trial.mean(axis=0), color=color, marker="o", markersize=4.5, linewidth=2.0)
    axes[-1].plot(windows, event_rows["still"]["event_count"], color="#68798a", linestyle=":",
                  linewidth=1.5, label="Still control")
    axes[-1].legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9, ncol=2)
    for axis, ylabel in zip(axes, ("Wind setting (m/s)", "Downwind P90 (m)",
                                   "Event shift (px / 2 samples)", "Events per sample"), strict=True):
        axis.axvline(2, color="#7d8895", linestyle="--", linewidth=1)
        axis.set_ylabel(ylabel, fontsize=10)
        axis.grid(axis="y", color="#dde4ea", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    axes[-1].set_xlim(1, 6)
    axes[-1].set_xticks(np.arange(1, 7))
    axes[-1].set_xlabel("Simulation time (s)")
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("event_series", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.event_series.read_text(encoding="utf-8-sig"))["series"],
         json.loads(args.geometry.read_text(encoding="utf-8-sig")), args.dataset, args.output)
