"""Replay the same live RTX HDR frames through two EVIS thresholds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))

from src import isaac_app
from src.evis import EvisSensor
from src.lab import Lab, Recording, write_json
from src.wind import wind_at


def paired_batch(config, experiments, output, renderer_factory, backend, sensor_factory):
    experiment, = [entry for entry in experiments if entry["name"] == "medium_3"]
    output.mkdir(parents=True, exist_ok=False)
    captures = []
    for threshold in (0.16, 0.24):
        treatment = {**config, "camera": {**config["camera"], "threshold": threshold}}
        name = f"threshold_{threshold:.2f}"
        recording = Recording(output / name, treatment, {**experiment, "name": name}, backend)
        captures.append((recording, EvisSensor(threshold)))
    renderer = renderer_factory(config["camera"])
    results = []
    try:
        lab = Lab(config, renderer, experiment["seed"], captures[0][1])
        for step in range(round(experiment["seconds"] * config["hz"]) + 1):
            wind = wind_at(experiment["schedule"], step / config["hz"])
            timestamp, rgb, baseline_events, count = lab.step(wind)
            adjusted_events = captures[1][1].sample(renderer.linear_rgb, timestamp)
            for (recording, _), events in zip(captures, (baseline_events, adjusted_events), strict=True):
                recording.add((timestamp, rgb, events, count), wind, config["dust"]["radius"])
        for recording, _ in captures:
            results.append(recording.finish())
    finally:
        renderer.close()
    write_json(output / "metadata.json", {"backend": backend, "paired_hdr_frames": True,
                                         "recordings": results})


isaac_app.batch = paired_batch
isaac_app.main()
