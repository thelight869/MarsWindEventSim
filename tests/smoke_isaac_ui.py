"""Exercise the native Isaac panel and its button callbacks without desktop input."""
from pathlib import Path
import argparse
import csv
import sys


PROJECT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(PROJECT))
from src import isaac_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/lab.json")
    parser.add_argument("--evis", type=Path, default=PROJECT / "third_party/EVIS-isaac")
    args = parser.parse_args()
    if args.scene is None:
        config = isaac_app.read_json(args.config)
        args.scene = (PROJECT / config["scene"] if config.get("rover")
                      else PROJECT / "assets/jezero_rtx/terrain_scene.usdc")
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    actual_panel = isaac_app.native_panel
    isaac_app.ROOT = output

    def test_panel(app, config, scene, sensor):
        import omni.ui as ui
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        button = ui.Button
        slider = ui.FloatSlider
        is_running = app.is_running
        callbacks = {}
        models = []
        rover = scene.rover
        cycle = 0
        sequence = {
            1: ("Overview",),
            2: ("Record",),
            5: ("Pause", "Save settings"),
            7: ("Rover cam" if rover else "Fixed camera", "Start"),
            13: ("Stop recording", "Reload settings"),
            16: ("Reset",),
        }

        def capture_button(*arguments, **keywords):
            if arguments and isinstance(arguments[0], str) and "clicked_fn" in keywords:
                callbacks[arguments[0]] = keywords["clicked_fn"]
            return button(*arguments, **keywords)

        def capture_slider(*arguments, **keywords):
            control = slider(*arguments, **keywords)
            models.append(control.model)
            return control

        def advance():
            nonlocal cycle
            cycle += 1
            if cycle == 2:
                for model, value in zip(models[:4], (4, 165, 0.5, 0.03125), strict=True):
                    model.set_value(value)
                if rover:
                    models[5].set_value(1.0)
                    models[6].set_value(12.0)
            if cycle == 4:
                models[4].set_value(2.0)
            for name in sequence.get(cycle, ()):
                callbacks[name]()
            if rover and cycle == 4:
                capture_viewport_to_file(get_active_viewport(), file_path=str(output / "crater-overview.png"))
            if rover and cycle == 10:
                callbacks["Stop rover"]()
            if cycle in (1, 7):
                viewport = get_active_viewport()
                expected = scene.overview if cycle == 1 else scene.camera
                if not viewport or str(viewport.camera_path) != str(expected.GetPath()):
                    raise RuntimeError("Native viewport did not switch to the selected camera")
            return cycle <= 18 and is_running()

        ui.Button = capture_button
        ui.FloatSlider = capture_slider
        app.is_running = advance
        try:
            actual_panel(app, config, scene, sensor)
        finally:
            ui.Button = button
            ui.FloatSlider = slider
            app.is_running = is_running
        recordings = list((output / "datasets").glob("*/events.npz"))
        import numpy as np

        if len(recordings) != 1 or not (output / "outputs/isaac-scenario.json").is_file():
            raise RuntimeError("Native save or recording output was missing")
        settings = isaac_app.read_json(output / "outputs/isaac-scenario.json")
        if settings["rgb_brightness"] != 2.0:
            raise RuntimeError("RGB brightness was not saved")
        with np.load(recordings[0]) as data:
            if not len(data["t"]):
                raise RuntimeError("Native panel recording had no events")
            print("ISAAC_UI_PASS", "recorded events", len(data["t"]), flush=True)
        with recordings[0].with_name("wind_labels.csv").open(newline="", encoding="utf-8") as stream:
            row = next(csv.DictReader(stream))
        if tuple(float(row[key]) for key in ("speed_m_s", "direction_deg", "concentration", "radius_m")) != (
                4, 165, 0.5, 0.03125):
            raise RuntimeError("Native wind controls were not saved to the recording")
        if rover:
            with recordings[0].with_name("rover_poses.csv").open(newline="", encoding="utf-8") as stream:
                telemetry = list(csv.DictReader(stream))
            xy = np.array([(float(row["rover_x_m"]), float(row["rover_y_m"])) for row in telemetry])
            speeds = [float(row["command_speed_m_s"]) for row in telemetry]
            assert 1 in speeds and speeds[-1] == 0 and np.linalg.norm(xy[-1] - xy[0]) > 0.05
            assert (output / "crater-overview.png").is_file()
            print("ROVER_UI_PASS", flush=True)

    isaac_app.native_panel = test_panel
    sys.argv = ["isaac-ui-smoke", "--evis", str(args.evis), "--scene", str(args.scene),
                "--graphics", "d3d12", "--config", str(args.config.absolute()),
                "--experiments", str(PROJECT / "configs/experiments.json")]
    isaac_app.main()


if __name__ == "__main__":
    main()
