"""Drive the actual camera panel, tune parameters during capture and verify the output."""
import csv
from pathlib import Path
import sys

import numpy as np


PROJECT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(PROJECT))
from src import isaac_app
from isaacsim import SimulationApp


def main(output):
    import isaacsim

    real_panel = isaac_app.native_panel
    isaac_app.ROOT = output
    isaacsim.SimulationApp = lambda settings: SimulationApp({**settings, "headless": True})

    def test_panel(app, config, scene, sensor):
        import carb.input as ci
        import omni.appwindow
        import omni.ui as ui

        button, slider, image, running = ui.Button, ui.FloatSlider, ui.ImageWithProvider, app.is_running
        get_window = omni.appwindow.get_default_app_window
        main_window = get_window()
        keyboard = main_window.get_keyboard()
        input_api = ci.acquire_input_interface()
        provider = ci.acquire_input_provider()
        buttons, models, images, typed = {}, [], [], []
        tick = 0

        class FocusedTestWindow:
            def __getattr__(self, name):
                return getattr(main_window, name)

            def is_focused(self):
                return True

        def press(key, event_type):
            provider.buffer_keyboard_key_event(keyboard, event_type, key, 0)
            input_api.distribute_buffered_events()

        def capture_button(*args, **kwargs):
            if args and isinstance(args[0], str) and "clicked_fn" in kwargs:
                buttons[args[0]] = kwargs["clicked_fn"]
            return button(*args, **kwargs)

        def capture_slider(*args, **kwargs):
            control = slider(*args, **kwargs)
            models.append(control.model)
            return control

        def capture_image(*args, **kwargs):
            widget = image(*args, **kwargs)
            images.append(widget)
            return widget

        def receive_text(event):
            if event.deviceType == ci.DeviceType.KEYBOARD and event.event.type == ci.KeyboardEventType.CHAR:
                typed.append(event.event.input)
            return True

        def advance():
            nonlocal tick
            tick += 1
            if tick == 2:
                buttons["Record"]()
                buttons["Stop rover"]()
            if tick == 3:
                buttons["Look Right"]()
            if tick == 4:
                assert abs(scene.rover.speed) < 1e-9, scene.rover.speed
                buttons["Look Center"]()
                provider.buffer_keyboard_char_event(keyboard, "w", 0)
                input_api.distribute_buffered_events()
                assert len(typed) == 1
            if tick == 5:
                buttons["Stop rover"]()
                buttons["Drive keys"]()
                press(ci.KeyboardInput.W, ci.KeyboardEventType.KEY_PRESS)
                provider.buffer_keyboard_char_event(keyboard, "w", 0)
                input_api.distribute_buffered_events()
                assert len(typed) == 1
            if tick == 9:
                press(ci.KeyboardInput.W, ci.KeyboardEventType.KEY_RELEASE)
                press(ci.KeyboardInput.DOWN, ci.KeyboardEventType.KEY_PRESS)
            if tick == 12:
                press(ci.KeyboardInput.DOWN, ci.KeyboardEventType.KEY_RELEASE)
                buttons["Forward"]()
                models[5].set_value(14)
                for model, value in zip(models[6:], (3.6, 0.5, 0.4, 0.47), strict=True):
                    model.set_value(value)
                buttons["Save settings"]()
            if tick == 16:
                models[4].set_value(1.5)
            if tick == 23:
                buttons["Stop rover"]()
            if tick == 24:
                widget = images[0]
                widget.call_mouse_pressed_fn(100, 100, 0, 0)
                widget.call_mouse_moved_fn(140, 100, 0, False)
                widget.call_mouse_released_fn(140, 100, 0, 0)
            if tick == 25:
                buttons["Stop recording"]()
            return tick <= 26 and running()

        ui.Button, ui.FloatSlider, ui.ImageWithProvider, app.is_running = capture_button, capture_slider, capture_image, advance
        omni.appwindow.get_default_app_window = FocusedTestWindow
        listener = input_api.subscribe_to_input_events(receive_text, order=-80000)
        try:
            real_panel(app, config, scene, sensor)
            verify_recording(output)
        finally:
            input_api.unsubscribe_to_input_events(listener)
            ui.Button, ui.FloatSlider, ui.ImageWithProvider, app.is_running = button, slider, image, running
            omni.appwindow.get_default_app_window = get_window

    isaac_app.native_panel = test_panel
    sys.argv = ["rover-aerosol-ui-smoke", "--evis", str(PROJECT / "third_party/EVIS-isaac"), "--graphics", "d3d12",
                "--config", str(PROJECT / "configs/lab-rover-aerosol.json"),
                "--experiments", str(PROJECT / "configs/experiments-rover-aerosol.json")]
    isaac_app.main()


def verify_recording(output):
    (recording,) = (output / "datasets").iterdir()

    def read(filename):
        with (recording / filename).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    winds, controls, poses, cameras = (read(name) for name in
        ("wind_labels.csv", "live_controls.csv", "rover_poses.csv", "camera_poses.csv"))
    assert {row["event_threshold"] for row in controls} == {"0.34", "0.47"}
    assert {row["thermal_multiplier"] for row in controls} == {"1.0", "0.5"}
    assert sum(int(row["event_reference_reset"]) for row in controls) == 1
    assert abs(float(poses[-1]["rover_y_m"]) - float(poses[0]["rover_y_m"])) > 0.4
    assert {"1.0", "1.1", "-1.1", "1.5", "0.0"} <= {row["command_speed_m_s"] for row in poses}
    assert poses[-1]["command_speed_m_s"] == "0.0"
    xy = np.array([[float(row[key]) for key in ("rover_x_m", "rover_y_m")] for row in poses])
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    times = np.array([int(row["t_us"]) for row in poses])
    speeds_from_poses = steps / (np.diff(times) / 1e6)
    actual = np.array([float(row["actual_speed_m_s"]) for row in poses])
    trip = np.array([float(row["odometer_m"]) for row in poses])
    np.testing.assert_allclose(actual[1:], speeds_from_poses, rtol=3e-5, atol=1e-7)
    np.testing.assert_allclose(np.diff(trip), steps, atol=1e-9)
    assert np.any(np.isclose(actual, 1.5)) and actual[-1] == 0
    assert all([row["t_us"] for row in table] == [row["t_us"] for row in winds] for table in (controls, poses, cameras))

    forward = np.array([[float(row[key]) for key in
                         ("forward_x", "forward_y", "forward_z")] for row in cameras])
    lengths = np.linalg.norm(forward, axis=1)
    assert np.all(lengths > 0)
    forward /= lengths[:, None]
    assert 7 < np.degrees(np.arccos(np.clip(forward[-2] @ forward[-1], -1, 1))) < 9
    angles = np.degrees(np.arccos(np.clip(forward @ forward[0], -1, 1)))
    peak = int(np.argmax(angles))
    assert angles[peak] > 2.0, angles
    assert peak + 1 < len(angles)
    assert angles[peak + 1] < 1.0, angles
    yaw = [float(row["yaw_deg"]) for row in poses]
    speeds = [float(row["command_speed_m_s"]) for row in poses]
    assert abs(yaw[peak] - yaw[0]) < 1e-6
    assert abs(speeds[peak]) < 1e-9

    assert len(list((recording / "rgb_frames").glob("*.png"))) == len(winds)
    with np.load(recording / "events.npz") as events:
        assert len(events["t"]) == sum(int(row["events"]) for row in winds) > 0
    assert (output / "outputs/isaac-rover-aerosol-scenario.json").is_file()
    print("ROVER_AEROSOL_UI_PASS", len(winds), recording, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).absolute())
