"""Run the desktop experiment panel or the offline acquisition suite."""
import argparse
from datetime import datetime
import tkinter as tk
from tkinter import ttk

from PIL import ImageTk

from .lab import Lab, Recording, ROOT, batch, comparison, read_json, write_json
from .preview import PreviewScene

BACKEND = "cpu_procedural_preview/contrast_threshold"


def desktop(config):
    window = tk.Tk()
    window.title("Mars Wind Event Lab")
    window.configure(padx=12, pady=12)
    image = ttk.Label(window)
    image.pack()
    panel = ttk.Frame(window)
    panel.pack(fill="x")
    status = tk.StringVar()
    ttk.Label(window, textvariable=status).pack(anchor="w")
    speed, direction, density, radius = [tk.DoubleVar(value=n) for n in (3.0, 0, 0.6, config["dust"]["radius"])]
    overhead = tk.BooleanVar()
    state = {"running": True, "recording": None, "result": None}

    def rebuild():
        camera = config["camera"]
        raised = {**camera, "position": [8, -11, 8], "target": [0, 0, 0]}
        state["observer"] = PreviewScene(raised)
        state["lab"] = Lab(config, PreviewScene(camera), 42)
        state["result"] = None

    def stop_recording():
        recording = state["recording"]
        if recording is not None:
            recording.finish()
            state["recording"] = None

    def record():
        if state["recording"] is None:
            tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            state["recording"] = Recording(ROOT / "datasets" / tag, config,
                                           {"name": tag, "seed": 42, "mode": "live"}, BACKEND)

    def reset():
        stop_recording()
        rebuild()

    def save_scene():
        write_json(ROOT / "outputs" / "scene.json",
                   {"lab": config, "controls": [var.get() for var in controls], "overhead": overhead.get()})

    def load_scene():
        path = ROOT / "outputs" / "scene.json"
        if path.exists():
            scene = read_json(path)
            config.update(scene["lab"])
            for var, value in zip(controls, scene["controls"]):
                var.set(value)
            overhead.set(scene["overhead"])
            reset()

    controls = (speed, direction, density, radius)
    for column, (name, var, bounds) in enumerate(zip(
            ("Wind m/s", "Direction deg", "Concentration", "Radius m"), controls,
            ((0, 10), (0, 360), (0, 1), (0.005, 0.1)))):
        ttk.Label(panel, text=name).grid(row=0, column=column)
        ttk.Scale(panel, variable=var, from_=bounds[0], to=bounds[1]).grid(row=1, column=column, sticky="ew")
        panel.columnconfigure(column, weight=1)
    actions = ttk.Frame(window)
    actions.pack(fill="x", pady=6)
    for label, action in (("Start", lambda: state.update(running=True)),
                          ("Pause", lambda: state.update(running=False)), ("Reset", reset),
                          ("Record", record), ("Stop recording", stop_recording),
                          ("Save scene", save_scene), ("Load scene", load_scene)):
        ttk.Button(actions, text=label, command=action).pack(side="left")
    ttk.Checkbutton(actions, text="Overview", variable=overhead).pack(side="left")

    def tick():
        if state["running"] or state["result"] is None:
            wind = tuple(var.get() for var in controls[:3])
            config["dust"]["radius"] = radius.get()
            lab = state["lab"]
            result = lab.step(wind)
            if state["recording"] is not None:
                state["recording"].add(result, wind, radius.get(), dynamics=lab.dynamics)
            timestamp, rgb, events, count = result
            if overhead.get():
                rgb = state["observer"].render(lab.particles, config["dust"])
            image.photo = ImageTk.PhotoImage(comparison(rgb, events, "Overview" if overhead.get() else "Fixed camera"))
            image.configure(image=image.photo)
            state["result"] = (timestamp, wind, len(events), count)
        timestamp, wind, event_count, count = state["result"]
        status.set(f"{timestamp / 1e6:.2f} s    {wind[0]:.2f} m/s    {wind[1]:.0f}°    "
                   f"concentration {wind[2]:.2f}    {count} particles    {event_count} events/sample    "
                   f"{'Recording' if state['recording'] else 'Idle'}")
        window.after(round(1000 / config["hz"]), tick)

    rebuild()
    window.protocol("WM_DELETE_WINDOW", lambda: (stop_recording(), window.destroy()))
    window.after(0, tick)
    window.mainloop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=str, metavar="OUTPUT")
    parser.add_argument("--config", default=ROOT / "configs/lab.json")
    parser.add_argument("--experiments", default=ROOT / "configs/experiments.json")
    parser.add_argument("--evis", help="Use the official EVIS processor source for batch sampling")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.batch:
        from pathlib import Path
        backend = BACKEND
        sensor = None
        if args.evis:
            import sys
            import torch
            from .evis import EvisSensor

            sys.path.insert(0, str(Path(args.evis).resolve()))
            torch.set_num_threads(min(4, torch.get_num_threads()))
            backend = "cpu_procedural_preview/evis_frame_rate"
            sensor = lambda camera: EvisSensor(camera["threshold"])
        batch(config, read_json(args.experiments)["experiments"], Path(args.batch), PreviewScene, backend, sensor)
    else:
        if args.evis:
            parser.error("--evis requires --batch in the CPU renderer")
        desktop(config)


if __name__ == "__main__":
    main()
