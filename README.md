# MarsWindEventSim

A virtual Mars windblown-dust laboratory for synchronized RGB and event-camera data. Run fixed-camera experiments, drive a Perseverance rover through a simulated dust field, or record datasets with camera poses and wind settings.

## Quick start: CPU preview

From the repository root on Windows, using PowerShell 7 and Python 3.13:

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
pwsh -File scripts/preview.ps1 -Python .venv/Scripts/python.exe
~~~

The left pane shows RGB, and the right pane shows ON events in red and OFF events in cyan. The CPU preview uses a contrast-threshold event model and runs independently of Isaac Sim. To record and verify the default batch:

~~~powershell
pwsh -File scripts/preview.ps1 -Python .venv/Scripts/python.exe -Batch datasets/my-cpu-run
.venv/Scripts/python.exe scripts/verify_dataset.py datasets/my-cpu-run
~~~

## Isaac Sim 5.1 and EVIS

1. Extract the [Isaac Sim 5.1 Windows package](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html) to `third_party/isaacsim/`, or pass `-IsaacRoot` to the launcher.
2. Place the [EVIS source](https://github.com/spikelab-jhu/isaac-sim-event-camera-plugin) in `third_party/EVIS-core/`. Prepare the local Windows-compatible adapter and run the synthetic scene smoke test:

   ~~~powershell
   python scripts/prepare_evis.py third_party/EVIS-core third_party/EVIS-isaac
   pwsh -File scripts/start-isaac.ps1 -SmokeTest -Batch datasets/my-isaac-smoke
   ~~~

3. For the fixed-camera Jezero scene, place the [MarsLab Jezero Plain USDZ](https://drive.google.com/file/d/1T9kq7QLv0lZEskkLRqq-l-FMAhIW66aV/view) at `assets/jezero_plain.usdz`. For crater and rover presets, place [MarsLab](https://github.com/kimhoyun-robotair/MarsLab) at `third_party/MarsLab-main/`. Run the terrain preparation command with a Python environment that has NumPy and OpenUSD:

   ~~~powershell
   python scripts/prepare_marslab_terrain.py third_party/MarsLab-main/docs/demo/data/crater assets/marslab_terrain/crater
   ~~~

Isaac Sim, EVIS, and MarsLab assets are supplied by their upstream projects. The Windows launcher defaults to D3D12 and uses a temporary drive mapping for non-ASCII project paths. See the [dependency and asset notes](docs/SOURCES.md).

## Drive the rover

~~~powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-rover-aerosol.json
~~~

Use **Mars Rover Controls**. Click **Forward / Reverse** for motion and **Steer Left / Steer Right** to turn the body. Drag the RGB pane to rotate the camera independently. **Look Center** points it forward. Enable **Drive keys** for WASD or the arrow keys. Space stops the rover and Esc exits keyboard driving mode.

Use **Record** and **Stop recording** to save synchronized RGB, events, vehicle and camera poses, and live parameter changes. Wind, dust supply, thermal lift, upper-level wind, and event threshold can be adjusted during recording. See the [rover operating guide](docs/ROVER_AEROSOL.md).

## Experiment presets

Pass a preset to `scripts/start-isaac.ps1 -Config configs/<preset>.json`.

| Preset | Experiment |
| --- | --- |
| `lab` | Fixed-camera Jezero wind experiments |
| `lab-wide-dust` | Wider dust source in Jezero |
| `lab-rover-crater` | Rover-mounted event camera at Main Crater |
| `lab-particle-dynamics` | Wind shear, drag, gravity, entrainment, and deposition |
| `lab-particle-dynamics-wide-hd` | Wide, higher-resolution view of near-ground dust |
| `lab-fine-aerosol` | Fine dust suspension and thermal updrafts |
| `lab-lofted-dust` | Surface dust rising above the horizon and drifting downwind |
| `lab-rover-aerosol` | Interactive rover with fine dust, RGB, and event cameras |

Use `-Experiments` for a scripted wind and rover schedule and `-Batch` for the output directory:

~~~powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-rover-aerosol.json -Experiments configs/experiments-rover-aerosol.json -Batch datasets/my-rover-run
python scripts/check_rover_aerosol.py datasets/my-rover-run/rover_crosswind
~~~

The [particle dynamics](docs/PARTICLE_DYNAMICS.md), [fine aerosol model](docs/FINE_AEROSOL.md), and [wind attenuation pilot](docs/WIND_DECAY_PILOT.md) are described in the experiment notes. The simulator uses prescribed wind fields, simplified entrainment, and kinematic rover motion. Wind and dust parameters are experimental inputs and have not been calibrated to a specific Martian site.

## Dataset format

| File | Contents |
| --- | --- |
| `events.npz` | Zero-based pixel coordinates `x` and `y`, simulation time `t` in integer microseconds, and polarity `p` as +1 or -1 |
| `wind_labels.csv` | Wind speed, direction, concentration, and event count for each sample |
| `camera_config.json`, `environment_config.json` | Camera settings and experiment metadata |
| `dynamics_samples.csv` | Particle and dust diagnostics for dynamics presets |
| `rgb_frames/`, `rover_poses.csv`, `camera_poses.csv` | Lossless images and poses when enabled by the rover preset |
| `live_controls.csv` | Parameter changes during interactive rover recording |

The wind direction is the direction of travel, with 0 degrees along +X and 90 degrees along +Y. Event frames can be associated with samples using `searchsorted(t_us, event_t, side="left")`.

## Tests

~~~powershell
python -m unittest discover -s tests -q
~~~

The unit suite runs without Isaac Sim. Standalone scripts in `tests/` exercise the Isaac UI and require the simulator and scene assets.
