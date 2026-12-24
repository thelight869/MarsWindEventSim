# MarsWindEventSim

## Linux GPU research branch — Far01 and PairWind

Far01 uses ground sources beyond 20 m forward in the reference scene. Wind and pressure run at 240 Hz, transport and optics at 1920 Hz. The daily IEBCS threshold is ±0.10. See `far01_launch.sh`, `far01_run.py` and `iebcs_daily.py`.

PairWind samples two wind probes at 0.30 m and 25 m forward (`pairwind.sh`, `probe_points.py`). `local_dust.py` samples local extinction in m⁻¹ from saved fields. Calibrated TSP mass sensing is pending.

This source snapshot excludes external terrain, third-party environments, archived fields and rendered videos. Adapt environment paths and GPU selection before running. See [Linux baseline](LINUX_V97.md) for the earlier replay setup.

## Project overview

A virtual Mars windblown-dust laboratory for synchronized RGB and event-camera data. Run fixed-camera experiments, drive a Perseverance rover through a simulated dust field, or record datasets with camera poses and wind settings.

## V9.7 research branch

See the [Linux handoff and experiment guide](LINUX_V97.md) for the V9.2r reference, V9.7 grid experiments, required inputs and hardware constraints.

## V8.3 continuous 3D dust

The fixed camera observes a moving dust front and individual particles. A finite-volume grid transports extinction through the wind field with diffusion, settling and obstacle masking. Both RGB and EVIS use the same depth-clipped optical thickness.

Prepare Isaac Sim, EVIS and the MarsLab crater terrain as described below. From the repository root in PowerShell, run:

```powershell
./scripts/start-isaac.ps1 -Config configs/volume83.json -Experiments configs/volume8-run.json -Batch outputs/volume83
```

The preset records seven simulated seconds at 30 Hz (211 samples including time zero). For optional video export, install OpenCV and imageio-ffmpeg in the preview environment and run `python export8.py volume83`. The output includes RGB/events, optical depth and per-frame contrast diagnostics. The analysis regions assume this camera pose.

Run `python -m unittest discover -s tests` for regression tests. Run `python volume_check.py` for the two-resolution transport check and `python volume_probes.py` for the three-seed V8.2 flat-domain probe experiment. These diagnostic scripts use relative extinction units. The front shape and scattering color are prescribed. Grid convergence near the front and event continuity remain open validation issues.

The included [Boulder 01](https://polyhaven.com/a/boulder_01) model and textures by Rico Cilliers are CC0. The dark diffuse map is a modified texture.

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
