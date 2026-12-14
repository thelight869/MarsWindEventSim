"""Bound the unmodified MarsLab CLI loop to 36 application updates."""
from pathlib import Path
import importlib
import sys

import isaacsim

repo = Path("third_party/MarsLab-main").absolute()
sys.path.insert(0, str(repo))
simulation_app = isaacsim.SimulationApp


def start_with_d3d12(config):
    return simulation_app({**config, "extra_args": ["--/app/vulkan=false"], "width": 640, "height": 360})


isaacsim.SimulationApp = start_with_d3d12
entry = importlib.import_module("marslab.main")
normal_run = entry.run_with_cleanup

def bounded(ctx, resources):
    import omni.usd
    from isaacsim.core.simulation_manager import SimulationManager

    stage = omni.usd.get_context().get_stage()
    if not stage.GetPrimAtPath("/World/Rover").IsValid():
        raise RuntimeError("MarsLab failed to create the rover")
    print("MARSLAB_ROVER_VALID", stage.GetPrimAtPath("/World/Rover").GetPath(), flush=True)
    remaining = 36
    original = ctx.simulation_app.is_running

    def is_running():
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            print("MARSLAB_PHYSICS_STEPS", SimulationManager.get_num_physics_steps(), flush=True)
            return False
        return original()

    ctx.simulation_app.is_running = is_running
    return normal_run(ctx, resources)

entry.run_with_cleanup = bounded
sys.argv = ["marslab", "--config", str(repo / "configs/windows-smoke.yaml")]
raise SystemExit(entry.main())
