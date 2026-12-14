"""Run the upstream example under the Windows SDK and capture its outcome."""
import h5py
from pathlib import Path
import os
import runpy
import sys
from types import FunctionType

from isaaclab.app import AppLauncher


launcher_init = AppLauncher.__init__


class NativeIncludePath:
    realpath = staticmethod(os.path.abspath)

    def __getattr__(self, name):
        return getattr(os.path, name)


class CompilerOS:
    path = NativeIncludePath()

    def __getattr__(self, name):
        return getattr(os, name)


def start_with_ascii_warp(self, *args, **kwargs):
    launcher_init(self, *args, **kwargs)
    import warp.build

    # Warp 1.8.2 canonicalizes its include path back to the Unicode Windows
    # directory. Keep the already-active ASCII drive for this compiler call.
    function = warp.build.build_cuda
    bindings = {**function.__globals__, "os": CompilerOS()}
    shim = FunctionType(function.__code__, bindings, function.__name__, function.__defaults__)
    shim.__kwdefaults__ = function.__kwdefaults__
    warp.build.build_cuda = shim


AppLauncher.__init__ = start_with_ascii_warp


example = Path("third_party/isaac-sim-event-camera-plugin-main/examples/quickstart.py").absolute()
sys.argv = [str(example), "--headless", "--enable_cameras", "--keyframes", "48",
            "--render_hz", "48", "--warp", "2", "--margin", "0",
            "--dir", str(Path("outputs/evis-upstream").absolute()),
            "--kit_args=--/app/vulkan=false"]
runpy.run_path(str(example), run_name="__main__")
