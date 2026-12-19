"""Isaac Sim 5.1 standalone HDR/RGB render products and native controls."""
import argparse
import math
from pathlib import Path
import sys
import traceback
from datetime import datetime
from time import monotonic

import numpy as np
from PIL import Image

from .evis import EvisSensor
from .lab import Lab, Recording, ROOT, batch, comparison, read_json, write_json

BACKEND = "isaac_sim_5.1/evis_hdr_frame_rate"


class IsaacScene:
    def __init__(self, app, scene_file, camera_config, anchor, hz, rover_config=None, record_chase=False,
                 ground_dynamics=False):
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux, UsdShade, Sdf, Vt

        self.app, self.rep, self.Gf, self.Vt = app, rep, Gf, Vt
        self.config = camera_config
        self.period = 1 / hz
        self.context = omni.usd.get_context()
        if scene_file:
            if not self.context.open_stage(str(scene_file)):
                raise RuntimeError(f"Could not open scene {scene_file}")
        else:
            self.context.new_stage()
        self.stage = self.context.get_stage()
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.rover = None
        self.terrain = None
        self.scales = None
        self.velocities = None
        self._has_scales = False
        self.ground_dynamics = ground_dynamics
        self.chase = None
        self.chase_rgb = None
        self.chase_annotator = None
        self._static_background = None
        self._background_frozen = False
        self.anchor = np.array(anchor, dtype=float)

        self.root = "/MarsWindLab"
        if self.stage.GetPrimAtPath(self.root):
            raise RuntimeError("Scene already contains /MarsWindLab")
        stage_up = UsdGeom.GetStageUpAxis(self.stage)
        meters = UsdGeom.GetStageMetersPerUnit(self.stage)
        if meters <= 0:
            raise ValueError("Scene has invalid metersPerUnit")
        self.group = UsdGeom.Xform.Define(self.stage, self.root)
        self.group.AddTranslateOp().Set(Gf.Vec3d(*(coordinate / meters for coordinate in anchor)))
        if stage_up == UsdGeom.Tokens.y:
            self.group.AddRotateXOp().Set(-90)
        self.group.AddScaleOp().Set(Gf.Vec3f(1 / meters))
        if scene_file is None:
            floor = UsdGeom.Cube.Define(self.stage, self.root + "/Floor")
            floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.15))
            floor.AddScaleOp().Set(Gf.Vec3f(20, 20, 0.15))
            floor.CreateDisplayColorAttr([(0.26, 0.10, 0.04)])
        dome = UsdLux.DomeLight.Define(self.stage, self.root + "/Ambient")
        dome.CreateIntensityAttr(600)
        camera_path = self.root + "/FixedCamera"
        overview_config = {**camera_config, "position": [9, -12, 8], "target": [0, 0, 0]}
        terrain_file = scene_file.with_name("terrain.json") if scene_file else None
        if rover_config or (ground_dynamics and terrain_file and terrain_file.is_file()):
            from .terrain import MarsTerrain

            if scene_file is None or stage_up != UsdGeom.Tokens.z or meters != 1:
                raise ValueError("The MarsLab elevation model requires a Z-up, metre-scale terrain")
            self.terrain = MarsTerrain(terrain_file)
        if rover_config:
            from .rover import RoverRig

            self.rover = RoverRig(self.stage, rover_config, self.terrain)
            camera_path = self.rover.path + "/EventCamera"
            self.chase = UsdGeom.Camera.Define(self.stage, self.rover.path + "/ChaseCamera")
            self._camera(self.chase, {**camera_config, "position": [-8, -5, 4], "target": [1.2, 0, 1.25]})
            overview_config.update(rover_config["overview"])
        if self.terrain is not None:
            sun = UsdLux.DistantLight.Define(self.stage, self.root + "/Sun")
            sun.CreateIntensityAttr(1900)
            sun.CreateAngleAttr(0.53)
            UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(52, -25, -18))
            if "gravel_bounds_m" in camera_config:
                from .surface_detail import add_gravel

                add_gravel(self.stage, self.root + "/Gravel", self.ground_height,
                           camera_config["gravel_bounds_m"], seed=29)
            if camera_config.get("basalt_rocks"):
                from .surface_detail import add_basalt

                add_basalt(self.stage, self.root + "/Basalt", self.ground_height,
                           camera_config["basalt_rocks"])
        self.camera = UsdGeom.Camera.Define(self.stage, camera_path)
        self.overview = UsdGeom.Camera.Define(self.stage, self.root + "/Overview")
        self.camera_transform = self._camera(self.camera, camera_config)
        self._camera(self.overview, overview_config)

        self.instancer = UsdGeom.PointInstancer.Define(self.stage, self.root + "/Dust")
        particle = UsdGeom.Sphere.Define(self.stage, self.root + "/Dust/Prototypes/DustSphere")
        self.particle = particle
        self.instancer.CreatePrototypesRel().SetTargets([particle.GetPath()])
        material = UsdShade.Material.Define(self.stage, self.root + "/DustMaterial")
        shader = UsdShade.Shader.Define(self.stage, self.root + "/DustMaterial/Preview")
        shader.CreateIdAttr("UsdPreviewSurface")
        self.color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        self.opacity = shader.CreateInput("opacity", Sdf.ValueTypeNames.Float)
        self.roughness = shader.CreateInput("roughness", Sdf.ValueTypeNames.Float)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(particle.GetPrim()).Bind(material)
        self._dust_properties = None
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/aa/op", camera_config.get("rtx_antialiasing", 0))
        if "rtx_antialiasing" in camera_config:
            settings.set("/rtx/post/dlss/execMode", 2)
        rep.orchestrator.set_capture_on_play(False)
        self.product = rep.create.render_product(self.camera.GetPath().pathString,
                                                 (camera_config["width"], camera_config["height"]))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
        self.rgb.attach([self.product.path])
        self.hdr.attach([self.product.path])
        self.aerosol = None
        self.depth = None
        if "aerosol" in camera_config:
            from .aerosol import AerosolOptics

            self.aerosol = AerosolOptics(camera_config, camera_config["aerosol"])
            self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
            self.depth.attach([self.product.path])
        if record_chase and self.chase:
            self.chase_product = rep.create.render_product(str(self.chase.GetPath()),
                                                          (camera_config["width"], camera_config["height"]))
            self.chase_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            self.chase_annotator.attach([self.chase_product.path])
        print(f"STAGE root={self.stage.GetRootLayer().identifier} up={stage_up} meters={meters} anchor_m={anchor}",
              flush=True)
        for _ in range(8):
            app.update()

    def _camera(self, camera, cfg):
        Gf = self.Gf
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cfg["position"]), Gf.Vec3d(*cfg["target"]),
                                       Gf.Vec3d(0, 0, 1))
        transform = camera.AddTransformOp()
        transform.Set(view.GetInverse())
        width, height = cfg["width"], cfg["height"]
        camera.CreateHorizontalApertureAttr(20.955)
        camera.CreateVerticalApertureAttr(20.955 * height / width)
        camera.CreateFocalLengthAttr(10.4775 / math.tan(math.radians(cfg["hfov"] / 2)))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.015, 4000))
        return transform

    def look(self, yaw_deg, pitch_deg):
        eye = np.asarray(self.config["position"], dtype=float)
        direction = np.asarray(self.config["target"], dtype=float) - eye
        yaw = math.atan2(direction[1], direction[0]) + math.radians(yaw_deg)
        pitch = math.atan2(direction[2], np.hypot(*direction[:2])) + math.radians(pitch_deg)
        target = eye + np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        gf = self.Gf
        view = gf.Matrix4d().SetLookAt(gf.Vec3d(*eye), gf.Vec3d(*target), gf.Vec3d(0, 0, 1))
        self.camera_transform.Set(view.GetInverse())

    def advance(self, dt):
        if self.rover is not None:
            self.rover.advance(dt)

    def rover_pose(self):
        if self.rover is None:
            return None
        rover = self.rover
        camera_xyz, _ = self.camera_world_view()
        return (rover.x, rover.y, rover.z, math.degrees(rover.yaw), rover.speed, rover.turn, *camera_xyz,
                rover.actual_speed, rover.odometer, int(rover.terrain_limited))

    def camera_world_view(self):
        from pxr import UsdGeom

        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(self.camera.GetPrim())
        basis = np.array([matrix.TransformDir(self.Gf.Vec3d(*axis))
                          for axis in ((1, 0, 0), (0, 1, 0), (0, 0, -1))]).T
        return np.asarray(matrix.ExtractTranslation()), basis

    def camera_pose(self):
        xyz, basis = self.camera_world_view()
        return (*xyz, *basis.T.ravel())

    def ground_height(self, x, y):
        if self.terrain is None:
            return 0.0
        return self.terrain.elevation(x + self.anchor[0], y + self.anchor[1]) - self.anchor[2]

    def set_particle_scales(self, scales):
        self.scales = scales

    def set_particle_velocities(self, velocities):
        self.velocities = velocities

    def render(self, particles, dust):
        if self._background_frozen:
            rgb, hdr, depth = self._static_background
            display, self.linear_rgb = self.aerosol.composite(
                rgb, hdr.copy(), depth, particles, self.scales, self.velocities)
            return display
        properties = dust["radius"], tuple(dust["color"]), dust["opacity"], dust.get("roughness")
        if self._dust_properties != properties:
            radius, rgb, opacity, roughness = properties
            self.particle.GetRadiusAttr().Set(radius)
            self.particle.CreateExtentAttr([(-radius, -radius, -radius), (radius, radius, radius)])
            self.color.Set(self.Gf.Vec3f(*(channel / 255.0 for channel in rgb)))
            self.opacity.Set(opacity)
            if roughness is not None:
                self.roughness.Set(roughness)
            self._dust_properties = properties
        if self.rover is not None and not self.ground_dynamics:
            particles = particles.copy()
            particles[:, 2] += self.ground_height(particles[:, 0], particles[:, 1])
        visible = particles if self.aerosol is None else particles[:0]
        self.instancer.GetPositionsAttr().Set(self.Vt.Vec3fArray.FromNumpy(np.asarray(visible, dtype=np.float32)))
        self.instancer.GetProtoIndicesAttr().Set(self.Vt.IntArray.FromNumpy(np.zeros(len(visible), dtype=np.int32)))
        if self.scales is not None and self.aerosol is None:
            scales = np.repeat(np.asarray(self.scales, dtype=np.float32)[:, None], 3, axis=1)
            self.instancer.GetScalesAttr().Set(self.Vt.Vec3fArray.FromNumpy(scales))
        elif self._has_scales:
            self.instancer.GetScalesAttr().Clear()
        self._has_scales = self.scales is not None and self.aerosol is None
        required = (self.config["height"], self.config["width"])
        for _ in range(12):
            self.rep.orchestrator.step(rt_subframes=2, delta_time=self.period, pause_timeline=False)
            rgb = np.array(self.rgb.get_data(), copy=True)
            hdr = np.array(self.hdr.get_data(), copy=True)
            depth = np.asarray(self.depth.get_data()) if self.depth is not None else None
            chase = np.asarray(self.chase_annotator.get_data()) if self.chase_annotator is not None else None
            if (rgb.shape[:2] == required and hdr.shape[:2] == required and hdr.dtype.kind == "f"
                    and (depth is None or depth.shape[:2] == required)
                    and (chase is None or chase.shape[:2] == required)):
                break
            self.app.update()
        else:
            raise RuntimeError(f"Unexpected annotators RGB {rgb.shape}, HDR {hdr.shape} {hdr.dtype}")
        self.linear_rgb = np.ascontiguousarray(np.nan_to_num(hdr[..., :3], nan=0, posinf=0, neginf=0).clip(min=0),
                                               dtype=np.float32)
        if chase is not None:
            self.chase_rgb = np.array(chase[..., :3], dtype=np.uint8, copy=True)
        display = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        if self.aerosol is not None:
            if self.rover is not None:
                xyz, basis = self.camera_world_view()
                self.aerosol.set_view(xyz - self.anchor, basis)
            scales = self.scales if self.scales is not None else np.ones(len(particles))
            if self.config.get("cache_static_background") and self.rover is None:
                self._static_background = (display.copy(), self.linear_rgb.copy(), depth.reshape(required).copy())
            display, self.linear_rgb = self.aerosol.composite(display, self.linear_rgb, depth.reshape(required),
                                                            particles, scales, self.velocities)
        return display

    def freeze_static_background(self):
        if self.config.get("cache_static_background"):
            if self.rover is not None or self._static_background is None:
                raise RuntimeError("A fixed, warmed-up aerosol camera is required for static scene caching")
            self._background_frozen = True

    def close(self):
        if self.chase_annotator is not None:
            self.chase_annotator.detach([self.chase_product.path])
            self.chase_product.destroy()
        self.rgb.detach([self.product.path])
        self.hdr.detach([self.product.path])
        if self.depth is not None:
            self.depth.detach([self.product.path])
        self.product.destroy()


def native_panel(app, config, scene, sensor):
    import omni.ui as ui
    from omni.kit.viewport.utility import get_active_viewport

    rover_aerosol = scene.rover is not None and scene.aerosol is not None
    viewport = get_active_viewport()
    if viewport:
        viewport.camera_path = (scene.camera if rover_aerosol else scene.chase or scene.overview).GetPath().pathString
    state = {"active": True, "reset": False, "recording": None, "last_recording": None}
    source_width = 2 * config["camera"]["width"]
    output_width = min(config.get("preview_panel_width", 768), source_width)
    output_height = round((config["camera"]["height"] + 31) * output_width / source_width)
    window_title = "Mars Rover Controls" if rover_aerosol else "Mars Wind Event Lab"
    window_options = {"position_x": 28, "position_y": 68,
                      "flags": ui.WINDOW_FLAGS_NO_SAVED_SETTINGS | ui.WINDOW_FLAGS_NO_COLLAPSE
                     } if rover_aerosol else {}
    window = ui.Window(window_title, width=max(output_width + 32, 860 if scene.rover else 800),
                       height=max(output_height + (395 if rover_aerosol else 198), 530 if scene.rover else 445),
                       **window_options)
    provider = ui.ByteImageProvider()
    settings_name = ("isaac-rover-aerosol-scenario.json" if rover_aerosol
                     else "isaac-aerosol-scenario.json" if scene.aerosol else "isaac-scenario.json")
    settings_path = ROOT / "outputs" / settings_name
    tuning = {}
    keyboard = None
    keyboard_token = None
    drive_keys_enabled = False
    held = set()
    view_angles = [0.0, 0.0]
    drag_position = None

    def live_settings():
        return {key: round(model.as_float, 4) for key, model in tuning.items()}

    def stop():
        if state["recording"] is not None:
            state["recording"].finish()
            state["last_recording"] = state["recording"].path.name
            state["recording"] = None

    def record():
        if state["recording"] is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            active_config = {**config, "camera": {**config["camera"]}}
            if tuning:
                active_config["camera"]["threshold"] = live_settings()["event_threshold"]
            state["recording"] = Recording(ROOT / "datasets" / stamp, active_config,
                                           {"name": stamp, "seed": 42, "mode": "live"}, BACKEND)

    def select_camera(camera):
        if viewport:
            viewport.camera_path = camera.GetPath().pathString

    def stop_rover():
        held.clear()
        for model in rover_controls:
            model.set_value(0)

    def drive_value(index, value):
        rover_controls[index].set_value(value)
        state["active"] = True

    def drive_keys():
        nonlocal drive_keys_enabled
        drive_keys_enabled = not drive_keys_enabled
        stop_rover()
        keys_status.text = "Drive keys on · Esc releases" if drive_keys_enabled else "Drive keys off"
        if drive_keys_enabled:
            state["active"] = True

    def look_at(yaw, pitch):
        view_angles[:] = (float(np.clip(yaw, -110, 110)), float(np.clip(pitch, -30, 30)))
        scene.look(*view_angles)
        state["active"] = True

    def begin_look(x, y, button, _modifier):
        nonlocal drag_position
        if button == 0:
            drag_position = (x, y)

    def drag_look(x, y, *_event):
        nonlocal drag_position
        if drag_position is not None:
            old_x, old_y = drag_position
            drag_position = (x, y)
            look_at(view_angles[0] - (x - old_x) * 0.20, view_angles[1] - (y - old_y) * 0.16)

    def end_look(*_event):
        nonlocal drag_position
        drag_position = None

    def save_settings():
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(settings_path, {**config, "interactive_controls": [field.as_float for field in sliders],
                                  "rgb_brightness": brightness.as_float, "live_controls": live_settings()})

    def load_settings():
        if settings_path.is_file():
            saved = read_json(settings_path)
            for field, value in zip(sliders, saved["interactive_controls"], strict=True):
                field.set_value(value)
            for key, value in saved.get("live_controls", {}).items():
                if key in tuning:
                    tuning[key].set_value(value)
            brightness.set_value(saved.get("rgb_brightness", 1.7))
            if not rover_aerosol:
                state["reset"] = True

    with window.frame:
        with ui.VStack(spacing=4):
            sliders = []
            rover_controls = []
            bounds = (("Wind m/s", 0, 12), ("Direction deg", 0, 360),
                      ("Bed supply" if scene.ground_dynamics else "Concentration", 0, 1))
            defaults = [3, 0, 0.6]
            if scene.aerosol is None:
                bounds += (("Radius m", 0.005, 0.1),)
                defaults.append(config["dust"]["radius"])
            values = config.get("interactive_controls", defaults)
            for (text, low, high), value in zip(bounds, values, strict=True):
                with ui.HStack(height=20):
                    ui.Label(text, width=120)
                    slider = ui.FloatSlider(min=low, max=high)
                    slider.model.set_value(value)
                    sliders.append(slider.model)
            with ui.HStack(height=20):
                ui.Label("RGB brightness", width=120)
                brightness_slider = ui.FloatSlider(min=1.0, max=2.5)
                brightness = brightness_slider.model
                brightness.set_value(config.get("rgb_brightness", 1.7))
            if scene.rover:
                for label, low, high in (("Rover m/s", -2.0, 2.0), ("Turn deg/s", -45, 45)):
                    with ui.HStack(height=20):
                        ui.Label(label, width=120)
                        control = ui.FloatSlider(min=low, max=high)
                        control.model.set_value(0)
                        rover_controls.append(control.model)
            if rover_aerosol:
                with ui.HStack(height=26):
                    ui.Button("Forward", clicked_fn=lambda: drive_value(0, 1.0))
                    ui.Button("Reverse", clicked_fn=lambda: drive_value(0, -1.0))
                    ui.Button("Steer Left", clicked_fn=lambda: drive_value(1, 20.0))
                    ui.Button("Straight", clicked_fn=lambda: drive_value(1, 0))
                    ui.Button("Steer Right", clicked_fn=lambda: drive_value(1, -20.0))
                with ui.HStack(height=26):
                    ui.Button("Look Left", clicked_fn=lambda: look_at(view_angles[0] + 20, view_angles[1]))
                    ui.Button("Look Center", clicked_fn=lambda: look_at(0, 0))
                    ui.Button("Look Right", clicked_fn=lambda: look_at(view_angles[0] - 20, view_angles[1]))
                    ui.Button("Drive keys", clicked_fn=drive_keys)
                keys_status = ui.Label("Drive keys off", height=17)
                ui.Label("Drag the camera image to look around   ·   Drive keys: WASD / arrows", height=17)
                for key, label, low, high, default in (
                    ("lift_threshold_m_s", "Lift threshold m/s", 0.5, 10, config["dynamics"]["entrainment"]["threshold_m_s"]),
                    ("thermal_multiplier", "Thermal strength", 0, 2, 1),
                    ("aloft_multiplier", "Aloft wind", 0, 2, 1),
                    ("event_threshold", "EVIS threshold", 0.08, 0.85, config["camera"]["threshold"]),
                ):
                    with ui.HStack(height=20):
                        ui.Label(label, width=130)
                        control = ui.FloatSlider(min=low, max=high)
                        control.model.set_value(config.get("live_controls", {}).get(key, default))
                        tuning[key] = control.model
            with ui.HStack(height=28):
                ui.Button("Start", clicked_fn=lambda: state.update(active=True))
                ui.Button("Pause", clicked_fn=lambda: state.update(active=False))
                ui.Button("Reset", clicked_fn=lambda: state.update(reset=True))
                ui.Button("Record", clicked_fn=record)
                ui.Button("Stop recording", clicked_fn=stop)
                ui.Button("Overview", clicked_fn=lambda: select_camera(scene.overview))
                ui.Button("Rover cam" if scene.rover else "Fixed camera",
                          clicked_fn=lambda: select_camera(scene.camera))
                if scene.rover:
                    ui.Button("Chase", clicked_fn=lambda: select_camera(scene.chase))
                    ui.Button("Stop rover", clicked_fn=stop_rover)
                ui.Button("Save settings", clicked_fn=save_settings)
                ui.Button("Reload settings", clicked_fn=load_settings)
            status = ui.Label("", height=20)
            if rover_aerosol:
                motion_status = ui.Label("Speed 0.00 m/s   Trip 0.0 m", height=20)
            image_widget = ui.ImageWithProvider(provider, width=output_width, height=output_height)
            if rover_aerosol:
                image_widget.set_mouse_pressed_fn(begin_look)
                image_widget.set_mouse_moved_fn(drag_look)
                image_widget.set_mouse_released_fn(end_look)

    if rover_aerosol:
        import carb.input as ci
        import omni.appwindow

        appwindow = omni.appwindow.get_default_app_window()
        if appwindow is not None:
            keyboard = appwindow.get_keyboard()
            input_api = ci.acquire_input_interface()
            keys = ci.KeyboardInput
            forward_keys, reverse_keys = {keys.W, keys.UP}, {keys.S, keys.DOWN}
            left_keys, right_keys = {keys.A, keys.LEFT}, {keys.D, keys.RIGHT}
            motion_keys = forward_keys | reverse_keys | left_keys | right_keys
            press_types = {ci.KeyboardEventType.KEY_PRESS, ci.KeyboardEventType.KEY_REPEAT}

            def handle_input(event):
                if not (drive_keys_enabled and appwindow.is_focused() and
                        event.deviceType == ci.DeviceType.KEYBOARD):
                    return True
                item = event.event
                if item.type == ci.KeyboardEventType.CHAR:
                    return False
                if item.input == keys.ESCAPE and item.type == ci.KeyboardEventType.KEY_PRESS:
                    drive_keys()
                    return False
                if item.input == keys.SPACE and item.type == ci.KeyboardEventType.KEY_PRESS:
                    stop_rover()
                    return False
                if item.input in motion_keys:
                    if item.type in press_types:
                        held.add(item.input)
                    elif item.type == ci.KeyboardEventType.KEY_RELEASE:
                        held.discard(item.input)
                    return False
                return True

            # Subscribe before the editor's hotkey and text handlers when drive keys are armed.
            keyboard_token = input_api.subscribe_to_input_events(handle_input, order=-90000)

    lab = Lab(config, scene, 42, sensor(config["camera"]))
    latest = None
    displayed_brightness = None
    ready = False
    timestamp = 0
    rate_elapsed, rate_timestamp, realtime_rate = monotonic(), 0, None
    try:
        while app.is_running():
            if state["reset"]:
                stop()
                if scene.rover:
                    stop_rover()
                    scene.rover.reset()
                    if rover_aerosol:
                        look_at(0, 0)
                lab = Lab(config, scene, 42, sensor(config["camera"]))
                rate_elapsed, rate_timestamp, realtime_rate = monotonic(), 0, None
                state["reset"] = False
            if state["active"]:
                wind = tuple(field.as_float for field in sliders[:3])
                controls = live_settings()
                if controls:
                    lab.dust.threshold = controls["lift_threshold_m_s"]
                    lab.dust.field.thermal_multiplier = controls["thermal_multiplier"]
                    lab.dust.field.aloft_multiplier = controls["aloft_multiplier"]
                    controls["event_reference_reset"] = int(lab.sensor.set_threshold(controls["event_threshold"]))
                if scene.aerosol is None:
                    config["dust"]["radius"] = sliders[3].as_float
                if scene.rover:
                    command = tuple(field.as_float for field in rover_controls)
                    if keyboard is not None and not appwindow.is_focused():
                        held.clear()
                    if held:
                        forward = int(bool(forward_keys & held) - bool(reverse_keys & held))
                        turn = int(bool(left_keys & held) - bool(right_keys & held))
                        command = (1.1 * forward, 25 * turn)
                    scene.rover.command(*command)
                timestamp, rgb, events, count = result = lab.step(wind)
                if state["recording"] is not None:
                    state["recording"].add(result, wind, config["dust"]["radius"], pose=scene.rover_pose(),
                                           dynamics=lab.dynamics, controls=controls or None,
                                           camera_pose=scene.camera_pose() if rover_aerosol else None)
                latest = (rgb, events)
                recording_status = "Idle"
                if state["recording"] is not None:
                    recording_status = f"Recording {state['recording'].path.name}"
                elif state["last_recording"] is not None:
                    recording_status = f"Saved {state['last_recording']}"
                status.text = (f"{timestamp / 1e6:.2f}s   {wind[0]:.2f} m/s   {wind[1]:.0f} deg   "
                               f"c={wind[2]:.2f}   {len(events)} events   {recording_status}")
                if lab.dynamics is not None:
                    status.text += f"   Air {count} / Bed {lab.dynamics['bed']}"
                if rover_aerosol:
                    now = monotonic()
                    if now - rate_elapsed >= 1:
                        realtime_rate = (timestamp - rate_timestamp) / (1e6 * (now - rate_elapsed))
                        rate_elapsed, rate_timestamp = now, timestamp
                    rover = scene.rover
                    rate = "" if realtime_rate is None else f"   Sim rate {realtime_rate:.2f}x"
                    edge = "   Terrain edge" if rover.terrain_limited else ""
                    motion_status.text = (f"Speed {rover.actual_speed:.2f} m/s   Trip {rover.odometer:.1f} m   "
                                          f"Command {rover.speed:+.1f} m/s   View {view_angles[0]:+.0f}°{rate}{edge}")
            elif rover_aerosol:
                rate_elapsed, rate_timestamp, realtime_rate = monotonic(), timestamp, None
                motion_status.text = f"Paused   Trip {scene.rover.odometer:.1f} m   View {view_angles[0]:+.0f}°"
            gain = brightness.as_float
            if latest is not None and (state["active"] or gain != displayed_brightness):
                frame = comparison(*latest, "Rover camera" if scene.rover else "Fixed camera", rgb_brightness=gain,
                                   show_coverage=True)
                if frame.size != (output_width, output_height):
                    frame = frame.resize((output_width, output_height), Image.Resampling.LANCZOS)
                frame = frame.convert("RGBA")
                provider.set_bytes_data(list(frame.tobytes()), [output_width, output_height])
                if rover_aerosol and not ready:
                    handle = ui.Workspace.get_window(window_title)
                    if handle is not None:
                        handle.focus()
                    print("ROVER_AEROSOL_PANEL_READY", flush=True)
                    ready = True
                displayed_brightness = gain
            app.update()
    finally:
        if keyboard_token is not None:
            input_api.unsubscribe_to_input_events(keyboard_token)
        stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/lab.json")
    parser.add_argument("--experiments", type=Path, default=ROOT / "configs/experiments.json")
    parser.add_argument("--evis", type=Path, required=True)
    parser.add_argument("--graphics", choices=("default", "d3d12"), default="default")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.scene is None and not args.smoke_test and config.get("scene"):
        args.scene = Path(config["scene"])
    if args.smoke_test == bool(args.scene):
        parser.error("Choose exactly one of --scene and --smoke-test")
    if args.scene and not args.scene.is_file():
        parser.error(f"Scene not found: {args.scene}")
    if not (args.evis / "dvs_gen" / "dvs" / "processor.py").is_file():
        parser.error(f"EVIS checkout not found: {args.evis}")
    sys.path.insert(0, str(args.evis.resolve()))
    experiments = read_json(args.experiments)["experiments"]
    scene_path = args.scene.absolute() if args.scene else None
    if scene_path is None:
        config["scene"] = "isaac_flat_moving_sphere"
    else:
        config["scene"] = str(scene_path.relative_to(ROOT) if scene_path.is_relative_to(ROOT) else scene_path)
    if args.smoke_test:
        config.pop("dynamics", None)
        config["scene_anchor_world_m"] = [0, 0, 0]
        config["dust"].update({"capacity": 1, "radius": 0.32, "opacity": 1.0, "diffusion": 0,
                               "origin": [0, 0, 0.7], "spread": [0, 0, 0], "lifetime": [5, 5]})
        experiments = [{"name": "moving_sphere", "seconds": 1.5, "seed": 42,
                        "schedule": [{"time": 0, "speed": 2, "direction": 0, "concentration": 1}]}]
    from isaacsim import SimulationApp
    extra_args = ["--/app/vulkan=false"] if args.graphics == "d3d12" else []
    app = SimulationApp({"headless": args.batch is not None, "renderer": "RaytracedLighting",
                         "width": 960, "height": 540, "anti_aliasing": 0, "extra_args": extra_args})
    try:
        factory = lambda camera: IsaacScene(app, scene_path, camera,
                                            config.get("scene_anchor_world_m", [0, 0, 0]), config["hz"],
                                            config.get("rover"), record_chase=args.batch is not None,
                                            ground_dynamics="dynamics" in config)
        sensor = lambda camera: EvisSensor(camera["threshold"])
        if args.batch:
            label = BACKEND + ("/moving_sphere_smoke" if args.smoke_test else "/marslab_asset")
            batch(config, experiments, args.batch, factory, label, sensor)
        else:
            scene = factory(config["camera"])
            try:
                native_panel(app, config, scene, sensor)
            finally:
                scene.close()
    except Exception:
        traceback.print_exc()
        app.app.post_quit(1)
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
