"""Kinematic Perseverance drive on the decoded MarsLab elevation grid."""
import math
from pathlib import Path

import numpy as np


class RoverRig:
    def __init__(self, stage, config, terrain):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        self.Gf = Gf
        self.terrain = terrain
        self.config = config
        self.path = "/World/RoverRig"
        self.prim = UsdGeom.Xform.Define(stage, self.path)
        self.transform = self.prim.AddTransformOp()
        model = UsdGeom.Xform.Define(stage, self.path + "/Perseverance")
        asset = Path(config["asset"]).absolute()
        if not asset.is_file():
            raise FileNotFoundError(f"MarsLab rover USD missing: {asset}")
        model.GetPrim().GetReferences().AddReference(asset.as_posix())
        self.wheels = []
        for prim in Usd.PrimRange(model.GetPrim()):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.CreateAttribute("physxArticulation:articulationEnabled", Sdf.ValueTypeNames.Bool).Set(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
            if prim.GetName().startswith("Body_Wheel"):
                wheel = UsdGeom.Xformable(prim)
                basis = wheel.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractRotation()
                axis = Gf.Matrix4d().SetRotate(basis.GetInverse()).TransformDir(Gf.Vec3d(0, 1, 0))
                self.wheels.append((wheel.AddOrientOp(opSuffix="travel"), axis))
        if len(self.wheels) != 6:
            raise RuntimeError(f"MarsLab Perseverance expected six wheels, found {len(self.wheels)}")
        self.reset()

    def reset(self):
        self.x, self.y = self.config["position_xy"]
        self.yaw = math.radians(self.config["heading_deg"])
        self.distance = 0.0
        self.odometer = 0.0
        self.command(0, 0)
        self.advance(0)

    def command(self, speed, turn):
        self.speed, self.turn = float(speed), float(turn)

    def advance(self, dt):
        delta = math.radians(self.turn) * dt
        heading = self.yaw + delta / 2
        travel = self.speed * dt
        previous_x, previous_y = self.x, self.y
        self.yaw = (self.yaw + delta + math.pi) % (2 * math.pi) - math.pi
        self.x = float(np.clip(self.x + travel * math.cos(heading), 4 - self.terrain.width / 2,
                               self.terrain.width / 2 - 4))
        self.y = float(np.clip(self.y + travel * math.sin(heading), 4 - self.terrain.height / 2,
                               self.terrain.height / 2 - 4))
        moved = math.hypot(self.x - previous_x, self.y - previous_y)
        self.actual_speed = moved / dt if dt else 0.0
        self.odometer += moved
        self.distance += math.copysign(moved, travel)
        self.terrain_limited = moved + 1e-9 < abs(travel)
        altitude = self.terrain.elevation
        self.z = float(altitude(self.x, self.y)) + self.config.get("clearance_m", 0.10)
        normal = np.array([altitude(self.x - 0.5, self.y) - altitude(self.x + 0.5, self.y),
                           altitude(self.x, self.y - 0.5) - altitude(self.x, self.y + 0.5), 1.0])
        up = normal / np.linalg.norm(normal)
        direction = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        side = np.cross(up, direction)
        side /= np.linalg.norm(side)
        forward = np.cross(side, up)
        gf = self.Gf
        matrix = gf.Matrix4d(*forward, 0, *side, 0, *up, 0, self.x, self.y, self.z, 1)
        self.transform.Set(matrix)
        wheel_angle = math.degrees(self.distance / 0.26288) % 360
        for op, axis in self.wheels:
            quat = gf.Rotation(axis, wheel_angle).GetQuat()
            op.Set(gf.Quatf(quat.GetReal(), gf.Vec3f(quat.GetImaginary())))
