"""Add static foreground gravel at metre scale on a sampled heightfield."""
import math
from pathlib import Path

import numpy as np


def add_gravel(stage, path, ground_height, bounds, seed):
    from pxr import Gf, UsdGeom, Vt

    xmin, xmax, ymin, ymax = bounds
    rng = np.random.default_rng(seed)
    size = np.concatenate((np.exp(rng.uniform(np.log(0.018), np.log(0.13), 2600)),
                           rng.uniform(0.14, 0.36, 125)))
    count = len(size)
    xy = rng.uniform([xmin, ymin], [xmax, ymax], (count, 2))
    thickness = size * rng.uniform(0.32, 0.65, count)
    center = np.column_stack((xy, ground_height(*xy.T) - thickness * 0.16))

    phi = (1 + math.sqrt(5)) / 2
    vertices = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ]) / math.sqrt(1 + phi**2)
    triangles = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)
    scale = np.stack((size, size * rng.uniform(0.60, 1.15, count), thickness), axis=1)
    local = vertices * scale[:, None, :] * rng.uniform(0.82, 1.18, (count, len(vertices), 1))
    angles = rng.uniform(0, math.tau, count)
    cosine = np.cos(angles)[:, None]
    sine = np.sin(angles)[:, None]
    x = local[:, :, 0] * cosine - local[:, :, 1] * sine
    y = local[:, :, 0] * sine + local[:, :, 1] * cosine
    points = np.ascontiguousarray((np.stack((x, y, local[:, :, 2]), axis=2) +
                                   center[:, None, :]).reshape(-1, 3), dtype=np.float32)
    faces = triangles + np.arange(count, dtype=np.int32)[:, None, None] * len(vertices)
    dark = np.array([0.12, 0.063, 0.035])
    light = np.array([0.37, 0.22, 0.12])
    colors = dark + rng.uniform(0, 1, (count, 1)) * (light - dark)
    colors = np.repeat(colors, len(triangles), axis=0).astype(np.float32)

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(count * len(triangles), 3, dtype=np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
    colors_attr = mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform)
    colors_attr.Set(Vt.Vec3fArray.FromNumpy(colors))


# Each ring gives normalized height, horizontal radius and sideways lean.
_BASALT_PROFILES = {
    "shelter": ((0, .78, 0), (.10, 1, 0), (.40, .95, -.05),
                (.64, .81, -.12), (.83, .55, -.28), (1, .16, -.40)),
    "obstacle": ((0, .78, 0), (.17, .96, 0), (.45, 1, 0),
                 (.69, .92, .01), (.91, .76, .03), (1, .54, .03)),
    "normal": ((0, .73, 0), (.13, 1, 0), (.34, .86, .05),
               (.57, .65, .09), (.77, .48, .14), (1, .11, .19)),
}


def add_basalt(stage, path, ground_height, rocks):
    """Place rough, fractured basalt meshes on the terrain in lab coordinates."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    UsdGeom.Xform.Define(stage, path)
    material = UsdShade.Material.Define(stage, f"{path}/Material")
    reader = UsdShade.Shader.Define(stage, f"{path}/Material/Grain")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    shader = UsdShade.Shader.Define(stage, f"{path}/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float3))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.93)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    sides = 16
    azimuth = np.arange(sides) * (math.tau / sides)
    for index, rock in enumerate(rocks):
        if rock.get("scan_asset"):
            _add_rock_scan(stage, f"{path}/Rock_{index + 1}", ground_height, rock)
            continue
        rng = np.random.default_rng(440 + index)
        profile = np.asarray(_BASALT_PROFILES[rock["shape"]])
        length, width, height = rock["size_m"]
        center_x, center_y = rock["xy_m"]
        yaw = math.radians(rock["yaw_deg"])
        outline = rng.uniform(.89, 1.11, sides)
        angle = azimuth + rng.uniform(-.09, .09, sides)
        radius = profile[:, 1, None] * outline * rng.uniform(.91, 1.09, (len(profile), sides))
        x = length * (.5 * radius * np.cos(angle) + profile[:, 2, None])
        y = width * (.5 * radius * np.sin(angle))
        z = height * (profile[:, 0, None] + rng.uniform(-.06, .06, x.shape))
        world_x = center_x + x * math.cos(yaw) - y * math.sin(yaw)
        world_y = center_y + x * math.sin(yaw) + y * math.cos(yaw)
        base = float(ground_height(center_x, center_y)) - .11 * height
        z[0] = np.minimum(z[0] + base, ground_height(world_x[0], world_y[0]) - .05) - base
        vertices = np.stack((world_x, world_y, base + z), axis=-1).reshape(-1, 3)
        faces = []
        for ring in range(len(profile) - 1):
            for side in range(sides):
                a, b = ring * sides + side, ring * sides + (side + 1) % sides
                c, d = a + sides, b + sides
                faces.extend(((a, b, d), (a, d, c)))
        top = (len(profile) - 1) * sides
        faces.extend((top, top + side, top + side + 1) for side in range(1, sides - 1))
        faces.extend((0, side + 1, side) for side in range(1, sides - 1))

        # Create smaller facets within each fracture plane and keep color variation
        # subtle enough to read as dark basalt under the warm scene lighting.
        corners = vertices[np.asarray(faces)]
        centroids = corners.mean(axis=1)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        unit = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        centroids += unit * rng.uniform(-.013, .013, (len(faces), 1)) * height
        points = np.ascontiguousarray(np.vstack((vertices, centroids)), dtype=np.float32)
        a, b, c = np.asarray(faces, dtype=np.int32).T
        m = np.arange(len(vertices), len(points), dtype=np.int32)
        facets = np.stack((a, b, m, b, c, m, c, a, m), axis=1)
        shade = np.repeat(rng.uniform(.058, .125, len(faces)), 3)
        shade *= rng.uniform(.84, 1.16, len(shade))
        colors = (shade[:, None] * np.array([1.0, .98, .93])).astype(np.float32)

        mesh = UsdGeom.Mesh.Define(stage, f"{path}/Rock_{index + 1}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(facets.ravel()))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(colors), 3, dtype=np.int32)))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(Vt.Vec3fArray.FromNumpy(colors))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def _add_rock_scan(stage, path, ground_height, rock):
    """Reference a textured metre-scale scan and fit it into the rock footprint."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    asset = Path(rock["scan_asset"]).absolute()
    source = Usd.Stage.Open(asset.as_posix())
    if not source or UsdGeom.GetStageUpAxis(source) != UsdGeom.Tokens.z:
        raise ValueError(f"Expected a Z-up rock scan: {asset}")
    bound = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_,
                                 UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    limits = bound.ComputeWorldBound(source.GetDefaultPrim()).ComputeAlignedRange()
    dimensions = np.asarray(limits.GetSize())
    scale = np.asarray(rock["size_m"]) / dimensions
    x, y = rock["xy_m"]
    base = float(ground_height(x, y)) - 0.06
    placement = UsdGeom.Xform.Define(stage, path)
    placement.AddTranslateOp().Set(Gf.Vec3d(x, y, base))
    placement.AddRotateZOp().Set(float(rock["yaw_deg"]))
    placement.AddScaleOp().Set(Gf.Vec3f(*scale.tolist()))
    center = np.asarray(limits.GetMidpoint())
    center[2] = limits.GetMin()[2]
    offset = UsdGeom.Xform.Define(stage, path + "/Offset")
    offset.AddTranslateOp().Set(Gf.Vec3d(*(-center).tolist()))
    model = UsdGeom.Xform.Define(stage, path + "/Offset/Scan")
    model.GetPrim().GetReferences().AddReference(asset.as_posix())
    if rock.get("scan_diffuse"):
        # RTX can use the straightforward PreviewSurface graph directly,
        # independent of a scan's alternate MaterialX render context.
        diffuse = Path(rock["scan_diffuse"]).absolute()
        if not diffuse.is_file():
            raise FileNotFoundError(diffuse)
        material = UsdShade.Material.Define(stage, path + "/RenderMaterial")
        uv = UsdShade.Shader.Define(stage, path + "/RenderMaterial/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, path + "/RenderMaterial/Color")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(diffuse.as_posix()))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        surface = UsdShade.Shader.Define(stage, path + "/RenderMaterial/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.9)
        material.CreateSurfaceOutput().ConnectToSource(
            surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        for prim in Usd.PrimRange(model.GetPrim()):
            if prim.IsA(UsdGeom.Mesh):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
