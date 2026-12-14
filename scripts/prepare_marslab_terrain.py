"""Convert the bundled MarsLab HiRISE preview mesh into a textured USD stage."""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from src.terrain import MarsTerrain


def prepare(source, output):
    terrain = MarsTerrain(source / "terrain.json")
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "terrain.jpg", output / "terrain.jpg")
    shutil.copyfile(source / "terrain.json", output / "terrain.json")
    stage = Usd.Stage.CreateNew(str((output / "terrain.usdc").absolute()))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/World/HiRISETerrain")
    n = terrain.size
    u, v = np.meshgrid(np.linspace(0, 1, n, dtype=np.float32), np.linspace(1, 0, n, dtype=np.float32))
    points = np.stack(((u - 0.5) * terrain.width, (v - 0.5) * terrain.height, terrain.heights), axis=-1)
    points = np.ascontiguousarray(points.reshape(-1, 3), dtype=np.float32)
    a = np.arange(n * n, dtype=np.int32).reshape(n, n)[:-1, :-1].ravel()
    triangles = np.stack((a, a + n, a + 1, a + 1, a + n, a + n + 1), axis=1).ravel()
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles) // 3, 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0).tolist()), Gf.Vec3f(*points.max(axis=0).tolist())])
    uv = np.stack((u, v), axis=-1).reshape(-1, 2)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                         UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(uv))
    material = UsdShade.Material.Define(stage, "/World/TerrainMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/TerrainMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    uv_reader = UsdShade.Shader.Define(stage, "/World/TerrainMaterial/ST")
    uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
    uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    image = UsdShade.Shader.Define(stage, "/World/TerrainMaterial/Albedo")
    image.CreateIdAttr("UsdUVTexture")
    image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./terrain.jpg"))
    image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_reader.ConnectableAPI(), "result")
    image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    print(f"{output}: {len(points)} HiRISE vertices; {terrain.heights.min():.2f}–{terrain.heights.max():.2f} m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
