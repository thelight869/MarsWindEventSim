"""Add static foreground gravel at metre scale on a sampled heightfield."""
import math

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
