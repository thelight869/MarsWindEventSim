"""Sample the same triangle grid used by the MarsLab terrain viewer."""
import numpy as np

from .lab import read_json


class MarsTerrain:
    def __init__(self, path):
        data = read_json(path)
        self.size = int(data["n"])
        self.width = float(data["width"])
        self.height = float(data["height"])
        self.heights = np.asarray(data["heights"], dtype=float).reshape(self.size, self.size)

    def elevation(self, x, y):
        column = np.clip((np.asarray(x) / self.width + 0.5) * (self.size - 1), 0, self.size - 1)
        row = np.clip((0.5 - np.asarray(y) / self.height) * (self.size - 1), 0, self.size - 1)
        i = np.minimum(row.astype(int), self.size - 2)
        j = np.minimum(column.astype(int), self.size - 2)
        u, v = column - j, row - i
        a, b = self.heights[i, j], self.heights[i, j + 1]
        c, d = self.heights[i + 1, j], self.heights[i + 1, j + 1]
        return np.where(u + v <= 1, a + u * (b - a) + v * (c - a),
                        d + (1 - v) * (b - d) + (1 - u) * (c - d))
