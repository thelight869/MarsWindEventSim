"""Independent offline sensor model with log-intensity threshold crossings."""
import numpy as np

EVENT_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("t", "<i8"), ("p", "i1")])


class ContrastSensor:
    def __init__(self, threshold):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("threshold must be finite and positive")
        self.threshold = threshold
        self.reference = None

    def sample(self, linear_rgb, timestamp_us):
        luminance = linear_rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        sample = np.log(np.maximum(luminance, 1e-5))
        if self.reference is None:
            self.reference = sample.copy()
            self.previous = sample
            self.timestamp = timestamp_us
            return np.empty(0, dtype=EVENT_DTYPE)
        if timestamp_us <= self.timestamp:
            raise ValueError("sample time must increase")
        delta = sample - self.reference
        count = np.floor(np.abs(delta) / self.threshold).astype(np.int32)
        y, x = np.nonzero(count)
        per_pixel = count[y, x]
        polarity = np.sign(delta[y, x]).astype(np.int8)
        px = np.repeat(x, per_pixel)
        py = np.repeat(y, per_pixel)
        sign = np.repeat(polarity, per_pixel)
        level = np.arange(len(px)) - np.repeat(np.cumsum(per_pixel) - per_pixel, per_pixel) + 1
        crossing = self.reference[py, px] + sign * level * self.threshold
        fraction = np.clip((crossing - self.previous[py, px]) /
                           (sample[py, px] - self.previous[py, px]), 0, 1)
        time = self.timestamp + np.maximum(1, np.rint(fraction * (timestamp_us - self.timestamp))).astype(np.int64)
        events = np.empty(len(px), dtype=EVENT_DTYPE)
        events["x"], events["y"], events["t"], events["p"] = px, py, time, sign
        self.reference[y, x] += polarity * per_pixel * self.threshold
        self.previous = sample
        self.timestamp = timestamp_us
        return events[np.argsort(time, kind="stable")]


def event_image(events, shape):
    image = np.full((*shape, 3), 16, dtype=np.uint8)
    pos = events["p"] > 0
    np.maximum.at(image[..., 0], (events["y"][pos], events["x"][pos]), 255)
    np.maximum.at(image[..., 1], (events["y"][~pos], events["x"][~pos]), 180)
    np.maximum.at(image[..., 2], (events["y"][~pos], events["x"][~pos]), 255)
    return image


def srgb_to_linear(rgb):
    values = np.asarray(rgb, dtype=np.float32) / 255
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
