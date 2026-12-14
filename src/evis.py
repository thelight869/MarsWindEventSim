"""Run the unmodified EVIS log-intensity processor at the renderer frame rate."""
import numpy as np

from .events import EVENT_DTYPE


class EvisSensor:
    def __init__(self, threshold, device="cpu"):
        import torch
        from dvs_gen.dvs.processor import BatchedMultiCamProcessor

        self.torch = torch
        self.device = device
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.processor = BatchedMultiCamProcessor(self, "fixed", threshold=threshold,
                                                  time_jitter=False, max_events=0)
        self.events = None

    def record(self, camera_name, env_ids, xs, ys, ps, t):
        self.events = np.empty(xs.numel(), dtype=EVENT_DTYPE)
        self.events["x"] = xs.cpu().numpy()
        self.events["y"] = ys.cpu().numpy()
        self.events["p"] = ps.cpu().numpy()
        self.events["t"] = round(t * 1_000_000)

    def set_threshold(self, threshold):
        if threshold == self.processor.threshold:
            return False
        self.processor.threshold = threshold
        if self.processor.needs_reset_mask is not None:
            self.processor.needs_reset_mask.fill_(True)
        return True

    def sample(self, linear_rgb, timestamp_us):
        self.events = np.empty(0, dtype=EVENT_DTYPE)
        rgb = self.torch.as_tensor(np.ascontiguousarray(linear_rgb), device=self.device)
        self.processor(rgb[None], timestamp_us / 1_000_000)
        return self.events
