"""Footprint-aware continuous risk costs with explicit prediction timestamps."""
from dataclasses import dataclass
import numpy as np
from .geometry import footprint_clearance, wrap_angle

METHODS = ("current", "top1", "multimodal")

def _finite(value, name):
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    return result

@dataclass(frozen=True)
class RiskConfig:
    horizon_s: float = 3.0
    buffer_base_m: float = 0.5
    buffer_growth_m_per_s: float = 0.05
    pedestrian_radius_m: float = 0.3
    query_chunk_size: int = 4096
    mode_temperature: float = 1.0
    vehicle_temperature: float | None = None
    pedestrian_temperature: float | None = None

    def __post_init__(self):
        if (not np.isfinite([self.horizon_s, self.buffer_base_m, self.buffer_growth_m_per_s,
                             self.pedestrian_radius_m, self.mode_temperature]).all()
                or self.horizon_s <= 0 or self.buffer_base_m <= 0
                or self.buffer_growth_m_per_s < 0 or self.pedestrian_radius_m <= 0 or self.mode_temperature <= 0
                or isinstance(self.query_chunk_size, bool)
                or not isinstance(self.query_chunk_size, int) or self.query_chunk_size <= 0):
            raise ValueError("Invalid risk configuration")
        typed = (self.vehicle_temperature, self.pedestrian_temperature)
        if any(t is not None for t in typed):
            if (any(t is None for t in typed) or not np.isfinite(typed).all()
                    or min(typed) <= 0 or self.mode_temperature != 1.0):
                raise ValueError("Provide both positive type temperatures and scalar temperature 1")

class RiskField:
    @classmethod
    def from_current_observations(cls, *, current_scene_xy, target_ids, agent_type,
                                  target_size_wlh, current_yaw_rad, robot_radius_m,
                                  config=None, generated_at_s=0.0, query_time_s=None):
        config = config or RiskConfig()
        current = _finite(current_scene_xy, "current positions")
        prediction = {"trajectories_scene_xy": np.broadcast_to(current[:, None, None], (len(current), 6, 1, 2)),
                      "mode_probabilities": np.full((len(current), 6), 1 / 6),
                      "future_offsets_s": np.array([config.horizon_s])}
        return cls(prediction, current_scene_xy=current, target_ids=target_ids,
                   agent_type=agent_type, target_size_wlh=target_size_wlh,
                   current_yaw_rad=current_yaw_rad, robot_radius_m=robot_radius_m,
                   config=config, method="current", generated_at_s=generated_at_s,
                   query_time_s=query_time_s)

    def __init__(self, scene_prediction, *, current_scene_xy, target_ids, agent_type,
                 target_size_wlh, current_yaw_rad, robot_radius_m,
                 method="multimodal", config=None, generated_at_s=0.0, query_time_s=None):
        self.config = config or RiskConfig()
        if method not in METHODS or not isinstance(self.config, RiskConfig):
            raise ValueError("Invalid risk method/config")
        self.generated_at_s = float(generated_at_s)
        self.query_time_s = float(generated_at_s if query_time_s is None else query_time_s)
        if not np.isfinite([self.generated_at_s, self.query_time_s]).all() or self.query_time_s < self.generated_at_s:
            raise ValueError("Invalid prediction/query timestamp")
        current = _finite(current_scene_xy, "current positions")
        if current.ndim != 2 or current.shape[1:] != (2,):
            raise ValueError("Current positions must be [N,2]")
        n = len(current)
        ids = np.asarray(target_ids)
        kinds = np.asarray(agent_type)
        if n == 0:
            ids = ids.astype(str)
            kinds = kinds.astype(np.int64)
        sizes = _finite(target_size_wlh, "target sizes")
        yaw = _finite(current_yaw_rad, "current yaw")
        if (ids.shape != (n,) or ids.dtype.kind not in "US" or len(set(ids.tolist())) != n
                or any(not str(x).strip() for x in ids)
                or kinds.shape != (n,) or kinds.dtype.kind not in "iu"
                or not np.isin(kinds, [0, 1]).all() or sizes.shape != (n, 3)
                or (sizes <= 0).any() or yaw.shape != (n,)
                or not np.isfinite(robot_radius_m) or robot_radius_m <= 0):
            raise ValueError("Invalid current footprint metadata")
        paths = _finite(scene_prediction["trajectories_scene_xy"], "prediction")
        p = _finite(scene_prediction["mode_probabilities"], "probabilities")
        times = _finite(scene_prediction["future_offsets_s"], "prediction times")
        if (times.ndim != 1 or not len(times) or times[0] <= 0 or (np.diff(times) <= 0).any()
                or times[-1] + 1e-9 < self.age_s + self.config.horizon_s
                or paths.shape != (n, 6, len(times), 2) or p.shape != (n, 6)
                or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError("Prediction must cover age + horizon with six normalized modes")
        self._top1 = p.argmax(axis=1)
        if method == "current":
            paths = np.broadcast_to(current[:, None, None], (n, 1, len(times), 2)).copy()
            p = np.ones((n, 1))
        elif method == "top1":
            paths = paths[np.arange(n), self._top1][:, None]
            p = np.ones((n, 1))
        elif self.config.vehicle_temperature is not None and n:
            # Old calibration semantics: clip, log/T, normalize, float32.
            temperatures = np.where(kinds == 0, self.config.vehicle_temperature,
                                    self.config.pedestrian_temperature)
            logp = np.log(np.clip(p, 1e-12, 1.0)) / temperatures[:, None]
            p = np.exp(logp - logp.max(axis=1, keepdims=True))
            p = (p / p.sum(axis=1, keepdims=True)).astype(np.float32)
        elif self.config.mode_temperature != 1.0 and n:
            # Preserve zeros and raw Top-1 ordering; only risk weights change.
            logp = np.full_like(p, -np.inf)
            np.log(p, out=logp, where=p > 0)
            logp /= self.config.mode_temperature
            p = np.exp(logp - logp.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
        self._positions = np.concatenate((np.broadcast_to(current[:, None, None],
                                     (n, paths.shape[1], 1, 2)), paths), axis=2)
        deltas = np.diff(self._positions, axis=2)
        mode_yaw = np.empty(deltas.shape[:-1])
        previous = np.broadcast_to(yaw[:, None], deltas.shape[:2]).copy()
        for step in range(len(times)):
            moving = np.linalg.norm(deltas[:, :, step], axis=-1) > 1e-6
            previous = np.where(moving, np.arctan2(deltas[:, :, step, 1], deltas[:, :, step, 0]), previous)
            mode_yaw[:, :, step] = previous
        self._yaws = np.concatenate((np.broadcast_to(yaw[:, None, None],
                                (n, paths.shape[1], 1)), mode_yaw), axis=2)
        self._times = np.r_[0.0, times]
        self._weights, self._current, self._ids = p.copy(), current.copy(), ids.copy()
        self._kinds, self._sizes, self._current_yaws = kinds.copy(), sizes.copy(), yaw.copy()
        self.robot_radius_m, self.method = float(robot_radius_m), method
        for value in (self._positions, self._yaws, self._times, self._weights,
                      self._current, self._ids, self._kinds, self._sizes, self._current_yaws, self._top1):
            value.setflags(write=False)

    @property
    def age_s(self):
        return self.query_time_s - self.generated_at_s

    def _poses(self, times):
        high = np.clip(np.searchsorted(self._times, times, side="right"), 1, len(self._times) - 1)
        low = high - 1
        a = (times - self._times[low]) / (self._times[high] - self._times[low])
        centres = self._positions[:, :, low] * (1 - a)[None, None, :, None] + self._positions[:, :, high] * a[None, None, :, None]
        yaws = wrap_angle(self._yaws[:, :, low] + a[None, None] *
                          wrap_angle(self._yaws[:, :, high] - self._yaws[:, :, low]))
        return centres, yaws

    def query(self, points_scene_xy, offsets_s):
        points = _finite(points_scene_xy, "points")
        offsets = _finite(offsets_s, "query times")
        if points.ndim < 1 or points.shape[-1] != 2 or (offsets < 0).any() or (offsets > self.config.horizon_s + 1e-9).any():
            raise ValueError("Invalid risk query")
        times = np.broadcast_to(offsets, points.shape[:-1]).reshape(-1) + self.age_s
        flat = points.reshape(-1, 2)
        result = np.zeros(len(flat))
        for start in range(0, len(flat), self.config.query_chunk_size):
            end = start + self.config.query_chunk_size
            unique, inverse = np.unique(times[start:end], return_inverse=True)
            centres, yaws = self._poses(unique)
            width = self.config.buffer_base_m + self.config.buffer_growth_m_per_s * times[start:end]
            no_event = np.ones(len(inverse))
            for n in range(len(self._current)):
                gap = footprint_clearance(flat[start:end][None], centres[n][:, inverse],
                                          yaws[n][:, inverse], self._kinds[n], self._sizes[n],
                                          self.robot_radius_m, self.config.pedestrian_radius_m)
                kernel = np.exp(-0.5 * (np.maximum(gap, 0) / width[None]) ** 2)
                agent = (kernel * self._weights[n, :, None]).sum(axis=0)
                no_event *= 1 - np.clip(agent, 0, 1)
            result[start:end] = np.clip(1 - no_event, 0, 1)
        return result.reshape(points.shape[:-1])

    def current_occupancy(self):
        return {"target_ids": self._ids.copy(), "agent_type": self._kinds.copy(),
                "centres_scene_xy": self._current.copy(), "current_yaw_rad": self._current_yaws.copy(),
                "target_size_wlh": self._sizes.copy(), "robot_radius_m": self.robot_radius_m,
                "pedestrian_radius_m": self.config.pedestrian_radius_m}

    def current_overlap(self, points_scene_xy):
        points = _finite(points_scene_xy, "points")
        result = np.zeros(points.shape[:-1], bool)
        for n in range(len(self._ids)):
            result |= footprint_clearance(points, self._current[n], self._current_yaws[n],
                                          self._kinds[n], self._sizes[n], self.robot_radius_m,
                                          self.config.pedestrian_radius_m) <= 0
        return result

    def score_trajectories(self, trajectories_scene_xy, offsets_s):
        paths = _finite(trajectories_scene_xy, "paths")
        times = _finite(offsets_s, "times")
        if (times.ndim != 1 or len(times) < 2 or times[0] != 0
                or (np.diff(times) <= 0).any() or times[-1] > self.config.horizon_s + 1e-9
                or paths.ndim != 3 or paths.shape[1:] != (len(times), 2)):
            raise ValueError("Invalid trajectory/time axes")
        risk = self.query(paths, times)
        integral = ((risk[:, :-1] + risk[:, 1:]) * 0.5 * np.diff(times)).sum(axis=1)
        return {"risk_by_time": risk, "mean_risk": integral / times[-1],
                "integrated_risk_s": integral, "peak_risk": risk.max(axis=1),
                "current_overlap": self.current_overlap(paths[:, 0])}
