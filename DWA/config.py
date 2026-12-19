"""Shared planner settings for the paper runtime."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

METHODS = ("original", "current", "top1", "multimodal")
MODEL_SEEDS = (20260801, 20260802, 20260803)

@dataclass(frozen=True)
class NavigationPolicy:
    """Selected paper navigation policy; explicit overrides remain supported."""
    safety_check: str = "execution_braking"
    margin_recovery: bool = True
    normalized_scores: bool = True
    guide_enabled: bool = False
    guide_update_s: float = 0.5
    guide_stall_window_s: float = 2.0
    guide_stall_progress_m: float = 0.15
    guide_neighbor_m: float = 4.0
    guide_line_clearance_m: float = 0.5
    guide_goal_disable_m: float = 0.6
    guide_extra_margin_m: float = 0.2
    guide_switch_penalty_m: float = 0.5
    guide_reached_m: float = 0.4
    guide_clear_release_s: float = 0.5
    guide_segment_spacing_m: float = 0.02
    full_rollout_workspace: bool = True
    final_goal_progress: bool = False
    prediction_risk_guide: bool = False

    def __post_init__(self):
        if self.safety_check not in ("frozen_rollout", "execution_braking"):
            raise ValueError("Unknown safety check")
        for name, value in asdict(self).items():
            if name in ("margin_recovery", "normalized_scores", "guide_enabled",
                        "full_rollout_workspace", "final_goal_progress", "prediction_risk_guide"):
                if not isinstance(value, bool): raise ValueError(f"{name} must be boolean")
            elif name != "safety_check" and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")

    def to_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class DWAConfig:
    robot_radius_m: float = 0.3
    pedestrian_radius_m: float = 0.3
    max_speed_m_s: float = 1.0
    max_yaw_rate_rad_s: float = 1.2
    linear_acceleration_m_s2: float = 0.5
    angular_acceleration_rad_s2: float = 2.4
    control_dt_s: float = 0.1
    rollout_dt_s: float = 0.1
    execution_dt_s: float = 0.02
    horizon_s: float = 3.0
    safety_margin_m: float = 0.20
    goal_tolerance_m: float = 0.3
    max_episode_s: float = 40.0
    goal_scale_m: float = 14.0
    exposure_sigma_m: float = 0.5
    speed_samples: int = 11
    yaw_samples: int = 21
    workspace: tuple = (-7.0, 7.0, -7.0, 7.0)

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == "workspace":
                bounds = np.asarray(value, float)
                if bounds.shape != (4,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
                    raise ValueError("Invalid workspace")
            elif isinstance(value, bool) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("speed_samples", "yaw_samples"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 2:
                raise ValueError("Sample counts must be integers >=2")
        for duration, step in ((self.horizon_s, self.rollout_dt_s),
                               (self.control_dt_s, self.execution_dt_s),
                               (self.max_episode_s, self.control_dt_s)):
            if not np.isclose(duration / step, round(duration / step)):
                raise ValueError("Durations must divide their time steps")
        if self.control_dt_s > self.horizon_s:
            raise ValueError("Control duration exceeds horizon")

    def to_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class CostWeights:
    goal: float = 0.7
    heading: float = 0.0
    speed: float = 0.3
    risk: float = 8.0

    def __post_init__(self):
        values = np.asarray(list(asdict(self).values()))
        if not np.isfinite(values).all() or (values < 0).any() or self.goal <= 0:
            raise ValueError("Invalid weights")

    def to_dict(self):
        return asdict(self)

def load_config(path=None):
    """Load the final selected common controller/weight configuration."""
    path = Path(path or Path(__file__).resolve().parents[1] / "configs/paper_navigation.json")
    data = json.loads(path.read_text())
    return DWAConfig(**data["controller"]), CostWeights(**data["weights"])
