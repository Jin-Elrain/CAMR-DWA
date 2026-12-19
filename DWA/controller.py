"""Standard DWA with common current-footprint constraints and four cost terms."""
from dataclasses import dataclass, field as dataclass_field
from time import perf_counter
import numpy as np
from RAP.risk_field import RiskConfig, RiskField
from .config import DWAConfig, CostWeights, METHODS, NavigationPolicy
from .geometry import frozen_clearances, rollout, wrap_angle
from .safety import candidate_safety, rollout_workspace_clearances
from .guidance import LocalGuide

from Trajectory.v2.contract import HISTORY_OFFSETS_S

def readonly(value, dtype=None):
    value = np.array(value, dtype=dtype, copy=True)
    value.setflags(write=False)
    return value

@dataclass(frozen=True)
class Observations:
    time_s: float
    target_ids: np.ndarray
    agent_type: np.ndarray
    target_size_wlh: np.ndarray
    current_yaw_rad: np.ndarray
    history_scene_xy: np.ndarray
    history_offsets_s: np.ndarray

    def __post_init__(self):
        ids, kinds = np.asarray(self.target_ids), np.asarray(self.agent_type)
        n = len(ids)
        size, yaw = np.asarray(self.target_size_wlh), np.asarray(self.current_yaw_rad)
        history, offsets = np.asarray(self.history_scene_xy), np.asarray(self.history_offsets_s)
        if (ids.shape != (n,) or ids.dtype.kind not in "US" or len(set(ids.tolist())) != n
                or any(not str(x).strip() for x in ids)
                or kinds.shape != (n,) or kinds.dtype.kind not in "iu"
                or not np.isin(kinds, [0, 1]).all()
                or size.shape != (n, 3) or not np.isfinite(size).all() or (size <= 0).any()
                or yaw.shape != (n,) or not np.isfinite(yaw).all()
                or history.shape != (n, 7, 2) or not np.isfinite(history).all()
                or not np.array_equal(offsets, HISTORY_OFFSETS_S) or not np.isfinite(self.time_s)):
            raise ValueError("Require finite current footprints and complete 3s/2Hz observed history")
        for name, value in (("target_ids", ids), ("agent_type", kinds), ("target_size_wlh", size),
                            ("current_yaw_rad", yaw), ("history_scene_xy", history), ("history_offsets_s", offsets)):
            object.__setattr__(self, name, readonly(value))

    @property
    def current_scene_xy(self):
        return self.history_scene_xy[:, -1]

    def risk_arguments(self, radius):
        return dict(current_scene_xy=self.current_scene_xy, target_ids=self.target_ids,
                    agent_type=self.agent_type, target_size_wlh=self.target_size_wlh,
                    current_yaw_rad=self.current_yaw_rad, robot_radius_m=radius)

@dataclass(frozen=True)
class ScenePrediction:
    observation_time_s: float
    target_ids: np.ndarray
    trajectories_scene_xy: np.ndarray
    mode_probabilities: np.ndarray
    future_offsets_s: np.ndarray

    def __post_init__(self):
        ids = np.asarray(self.target_ids)
        n = len(ids)
        paths, p, times = (np.asarray(self.trajectories_scene_xy),
                           np.asarray(self.mode_probabilities), np.asarray(self.future_offsets_s))
        if (ids.shape != (n,) or ids.dtype.kind not in "US" or len(set(ids.tolist())) != n
                or any(not str(x).strip() for x in ids) or not np.isfinite(self.observation_time_s)
                or times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or times[0] <= 0 or (np.diff(times) <= 0).any()
                or paths.shape != (n, 6, len(times), 2) or not np.isfinite(paths).all()
                or p.shape != (n, 6) or not np.isfinite(p).all()
                or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)):
            raise ValueError("Malformed six-mode prediction")
        for name, value in (("target_ids", ids), ("trajectories_scene_xy", paths),
                            ("mode_probabilities", p), ("future_offsets_s", times)):
            object.__setattr__(self, name, readonly(value))

    def risk_input(self):
        return {name: getattr(self, name) for name in
                ("trajectories_scene_xy", "mode_probabilities", "future_offsets_s")}

@dataclass
class ControlResult:
    command: np.ndarray
    trajectory_scene_xyt: np.ndarray
    offsets_s: np.ndarray
    costs: dict
    feasible_count: int
    candidate_count: int
    status: str
    timings_s: dict
    candidate_controls: np.ndarray
    feasible_mask: np.ndarray
    selected_candidate_index: int | None
    candidate_costs: dict
    navigation_diagnostics: dict = dataclass_field(default_factory=dict)

class Controller:
    def __init__(self, method="original", config=None, weights=None, risk_config=None, policy=None):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method}")
        self.method, self.config, self.weights = method, config or DWAConfig(), weights or CostWeights()
        self.policy = policy if policy is not None else NavigationPolicy()
        self.guide = LocalGuide(self.config,self.policy)
        self.risk_config = risk_config or RiskConfig(horizon_s=self.config.horizon_s,
                                                   pedestrian_radius_m=self.config.pedestrian_radius_m)
        if self.risk_config.horizon_s != self.config.horizon_s or self.risk_config.pedestrian_radius_m != self.config.pedestrian_radius_m:
            raise ValueError("Planner and risk geometry/time must agree")
        self.offsets_s = np.linspace(0, self.config.horizon_s,
                                    round(self.config.horizon_s / self.config.rollout_dt_s) + 1)

    def reset(self):
        self.guide.reset()

    def validate_state(self, state):
        state = np.asarray(state, float)
        c = self.config
        if (state.shape != (5,) or not np.isfinite(state).all()
                or not 0 <= state[3] <= c.max_speed_m_s + 1e-12
                or abs(state[4]) > c.max_yaw_rate_rad_s + 1e-12):
            raise ValueError("State must be finite [x,y,yaw,v,omega] within limits")
        return state

    def brake(self, state):
        c = self.config
        return np.array([max(0, state[3] - c.linear_acceleration_m_s2 * c.control_dt_s),
                         np.sign(state[4]) * max(0, abs(state[4]) -
                                                c.angular_acceleration_rad_s2 * c.control_dt_s)])

    def candidates(self, state):
        state = self.validate_state(state)
        c = self.config
        v = np.linspace(max(0, state[3] - c.linear_acceleration_m_s2 * c.control_dt_s),
                        min(c.max_speed_m_s, state[3] + c.linear_acceleration_m_s2 * c.control_dt_s), c.speed_samples)
        w = np.linspace(max(-c.max_yaw_rate_rad_s, state[4] - c.angular_acceleration_rad_s2 * c.control_dt_s),
                        min(c.max_yaw_rate_rad_s, state[4] + c.angular_acceleration_rad_s2 * c.control_dt_s), c.yaw_samples)
        vv, ww = np.meshgrid(v, w, indexing="ij")
        return np.stack((vv.ravel(), ww.ravel()), axis=1)

    def _risk_field(self, observation, prediction):
        args = observation.risk_arguments(self.config.robot_radius_m)
        if self.method == "original":
            return None
        if self.method == "current":
            return RiskField.from_current_observations(**args, config=self.risk_config,
                                                       generated_at_s=observation.time_s)
        if (not isinstance(prediction, ScenePrediction)
                or abs(prediction.observation_time_s - observation.time_s) > 1e-9
                or not np.array_equal(prediction.target_ids, observation.target_ids)):
            raise ValueError("Prediction must match the current observation and ordered IDs")
        return RiskField(prediction.risk_input(), **args, config=self.risk_config,
                         method=self.method, generated_at_s=prediction.observation_time_s,
                         query_time_s=observation.time_s)

    def _terms(self, state, goal, controls, paths, field, score_mask, heading_goal=None):
        risk = np.zeros(len(paths))
        peak = np.zeros(len(paths))
        if field and score_mask.any():
            scored = field.score_trajectories(paths[score_mask, :, :2], self.offsets_s)
            risk[score_mask], peak[score_mask] = scored["integrated_risk_s"], scored["peak_risk"]
        end = paths[:, -1]
        heading_goal = goal if heading_goal is None else heading_goal
        desired = np.arctan2(heading_goal[1] - end[:, 1], heading_goal[0] - end[:, 0])
        distance = np.linalg.norm(end[:, :2] - goal, axis=1)
        goal_term = (1-(np.linalg.norm(state[:2]-goal)-distance)/(self.config.horizon_s*self.config.max_speed_m_s)
                     if self.policy.normalized_scores else distance/self.config.goal_scale_m)
        terms = {"goal": goal_term,
                 "heading": np.abs(wrap_angle(desired - end[:, 2])) / np.pi,
                 "speed": 1 - controls[:, 0] / self.config.max_speed_m_s,
                 "risk": risk/self.config.horizon_s if self.policy.normalized_scores else risk}
        return terms, peak

    def plan(self, state, goal_scene_xy, observation, prediction=None):
        started = perf_counter()
        state, goal = self.validate_state(state), np.asarray(goal_scene_xy, float)
        if goal.shape != (2,) or not np.isfinite(goal).all() or not isinstance(observation, Observations):
            raise ValueError("Require finite [2] goal and Observations")
        field = self._risk_field(observation, prediction)
        guide_field = field if self.method in ("top1", "multimodal") and self.policy.prediction_risk_guide else None
        scoring_goal,guide_info = (self.guide.update(state,goal,observation,guide_field,self.weights) if self.policy.guide_enabled
                                  else (goal,{"active":False,"side":None,"subgoal_scene_xy":goal.tolist(),
                                              "trigger_count":0,"switch_count":0,"failure_count":0,"stalled":False}))
        built = perf_counter()
        controls = self.candidates(state)
        paths = rollout(state, controls, self.offsets_s)
        generated = perf_counter()
        safety = candidate_safety(state,controls,observation,self.config,self.policy)
        feasible = safety.feasible
        gaps = safety.target_lower_bounds.min(axis=1) if len(observation.target_ids) else np.full(len(controls),np.inf)
        checked = perf_counter()
        progress_goal = goal if self.policy.final_goal_progress else scoring_goal
        terms, peak = self._terms(state, progress_goal, controls, paths, field, feasible,scoring_goal)
        total = sum(getattr(self.weights, key) * term for key, term in terms.items())
        scored = perf_counter()
        fallback_scoring_s = 0.0
        if feasible.any():
            eligible = feasible.copy()
            if safety.recovering:
                best_gain = np.max(safety.recovery_gain[feasible])
                eligible &= safety.recovery_gain >= best_gain-1e-9
            index = int(np.argmin(np.where(eligible, total, np.inf)))
            command, chosen_path, status = controls[index].copy(), paths[index].copy(), "ok"
            costs = {key: float(value[index]) for key, value in terms.items()}
            costs.update(total=float(total[index]), peak_risk=float(peak[index]),
                         mean_risk=float(terms["risk"][index] if self.policy.normalized_scores else terms["risk"][index]/self.config.horizon_s),
                         integrated_risk_s=float(terms["risk"][index]*self.config.horizon_s if self.policy.normalized_scores else terms["risk"][index]),
                         current_clearance_lower_bound_m=float(gaps[index]) if np.isfinite(gaps[index]) else None)
        else:
            index, command, status = None, self.brake(state), "braking_no_feasible"
            chosen_path = rollout(state, [command], self.offsets_s)[0]
            fallback_started = perf_counter()
            fallback, fallback_peak = self._terms(state, progress_goal, command[None], chosen_path[None], field, np.array([True]),scoring_goal)
            fallback_scoring_s = perf_counter() - fallback_started
            costs = {key: float(value[0]) for key, value in fallback.items()}
            costs.update(total=sum(getattr(self.weights, key) * value for key, value in costs.items()),
                         peak_risk=float(fallback_peak[0]), mean_risk=float(fallback["risk"][0] if self.policy.normalized_scores else fallback["risk"][0]/self.config.horizon_s),
                         integrated_risk_s=float(fallback["risk"][0]*self.config.horizon_s if self.policy.normalized_scores else fallback["risk"][0]),
                         current_clearance_lower_bound_m=None)
        finished = perf_counter()
        enhanced_info = {}
        if self.policy.full_rollout_workspace or self.policy.final_goal_progress or self.policy.prediction_risk_guide:
            full_wall = safety.rollout_workspace_clearances
            enhanced_info = dict(final_goal_scene_xy=goal.tolist(),progress_goal_scene_xy=progress_goal.tolist(),
                heading_goal_scene_xy=scoring_goal.tolist(),
                final_goal_progress_m=float(np.linalg.norm(state[:2]-goal)-np.linalg.norm(chosen_path[-1,:2]-goal)),
                guide_heading_cost=float(costs["heading"]),
                selected_rollout_workspace_clearance_m=float(rollout_workspace_clearances(state,command[None],self.config)[0]),
                candidate_rollout_workspace_clearances_m=full_wall.tolist() if full_wall is not None else None)
        timings = dict(field_build=built-started, candidates=generated-built, geometry=checked-generated,
                       risk_score=scored-checked+fallback_scoring_s,
                       selection=finished-scored-fallback_scoring_s, controller_total=finished-started)
        return ControlResult(command, chosen_path, self.offsets_s.copy(), costs,
                             int(feasible.sum()), len(controls), status, timings, controls,
                             feasible, index, {**terms, "total": total},
                             {**enhanced_info,"policy":self.policy.to_dict(),"guide":guide_info,"recovering":safety.recovering,
                              "close_target_ids":observation.target_ids[safety.close_indices].tolist(),
                              "within_margin":bool(np.any(safety.current_gaps<self.config.safety_margin_m)),
                              "rejection_counts":safety.rejection_counts,
                              "selected_recovery_gain_m":float(safety.recovery_gain[index]) if index is not None and safety.recovering else None,
                              "weighted_costs":{key:float(getattr(self.weights,key)*costs[key]) for key in ("goal","heading","speed","risk")}})
