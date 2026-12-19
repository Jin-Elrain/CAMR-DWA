"""Current-occupancy checks of a candidate's execution and bounded stopping path.

Targets never move in this check. Actual moving-target collision is evaluated by
the simulator, not predicted here. Every interval has a Lipschitz error bound.
"""
from dataclasses import dataclass
import numpy as np
from RAP.geometry import footprint_clearance
from .geometry import rollout

@dataclass
class SafetyResult:
    feasible: np.ndarray
    target_lower_bounds: np.ndarray
    workspace_lower_bounds: np.ndarray
    recovery_gain: np.ndarray
    recovering: bool
    close_indices: np.ndarray
    current_gaps: np.ndarray
    rejection_counts: dict
    rollout_workspace_clearances: np.ndarray | None = None


def rollout_workspace_clearances(state, controls, config):
    """Exact minima against rectangle edges on constant-control circular arcs.

    Include both endpoints and every x/y derivative zero, rather than testing
    only a finite grid. The sinc rollout remains stable for almost-straight arcs.
    """
    controls = np.asarray(controls, float).reshape(-1, 2)
    yaw = float(np.arctan2(np.sin(state[2]), np.cos(state[2])))
    omega = controls[:, 1]
    horizon = config.horizon_s
    low = np.minimum(yaw, yaw + omega * horizon)
    periods = int(np.ceil(np.max(np.abs(omega), initial=0) * horizon / (2*np.pi))) + 2
    phases = np.arange(4) * np.pi / 2
    first = np.ceil((low[:, None] - phases[None]) / (2*np.pi))
    angles = phases[None, :, None] + 2*np.pi*(first[:, :, None] + np.arange(periods)[None, None])
    divisor = np.where(omega != 0, omega, 1)
    roots = (angles - yaw) / divisor[:, None, None]
    roots = np.where((omega[:, None, None] != 0) & (roots >= 0) & (roots <= horizon), roots, 0)
    times = np.concatenate((np.zeros((len(controls), 1)), np.full((len(controls), 1), horizon),
                            roots.reshape(len(controls), -1)), axis=1)
    origins = np.broadcast_to(np.asarray(state, float), (len(controls), 5)).copy()
    origins[:, 2] = yaw
    turn = omega[:, None] * times
    length = controls[:, 0, None] * times * np.sinc(turn/(2*np.pi))
    x = origins[:, 0, None] + length*np.cos(yaw + turn/2)
    y = origins[:, 1, None] + length*np.sin(yaw + turn/2)
    x0, x1, y0, y1 = config.workspace
    return np.minimum.reduce((x-x0, x1-x, y-y0, y1-y)).min(axis=1) - config.robot_radius_m

def stopping_paths(state, controls, config):
    """Exact constant-control segments, then speed/yaw decrements every 0.1s."""
    controls = np.asarray(controls, float).copy()
    states = np.broadcast_to(np.asarray(state, float), (len(controls), 5)).copy()
    samples = max(1, int(np.ceil(config.control_dt_s / min(config.execution_dt_s, .02))))
    local = np.linspace(0, config.control_dt_s, samples + 1)
    paths, errors = [], []
    while True:
        poses = rollout_batch(states, controls, local)
        paths.append(poses if not paths else poses[:, 1:])
        errors.append(np.broadcast_to(controls[:, 0, None] * np.diff(local)[None] / 2,
                                     (len(controls), samples)).copy())
        states[:, :3] = poses[:, -1]
        states[:, 3:] = controls
        controls[:, 0] = np.maximum(0, controls[:, 0] - config.linear_acceleration_m_s2 * config.control_dt_s)
        controls[:, 1] = np.sign(controls[:, 1]) * np.maximum(0, np.abs(controls[:, 1]) - config.angular_acceleration_rad_s2 * config.control_dt_s)
        if not np.any(np.abs(controls) > 1e-12): break
    return np.concatenate(paths, axis=1), np.concatenate(errors, axis=1)

def rollout_batch(states, controls, times):
    # Same analytic arc formula as rollout, with a separate origin per candidate.
    v,w = controls[:,0,None], controls[:,1,None]
    turn = w * times[None]
    distance = v * times[None] * np.sinc(turn/(2*np.pi))
    midpoint = states[:,2,None] + turn/2
    angle = states[:,2,None] + turn
    return np.stack((states[:,0,None]+distance*np.cos(midpoint),
                     states[:,1,None]+distance*np.sin(midpoint),
                     np.arctan2(np.sin(angle),np.cos(angle))), axis=-1)

def current_gaps(state, observation, config):
    return np.array([float(footprint_clearance(np.asarray(state)[:2], centre, yaw, kind, size,
                      config.robot_radius_m, config.pedestrian_radius_m))
                    for centre,yaw,kind,size in zip(observation.current_scene_xy,
                      observation.current_yaw_rad,observation.agent_type,observation.target_size_wlh)])

def candidate_safety(state, controls, observation, config, policy):
    controls = np.asarray(controls)
    initial = current_gaps(state, observation, config)
    close = np.flatnonzero((initial > 1e-9) & (initial < config.safety_margin_m))
    recovering = bool(policy.margin_recovery and len(close))
    if policy.safety_check == "execution_braking":
        poses, errors = stopping_paths(state, controls, config)
    else:
        times = np.linspace(0, config.horizon_s, int(np.ceil(config.horizon_s/min(config.execution_dt_s,.02)))+1)
        poses = rollout(state, controls, times)
        errors = controls[:,0,None] * np.diff(times)[None]/2
    bounds, endpoints = [], []
    for centre,yaw,kind,size in zip(observation.current_scene_xy,observation.current_yaw_rad,
                                  observation.agent_type,observation.target_size_wlh):
        gaps = footprint_clearance(poses[...,:2],centre,yaw,kind,size,
                                   config.robot_radius_m,config.pedestrian_radius_m)
        bounds.append((np.minimum(gaps[:,:-1],gaps[:,1:])-errors).min(axis=1))
        endpoints.append(gaps[:,-1])
    lower = np.array(bounds).T if bounds else np.empty((len(controls),0))
    ending = np.array(endpoints).T if endpoints else lower.copy()
    thresholds = np.full(len(initial), config.safety_margin_m)
    if recovering: thresholds[close] = 1e-9
    violations = lower < thresholds[None]
    x0,x1,y0,y1 = config.workspace
    walls = np.minimum.reduce((poses[...,0]-x0,x1-poses[...,0],poses[...,1]-y0,y1-poses[...,1]))-config.robot_radius_m
    wall_lower = (np.minimum(walls[:,:-1],walls[:,1:])-errors).min(axis=1)
    feasible = ~violations.any(axis=1) & (wall_lower >= 0)
    full_wall = None
    if policy.full_rollout_workspace:
        full_wall = rollout_workspace_clearances(state, controls, config)
        feasible &= full_wall > 1e-9
    gain = (ending[:,close]-initial[close]).min(axis=1) if recovering else np.zeros(len(controls))
    rejected = {"target":int(violations.any(axis=1).sum()),"workspace":int((wall_lower<0).sum()),
          "physical_overlap":int((lower<=0).any(axis=1).sum()),
          "margin":int(((lower>=0)&violations).any(axis=1).sum())}
    if full_wall is not None:
        rejected["full_rollout_workspace"] = int((full_wall <= 1e-9).sum())
        rejected["workspace"] = int(((wall_lower < 0) | (full_wall <= 1e-9)).sum())
    return SafetyResult(feasible,lower,wall_lower,gain,recovering,close,initial,rejected,full_wall)
