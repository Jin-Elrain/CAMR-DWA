"""Exact differential-drive rollout and conservative continuous frozen checks."""
import numpy as np
from RAP.geometry import footprint_clearance, wrap_angle

def rollout(state, controls, times):
    state = np.asarray(state, float)
    controls = np.asarray(controls, float).reshape(-1, 2)
    times = np.asarray(times, float)
    v, w = controls[:, 0, None], controls[:, 1, None]
    turn = w * times[None]
    distance = v * times[None] * np.sinc(turn / (2 * np.pi))
    midpoint = state[2] + turn / 2
    return np.stack((state[0] + distance * np.cos(midpoint),
                     state[1] + distance * np.sin(midpoint),
                     np.broadcast_to(wrap_angle(state[2] + turn), distance.shape)), axis=-1)

def frozen_clearances(state, controls, observation, config):
    count = int(np.ceil(config.horizon_s / config.execution_dt_s))
    times = np.linspace(0, config.horizon_s, count + 1)
    poses = rollout(state, controls, times)
    minimum = np.full(len(controls), np.inf)
    for n in range(len(observation.target_ids)):
        gap = footprint_clearance(poses[..., :2], observation.current_scene_xy[n],
                                  observation.current_yaw_rad[n], observation.agent_type[n],
                                  observation.target_size_wlh[n], config.robot_radius_m,
                                  config.pedestrian_radius_m)
        minimum = np.minimum(minimum, gap.min(axis=1))
    # Signed distance is 1-Lipschitz; every arc point is within v*dt/2
    # of an included endpoint. This bounds gaps between samples, even on turns.
    error = controls[:, 0] * (times[1] - times[0]) / 2
    minimum -= error
    x0, x1, y0, y1 = config.workspace
    wall_gap = np.minimum.reduce((poses[..., 0] - x0, x1 - poses[..., 0],
                                  poses[..., 1] - y0, y1 - poses[..., 1]))
    workspace = wall_gap.min(axis=1) - config.robot_radius_m - error
    return minimum, workspace
