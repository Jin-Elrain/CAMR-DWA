"""Signed robot-to-footprint clearance shared by online risk and DWA."""
import numpy as np

def footprint_clearance(points, centres, yaws, agent_type, size_wlh,
                        robot_radius_m, pedestrian_radius_m=0.3):
    delta = np.asarray(points, float) - np.asarray(centres, float)
    if agent_type == 1:
        return np.linalg.norm(delta, axis=-1) - pedestrian_radius_m - robot_radius_m
    if agent_type != 0:
        raise ValueError("Unknown footprint type")
    yaw = np.asarray(yaws, float)
    cosine, sine = np.cos(yaw), np.sin(yaw)
    local_x = cosine * delta[..., 0] + sine * delta[..., 1]
    local_y = -sine * delta[..., 0] + cosine * delta[..., 1]
    qx = np.abs(local_x) - float(size_wlh[1]) / 2
    qy = np.abs(local_y) - float(size_wlh[0]) / 2
    return (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
            + np.minimum(np.maximum(qx, qy), 0) - robot_radius_m)

def wrap_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))
