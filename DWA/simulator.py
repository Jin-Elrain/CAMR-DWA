"""Closed-loop physics and truth-only evaluation after action selection."""
from time import perf_counter
from collections import deque, Counter
import numpy as np
from scipy.optimize import minimize_scalar, brentq
from RAP.geometry import footprint_clearance
from .controller import Controller
from .geometry import rollout

def workspace_clearance(points, config):
    points = np.asarray(points)
    x0, x1, y0, y1 = config.workspace
    return np.minimum.reduce((points[..., 0] - x0, x1 - points[..., 0],
                              points[..., 1] - y0, y1 - points[..., 1])) - config.robot_radius_m

def interval_trace(state, command, scenario, time_s, duration_s, config, refine=True):
    times = np.linspace(0, duration_s, max(1, int(np.ceil(duration_s / config.execution_dt_s))) + 1)
    breaks = [b - time_s for target in scenario.targets for b in target.breakpoints()
              if time_s < b < time_s + duration_s]
    times = np.unique(np.r_[times, breaks,
                            [max(0, x - 1e-9) for x in breaks], [min(duration_s, x + 1e-9) for x in breaks]])
    positions = rollout(state, [command], times)[0, :, :2]
    all_gaps = []
    best, best_time = np.inf, 0.0
    def gap_at(target, offset):
        point = rollout(state, [command], [offset])[0, 0, :2]
        return float(footprint_clearance(point, target.position(time_s + offset), target.yaw(time_s + offset),
                                       target.agent_type, target.size_wlh, config.robot_radius_m,
                                       config.pedestrian_radius_m))
    for target in scenario.targets:
        gaps = footprint_clearance(positions, target.position(time_s + times), target.yaw(time_s + times),
                                   target.agent_type, target.size_wlh, config.robot_radius_m,
                                   config.pedestrian_radius_m)
        index = int(gaps.argmin())
        candidates = [(float(gaps[index]), float(times[index]))]
        if refine:
            minima = np.flatnonzero((gaps[1:-1] <= gaps[:-2]) & (gaps[1:-1] <= gaps[2:])) + 1
            for i in minima:
                lo, hi = times[i-1], times[i+1]
                if hi - lo > 1e-10:
                    result = minimize_scalar(lambda t: gap_at(target, t), bounds=(lo, hi), method="bounded",
                                             options={"xatol": 1e-11})
                    candidates.append((float(result.fun), float(result.x)))
        value, at = min(candidates)
        if value < best:
            best, best_time = value, at
        all_gaps.append(gaps)
    walls = workspace_clearance(positions, config)
    i = int(walls.argmin())
    wall_candidates = [(float(walls[i]), float(times[i]))]
    if refine:
        minima = np.flatnonzero((walls[1:-1] <= walls[:-2]) & (walls[1:-1] <= walls[2:]) &
                               ((walls[1:-1] < walls[:-2]) | (walls[1:-1] < walls[2:]))) + 1
        for i in minima:
            if times[i+1] - times[i-1] > 1e-10:
                result = minimize_scalar(lambda t: float(workspace_clearance(
                    rollout(state, [command], [t])[0, 0, :2], config)),
                    bounds=(times[i-1], times[i+1]), method="bounded", options={"xatol": 1e-11})
                wall_candidates.append((float(result.fun), float(result.x)))
    wall_gap, wall_at = min(wall_candidates)
    if wall_gap < best:
        best, best_time = wall_gap, wall_at
    gaps = np.stack(all_gaps, axis=1) if all_gaps else np.empty((len(times), 0))
    return best, best_time, times, gaps

def true_swept_gap(state, command, scenario, time_s, duration_s, config):
    gap, at, _, _ = interval_trace(state, command, scenario, time_s, duration_s, config)
    return gap, at

def run_episode(scenario, method, config, weights, observations, predictions=None,
                keep_steps=True, risk_config=None, policy=None):
    controller = Controller(method, config, weights, risk_config, policy=policy)
    count = round(config.max_episode_s / config.control_dt_s) + 1
    if len(observations) != count or method in ("top1", "multimodal") and (predictions is None or len(predictions) != count):
        raise ValueError("Complete observations/predictions required")
    started = perf_counter()
    state = np.asarray(scenario.start, float)
    states, times, steps, no_feasible = [state.copy()], [0.0], [], 0
    minimum, _ = true_swept_gap(state, [0, 0], scenario, 0, 0, config)
    exposure, path_length = 0.0, 0.0
    status = "collision" if minimum <= 1e-9 else "success" if np.linalg.norm(state[:2] - scenario.goal) <= config.goal_tolerance_m else "timeout"
    stage_times, prediction_errors, coverage_errors = {}, [], []
    stopped_s = recovery_s = margin_s = stall_s = max_stall_s = 0.0
    no_solution_reasons = Counter()
    rejection_counts = Counter()
    progress_history = deque()
    guide_info = {}
    if status == "timeout":
        for tick in range(count-1):
            t = tick * config.control_dt_s
            obs = observations[tick]
            if abs(obs.time_s - t) > 1e-9:
                raise ValueError("Observation timestamp mismatch")
            pred = predictions[tick] if method in ("top1", "multimodal") else None
            result = controller.plan(state, scenario.goal, obs, pred)
            navigation = getattr(result,"navigation_diagnostics",{})
            guide_info = navigation.get("guide",{})
            simulation_started = perf_counter()
            gap, at, trace_times, gaps = interval_trace(state, result.command, scenario, t, config.control_dt_s, config)
            duration = config.control_dt_s
            if gap <= 1e-9:
                def contact(offset):
                    point = rollout(state, [result.command], [offset])[0, 0, :2]
                    target_gap = min((float(footprint_clearance(point, target.position(t + offset), target.yaw(t + offset),
                                     target.agent_type, target.size_wlh, config.robot_radius_m,
                                     config.pedestrian_radius_m)) for target in scenario.targets), default=np.inf)
                    return min(target_gap, float(workspace_clearance(point, config)))
                if contact(0) <= 1e-9:
                    duration = 0.0
                elif at > 0:
                    grid = np.unique(np.r_[trace_times[trace_times < at], at])
                    for left, right in zip(grid[:-1], grid[1:]):
                        if contact(right) <= 1e-9:
                            duration = brentq(contact, left, right, xtol=1e-11) if contact(right) <= 0 else right
                            break
                gap, _, trace_times, gaps = interval_trace(state, result.command, scenario, t, duration, config)
            if gaps.shape[1]:
                true_risk = 1 - np.prod(1 - np.exp(-0.5 * (np.maximum(gaps, 0) / config.exposure_sigma_m) ** 2), axis=1)
                exposure += float(np.sum((true_risk[:-1] + true_risk[1:]) * np.diff(trace_times) / 2))
            minimum = min(minimum, gap)
            pose = rollout(state, [result.command], [duration])[0, 0]
            next_state = np.r_[pose, result.command]
            path_length += result.command[0] * duration
            no_feasible += result.status != "ok"
            if result.command[0]<.01: stopped_s+=duration
            if navigation.get("recovering",False): recovery_s+=duration
            if navigation.get("within_margin",False): margin_s+=duration
            rejection_counts.update(navigation.get("rejection_counts",{}))
            if result.feasible_count==0:
                rejected=navigation.get("rejection_counts",{})
                reason="target_and_workspace" if rejected.get("target",0) and rejected.get("workspace",0) else "target" if rejected.get("target",0) else "workspace" if rejected.get("workspace",0) else "unknown"
                no_solution_reasons[reason]+=1
            distance=float(np.linalg.norm(state[:2]-scenario.goal))
            progress_history.append((t,distance))
            while len(progress_history)>1 and progress_history[1][0]<=t-2+1e-9: progress_history.popleft()
            stalled=t-progress_history[0][0]>=2-1e-9 and progress_history[0][1]-distance<.15
            stall_s=stall_s+duration if stalled else 0.0
            max_stall_s=max(max_stall_s,stall_s)
            for key, value in {**result.timings_s, "simulation": perf_counter()-simulation_started}.items():
                stage_times.setdefault(key, []).append(value)
            if pred is not None:
                mask = pred.future_offsets_s <= config.horizon_s + 1e-9
                truth = np.moveaxis(scenario.positions(t + pred.future_offsets_s[mask]), 0, 1)
                errors = np.linalg.norm(pred.trajectories_scene_xy[:, :, mask] - truth[:, None], axis=-1).mean(axis=-1)
                prediction_errors.extend(errors[np.arange(len(errors)), pred.mode_probabilities.argmax(axis=1)].tolist())
                coverage_errors.extend(errors.min(axis=1).tolist())
            if keep_steps:
                steps.append({"time_s": t, "state": state.tolist(), "command": result.command.tolist(),
                              "status": result.status, "feasible_count": result.feasible_count,
                              "candidate_count": result.candidate_count, "selected_candidate_index": result.selected_candidate_index,
                              "costs": result.costs, "timings_s": result.timings_s,
                              "executed_duration_s": float(duration),
                              "true_interval_min_gap_m": float(gap) if np.isfinite(gap) else None,
                              "selected_trajectory": result.trajectory_scene_xyt.tolist(),
                              "navigation":navigation,"stalled":bool(stalled)})
            state = next_state
            states.append(state.copy())
            times.append(t + duration)
            if gap <= 1e-9:
                status = "collision"
                break
            if np.linalg.norm(state[:2] - scenario.goal) <= config.goal_tolerance_m:
                status = "success"
                break
    array = np.asarray(states)
    collision_sources = []
    if status == "collision":
        if float(workspace_clearance(state[:2], config)) <= 1e-8:
            collision_sources.append("workspace")
        if any(float(footprint_clearance(state[:2], target.position(times[-1]), target.yaw(times[-1]),
                   target.agent_type, target.size_wlh, config.robot_radius_m, config.pedestrian_radius_m)) <= 1e-8
               for target in scenario.targets):
            collision_sources.append("target")
    metrics = {"scenario_id": scenario.scenario_id, "split": scenario.split, "stratum": scenario.stratum,
               "env_seed": scenario.env_seed, "method": method, "status": status,
               "collision": status == "collision", "success": status == "success", "timeout": status == "timeout",
               "collision_sources": collision_sources,
               "elapsed_sim_s": float(times[-1]), "arrival_time_s": float(times[-1]) if status == "success" else None,
               "path_length_m": float(path_length), "min_true_gap_m": float(minimum) if np.isfinite(minimum) else None,
               "risk_exposure_risk_s": float(exposure), "no_feasible_steps": int(no_feasible),
               "stopped_steps": int(np.count_nonzero(array[1:, 3] < 0.01)),
               "stopped_time_s":float(stopped_s),
               "stopped_ratio":float(stopped_s/times[-1]) if times[-1]>0 else 0.0,
               "max_continuous_stall_s":float(max_stall_s),"recovery_time_s":float(recovery_s),
               "within_margin_time_s":float(margin_s),"no_solution_reasons":dict(no_solution_reasons),
               "candidate_rejection_counts":dict(rejection_counts),
               "guide_trigger_count":guide_info.get("trigger_count",0),
               "guide_switch_count":guide_info.get("switch_count",0),
               "guide_failure_count":guide_info.get("failure_count",0),
               "completion_time_penalty_s":float(times[-1]) if status=="success" else float(config.max_episode_s),
               "total_abs_turn_rad": float(np.abs(np.diff(np.unwrap(array[:, 2]))).sum()),
               "prediction_top1_ade_m": float(np.mean(prediction_errors)) if prediction_errors else None,
               "prediction_minade_m": float(np.mean(coverage_errors)) if coverage_errors else None,
               "timings": {key: {"mean_ms": float(np.mean(v)*1000), "p95_ms": float(np.percentile(v,95)*1000)}
                           for key, v in stage_times.items()}, "wall_time_s": perf_counter()-started}
    return {"metrics": metrics, "steps": steps, "times": np.asarray(times), "states": array}

def summarize(rows):
    if not rows:
        raise ValueError("Empty episode set")
    arrival = [row["arrival_time_s"] for row in rows if row["success"]]
    gaps = [row["min_true_gap_m"] for row in rows if row["min_true_gap_m"] is not None]
    result = {"episodes": len(rows), "collisions": sum(row["collision"] for row in rows),
            "workspace_collisions": sum("workspace" in row.get("collision_sources",[]) for row in rows),
            "target_collisions": sum("target" in row.get("collision_sources",[]) for row in rows),
            "successes": sum(row["success"] for row in rows), "timeouts": sum(row["timeout"] for row in rows),
            "collision_rate": float(np.mean([row["collision"] for row in rows])),
            "success_rate": float(np.mean([row["success"] for row in rows])),
            "mean_duration_s": float(np.mean([row["elapsed_sim_s"] for row in rows])),
            "mean_success_arrival_s": float(np.mean(arrival)) if arrival else None,
            "mean_path_length_m": float(np.mean([row["path_length_m"] for row in rows])),
            "minimum_distance_mean_m": float(np.mean(gaps)) if gaps else None,
            "risk_exposure_mean_risk_s": float(np.mean([row["risk_exposure_risk_s"] for row in rows])),
            "no_feasible_steps": sum(row["no_feasible_steps"] for row in rows),
            "stopped_steps_mean": float(np.mean([row["stopped_steps"] for row in rows])),
            "total_abs_turn_mean_rad": float(np.mean([row["total_abs_turn_rad"] for row in rows]))}
    for key in ("completion_time_penalty_s","stopped_ratio","stopped_time_s","max_continuous_stall_s",
                "recovery_time_s","within_margin_time_s","guide_trigger_count","guide_switch_count","guide_failure_count"):
        if all(key in row for row in rows): result[key+"_mean"]=float(np.mean([row[key] for row in rows]))
    for stage in sorted({stage for row in rows for stage in row["timings"]}):
        available = [row["timings"][stage] for row in rows if stage in row["timings"]]
        result[f"{stage}_mean_ms"] = float(np.mean([v["mean_ms"] for v in available]))
        result[f"{stage}_mean_episode_p95_ms"] = float(np.mean([v["p95_ms"] for v in available]))
    return result

def safety_rank(summary):
    return summary["collision_rate"], -summary["success_rate"], summary["mean_duration_s"]
