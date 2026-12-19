"""Truth-only four-metric evaluation of saved actions; never called by planning.

Target clearance is separate from workspace clearance. The pre-existing combined
clearance and terminal collision definition remain available and unchanged.
"""
from statistics import NormalDist
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize_scalar
from .config import METHODS
from .geometry import rollout
from .simulator import interval_trace, workspace_clearance


def interval_metrics(state, command, scenario, time_s, duration_s, config):
    """Use the executed simulator's time grid and target minimum refinement."""
    if not np.isfinite(state).all() or not np.isfinite(command).all() or not np.isfinite(time_s):
        raise ValueError("Nonfinite executed input")
    if not np.isfinite(duration_s) or duration_s < 0 or duration_s > config.control_dt_s + 1e-9:
        raise ValueError("Invalid executed interval")
    if not np.isfinite(config.exposure_sigma_m) or config.exposure_sigma_m <= 0:
        raise ValueError("Invalid exposure bandwidth")
    # Infinite walls isolate the target minimum without changing target geometry,
    # breakpoints, sampling or continuous local-minimum refinement.
    # This evaluation-only view is not a DWA controller configuration.
    target_config = SimpleNamespace(workspace=(-np.inf, np.inf, -np.inf, np.inf),
                                    execution_dt_s=config.execution_dt_s,
                                    robot_radius_m=config.robot_radius_m,
                                    pedestrian_radius_m=config.pedestrian_radius_m)
    target_gap, _, times, gaps = interval_trace(
        state, command, scenario, time_s, duration_s, target_config)
    positions = rollout(state, [command], times)[0, :, :2]
    walls = workspace_clearance(positions, config)
    wall_gap = float(walls.min())
    minima = np.flatnonzero((walls[1:-1] <= walls[:-2]) & (walls[1:-1] <= walls[2:]) &
                           ((walls[1:-1] < walls[:-2]) | (walls[1:-1] < walls[2:]))) + 1
    for index in minima:
        lo, hi = times[index-1], times[index+1]
        if hi - lo > 1e-10:
            result = minimize_scalar(lambda offset: float(workspace_clearance(
                rollout(state, [command], [offset])[0, 0, :2], config)),
                bounds=(lo, hi), method="bounded", options={"xatol": 1e-11})
            wall_gap = min(wall_gap, float(result.fun))
    risk = (1 - np.prod(1 - np.exp(-.5 * (np.maximum(gaps, 0) / config.exposure_sigma_m)**2), axis=1)
            if gaps.shape[1] else np.zeros(len(times)))
    exposure = float(np.sum((risk[:-1] + risk[1:]) * np.diff(times) / 2))
    return dict(minimum_distance_m=float(target_gap) if np.isfinite(target_gap) else None,
                minimum_workspace_distance_m=wall_gap,
                minimum_combined_distance_m=min(float(target_gap), wall_gap),
                risk_exposure_risk_s=exposure)


def evaluate_episode(scenario, config, steps, times, states, saved):
    """Recompute distances/exposure and verify recorded outcomes and motion."""
    times, states = np.asarray(times, float), np.asarray(states, float)
    if times.shape != (len(steps)+1,) or states.shape != (len(steps)+1, 5):
        raise ValueError("Incomplete executed trajectory")
    if not np.isfinite(times).all() or not np.isfinite(states).all():
        raise ValueError("Nonfinite trajectory")
    if times[0] != 0 or not np.allclose(states[0], scenario.start, rtol=0, atol=1e-9):
        raise ValueError("Initial state mismatch")
    values = interval_metrics(states[0], [0, 0], scenario, 0, 0, config)
    exposure, maximum_gap_error = 0., 0.
    for index, step in enumerate(steps):
        state, command = np.asarray(step['state'], float), np.asarray(step['command'], float)
        duration = float(step['executed_duration_s'])
        if state.shape != (5,) or command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Invalid saved action")
        if (not np.allclose(state, states[index], rtol=0, atol=1e-9)
                or abs(float(step['time_s'])-times[index]) > 1e-9
                or abs(times[index+1]-times[index]-duration) > 1e-9):
            raise ValueError("Executed state/time mismatch")
        predicted = np.r_[rollout(state, [command], [duration])[0, 0], command]
        if not np.allclose(predicted, states[index+1], rtol=0, atol=1e-9):
            raise ValueError("Executed motion mismatch")
        # Query truth at the executed control timestamp. Equivalent-looking
        # float sums can fall on opposite sides of a scripted yaw event.
        current = interval_metrics(state, command, scenario, float(step['time_s']), duration, config)
        error = abs(current['minimum_combined_distance_m'] - step['true_interval_min_gap_m'])
        maximum_gap_error = max(maximum_gap_error, error)
        if error > 1e-9:
            raise ValueError("Recorded interval clearance mismatch")
        for key in ('minimum_distance_m', 'minimum_workspace_distance_m', 'minimum_combined_distance_m'):
            if current[key] is not None:
                values[key] = min(values[key], current[key])
        exposure += current['risk_exposure_risk_s']
    elapsed = float(times[-1])
    if abs(elapsed - saved['elapsed_sim_s']) > 1e-9 or elapsed > config.max_episode_s + 1e-9:
        raise ValueError("Episode duration mismatch")
    if (abs(values['minimum_combined_distance_m']-saved['min_true_gap_m']) > 1e-9
            or abs(exposure-saved['risk_exposure_risk_s']) > 1e-9):
        raise ValueError("Episode metric mismatch")
    collision = values['minimum_combined_distance_m'] <= 1e-9
    success = not collision and np.linalg.norm(states[-1, :2]-scenario.goal) <= config.goal_tolerance_m
    timeout = not collision and not success
    if (collision, success, timeout) != (saved['collision'], saved['success'], saved['timeout']):
        raise ValueError("Terminal outcome inconsistent with truth")
    if timeout and abs(elapsed-config.max_episode_s) > 1e-9:
        raise ValueError("Premature timeout")
    terminal = interval_metrics(states[-1], [0,0], scenario, elapsed, 0, config)
    sources = []
    if collision:
        if terminal['minimum_workspace_distance_m'] <= 1e-8:
            sources.append('workspace')
        if terminal['minimum_distance_m'] is not None and terminal['minimum_distance_m'] <= 1e-8:
            sources.append('target')
    if sorted(sources) != sorted(saved.get('collision_sources', [])):
        raise ValueError("Collision source inconsistent with truth")
    return {**{key:saved[key] for key in ('scenario_id','stratum','method','model_seed','status','split')},
            **values, 'collision':bool(collision), 'success':bool(success), 'timeout':bool(timeout),
            'target_collision': 'target' in sources,
            'workspace_collision': 'workspace' in sources,
            'elapsed_sim_s':elapsed, 'risk_exposure_risk_s':exposure,
            'risk_exposure_time_mean':exposure/elapsed if elapsed > 0 else None,
            'max_interval_gap_error_m':maximum_gap_error}


def _mean(values):
    selected = [float(value) for value in values if value is not None]
    return float(np.mean(selected)) if selected else None


def _wilson(count, total):
    if not total:
        return None, None
    z = NormalDist().inv_cdf(.975)
    p, denom = count/total, 1+z*z/total
    centre = (p+z*z/(2*total))/denom
    half = z*np.sqrt((p*(1-p)+z*z/(4*total))/total)/denom
    return float(centre-half), float(centre+half)


METRICS = {'collision_rate':'collision', 'success_rate':'success',
           'target_collision_rate':'target_collision', 'workspace_collision_rate':'workspace_collision',
           'minimum_distance_mean_m':'minimum_distance_m',
           'minimum_workspace_distance_mean_m':'minimum_workspace_distance_m',
           'minimum_combined_distance_mean_m':'minimum_combined_distance_m',
           'risk_exposure_mean_risk_s':'risk_exposure_risk_s',
           'risk_exposure_time_mean':'risk_exposure_time_mean'}


def summarize_metrics(rows, bootstrap_samples=2000):
    """All episodes are primary. Resample scenarios, never duplicated baselines.

    Prediction-method main estimates average seeds equally. The successful-only
    supplemental table is a pooled descriptive subset, with counts made explicit.
    """
    if not rows or bootstrap_samples < 1:
        raise ValueError("Nonempty metrics and positive bootstrap count required")
    if len({(r['scenario_id'],r['method'],r['model_seed']) for r in rows}) != len(rows):
        raise ValueError("Duplicate episode")
    result = []
    for method in METHODS:
        selected = [r for r in rows if r['method'] == method]
        for stratum in ['ALL'] + sorted({r['stratum'] for r in selected}):
            group = [r for r in selected if stratum == 'ALL' or r['stratum'] == stratum]
            if not group:
                continue
            seeds = sorted({r['model_seed'] for r in group}, key=lambda s: -1 if s is None else s)
            populations = [set(r['scenario_id'] for r in group if r['model_seed']==s) for s in seeds]
            if any(ids != populations[0] for ids in populations):
                raise ValueError("Unbalanced scenario coverage across seeds")
            for seed in ['seed_mean'] + seeds:
                subset = group if seed == 'seed_mean' else [r for r in group if r['model_seed']==seed]
                for population in ('all', 'successful_only'):
                    use = subset if population == 'all' else [r for r in subset if r['success']]
                    summary = dict(method=method, stratum=stratum, model_seed=seed,
                                   population=population, episodes=len(use),
                                   scenarios=len({r['scenario_id'] for r in use}),
                                   collisions=sum(r['collision'] for r in use), successes=sum(r['success'] for r in use),
                                   aggregation='equal_seed_mean' if seed == 'seed_mean' and population == 'all'
                                   else 'episode_mean',
                                   undefined_target_distances=sum(r['minimum_distance_m'] is None for r in use))
                    ids = sorted({r['scenario_id'] for r in use})
                    rng = np.random.default_rng(42)
                    indexes = rng.integers(0,len(ids),(bootstrap_samples,len(ids))) if ids else None
                    for name, field in METRICS.items():
                        summary[name] = _mean([r[field] for r in use])
                        # Cluster seeds by scenario before confidence intervals.
                        cluster = np.array([_mean([r[field] for r in use if r['scenario_id']==i])
                                            for i in ids], dtype=float)
                        valid = np.isfinite(cluster)
                        if valid.all() and len(cluster):
                            counts = np.array([sum(r['scenario_id']==i for r in use) for i in ids])
                            boot = (cluster[indexes]*counts[indexes]).sum(axis=1)/counts[indexes].sum(axis=1)
                            low, high = (float(v) for v in np.quantile(boot,[.025,.975]))
                        else:
                            low = high = None
                        if field in ('collision','success') and seed != 'seed_mean':
                            low, high = _wilson(sum(r[field] for r in use),len(use))
                        summary[name+'_ci95_low'], summary[name+'_ci95_high'] = low, high
                    result.append(summary)
    return result
