"""Seeded constant-velocity navigation scenarios and archived branch support."""
from dataclasses import asdict, dataclass
import json
import numpy as np
from .controller import Observations, HISTORY_OFFSETS_S

STRATA = ("crossing_vehicle", "crossing_pedestrian", "head_on_vehicle", "head_on_pedestrian",
          "multi_vehicle", "multi_pedestrian", "multi_mixed")

# Explicit opt-in branches approved by the user; legacy branches stay intact.
SMOOTH_TRANSITION_S = 2.0

def smooth_fraction(after):
    fraction = np.clip(np.asarray(after, float) / SMOOTH_TRANSITION_S, 0., 1.)
    return fraction * fraction * (3. - 2. * fraction)

def smooth_fraction_integral(after):
    after = np.asarray(after, float)
    fraction = np.clip(after / SMOOTH_TRANSITION_S, 0., 1.)
    return SMOOTH_TRANSITION_S * (fraction**3 - .5 * fraction**4) + np.maximum(after - SMOOTH_TRANSITION_S, 0.)

@dataclass(frozen=True)
class Target:
    target_id: str
    agent_type: int
    size_wlh: tuple
    position_at_zero: tuple
    velocity_xy: tuple
    branch_at_s: float = 3.0
    branch: str = "straight"

    def position(self, times):
        times = np.asarray(times, float)
        velocity = np.asarray(self.velocity_xy)
        point = np.asarray(self.position_at_zero) + times[..., None] * velocity
        after = np.maximum(times - self.branch_at_s, 0)
        if self.branch == "smooth_yield":
            point = point - (0.65 * smooth_fraction_integral(times - self.branch_at_s))[..., None] * velocity
        elif self.branch in ("smooth_left", "smooth_right"):
            normal = np.array([-velocity[1], velocity[0]]) / max(np.linalg.norm(velocity), 1e-12)
            sign = 1 if self.branch == "smooth_left" else -1
            distance = np.clip(.45 * (smooth_fraction_integral(times - self.branch_at_s) -
                                      smooth_fraction_integral(times - self.branch_at_s - 1.2 / .45)), 0., 1.2)
            point = point + (sign * distance)[..., None] * normal
        elif self.branch == "yield":
            point = point - (0.65 * after)[..., None] * velocity
        elif self.branch in ("left", "right"):
            normal = np.array([-velocity[1], velocity[0]]) / max(np.linalg.norm(velocity), 1e-12)
            sign = 1 if self.branch == "left" else -1
            point = point + (sign * np.minimum(1.2, 0.45 * after))[..., None] * normal
        elif self.branch == "stop_restart":
            point = point - np.minimum(after, 3.0)[..., None] * velocity
        elif self.branch != "straight":
            raise ValueError("Unknown target branch")
        return point

    def yaw(self, times):
        times = np.asarray(times, float)
        velocity = np.broadcast_to(np.asarray(self.velocity_xy, float), (*times.shape, 2)).copy()
        after = times - self.branch_at_s
        if self.branch == "smooth_yield":
            velocity *= (1. - .65 * smooth_fraction(after))[..., None]
        elif self.branch in ("smooth_left", "smooth_right"):
            normal = np.array([-self.velocity_xy[1], self.velocity_xy[0]]) / max(np.linalg.norm(self.velocity_xy), 1e-12)
            sign = 1 if self.branch == "smooth_left" else -1
            lateral = .45 * (smooth_fraction(after) - smooth_fraction(after - 1.2 / .45))
            velocity += (sign * lateral)[..., None] * normal
        elif self.branch == "yield":
            velocity *= np.where(after > 0, 0.35, 1)[..., None]
        elif self.branch in ("left", "right"):
            normal = np.array([-self.velocity_xy[1], self.velocity_xy[0]]) / max(np.linalg.norm(self.velocity_xy), 1e-12)
            sign = 1 if self.branch == "left" else -1
            velocity += (((after > 0) & (after < 1.2 / 0.45)) * sign * 0.45)[..., None] * normal
        # A stopped target retains its pre-stop orientation.
        return np.arctan2(velocity[..., 1], velocity[..., 0])

    def breakpoints(self):
        if self.branch == "straight":
            return []
        if self.branch == "smooth_yield":
            return [self.branch_at_s, self.branch_at_s + SMOOTH_TRANSITION_S]
        if self.branch in ("smooth_left", "smooth_right"):
            return [self.branch_at_s, self.branch_at_s + SMOOTH_TRANSITION_S,
                    self.branch_at_s + 1.2 / .45,
                    self.branch_at_s + 1.2 / .45 + SMOOTH_TRANSITION_S]
        return [self.branch_at_s, self.branch_at_s + 1.2 / 0.45,
                self.branch_at_s + 3.0]

@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    split: str
    stratum: str
    targets: tuple
    env_seed: int = 0
    start: tuple = (-6.0, 0.0, 0.0, 0.0, 0.0)
    goal: tuple = (6.0, 0.0)

    def positions(self, times):
        times = np.asarray(times)
        return np.stack([target.position(times) for target in self.targets], axis=-2) if self.targets else np.empty((*times.shape, 0, 2))

    def yaws(self, times):
        times = np.asarray(times)
        return np.stack([target.yaw(times) for target in self.targets], axis=-1) if self.targets else np.empty((*times.shape, 0))

    def observed_snapshots(self, config):
        ids = np.asarray([t.target_id for t in self.targets], dtype=str)
        kinds = np.asarray([t.agent_type for t in self.targets], dtype=np.int64)
        sizes = np.asarray([t.size_wlh for t in self.targets], float).reshape(-1, 3)
        return [Observations(float(time), ids, kinds, sizes, self.yaws(time),
                             np.moveaxis(self.positions(time + HISTORY_OFFSETS_S), 0, 1), HISTORY_OFFSETS_S)
                for time in np.arange(round(config.max_episode_s / config.control_dt_s) + 1) * config.control_dt_s]

def _target(index, kind, start, velocity, branch_at, branch, seed):
    rng = np.random.default_rng(seed)
    scale, phase, lateral = rng.uniform(0.85, 1.05), rng.uniform(-0.25, 0.25), rng.uniform(-0.12, 0.12)
    velocity = np.asarray(velocity, float)
    normal = np.array([-velocity[1], velocity[0]]) / np.linalg.norm(velocity)
    origin = np.asarray(start) + phase * velocity + lateral * normal
    size = (1.8, 4.5, 1.5) if kind == 0 else (0.6, 0.6, 1.7)
    return Target(f"target-{index}", kind, size, tuple(origin), tuple(velocity * scale), branch_at, branch)

def make_scenario(stratum, seed, split="test"):
    kind = 0 if stratum.endswith("vehicle") else 1
    if stratum.startswith("crossing"):
        targets = (_target(0, kind, (0, -5), (0, 1), 3.5, "straight", seed + 101),)
    elif stratum.startswith("head_on"):
        targets = (_target(0, kind, (5.5, 0), (-1, 0), 3.0, "straight", seed + 201),)
    elif stratum.startswith("multi"):
        kinds = [0, 0, 0] if stratum == "multi_vehicle" else [1, 1, 1] if stratum == "multi_pedestrian" else [1, 1, 0]
        starts, velocities, branch_times = [(-1.2, -5.2), (1.2, 5.2), (5.2, -1.8)], [(0, 1), (0, -1), (-1, 0.32)], [3.4, 3.0, 3.2]
        targets = tuple(_target(i, kinds[i], starts[i], velocities[i], branch_times[i],
                                "straight", seed + 301 + i) for i in range(3))
    else:
        raise ValueError("Unknown stratum")
    return Scenario(f"{stratum}_{split}_{seed}", split, stratum, targets, seed)

def scenarios(smoke=False):
    dev = [3000] if smoke else range(2000, 2020)
    test = [3001] if smoke else range(1000, 1050)
    return [make_scenario(s, seed, split) for split, seeds in (("development", dev), ("test", test))
            for s in STRATA for seed in seeds]

def manifest(cases, smoke=False):
    return {"protocol": "dwa_aligned_v3", "engineering_simulation_only": True, "smoke": smoke,
            "motion_model": "constant_velocity",
            "generation": "seeded artificial constant-velocity targets; no nuScenes-derived statistics",
            "instances": [asdict(case) for case in cases]}

def load_manifest(path):
    data = json.loads(path.read_text())
    return [Scenario(**{**row, "targets": tuple(Target(**t) for t in row["targets"])})
            for row in data["instances"]]
