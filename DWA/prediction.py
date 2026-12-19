"""Observed-history adapter to the versioned 3s/5s six-mode Transformer."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .controller import HISTORY_OFFSETS_S, Observations, ScenePrediction
from Trajectory.v2.contract import (observation_inputs, SELECTION_PATH, MODEL_VERSION,
                                    FRAME, FUTURE_OFFSETS_S, scene_predictions, FROZEN_MANIFEST, MANIFEST_ROOT)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HistoryBuffer:
    """Append accurate observations; snapshots require observed 2Hz query points."""
    def __init__(self, target_ids, agent_type, target_size_wlh):
        self.ids = np.array(target_ids, copy=True)
        self.kinds = np.array(agent_type, copy=True)
        self.sizes = np.array(target_size_wlh, copy=True)
        self.times, self.positions, self.yaws = [], [], []

    def append(self, time_s, positions_scene_xy, current_yaw_rad):
        positions = np.asarray(positions_scene_xy, float)
        yaw = np.asarray(current_yaw_rad, float)
        if (not np.isfinite(time_s) or (self.times and time_s <= self.times[-1])
                or positions.shape != (len(self.ids), 2) or not np.isfinite(positions).all()
                or yaw.shape != (len(self.ids),) or not np.isfinite(yaw).all()):
            raise ValueError("History requires increasing times and finite current [N,2] positions")
        self.times.append(float(time_s))
        self.positions.append(positions.copy())
        self.yaws.append(yaw.copy())

    def snapshot(self):
        if not self.times or self.times[0] > self.times[-1] - 3 + 1e-9:
            raise ValueError("Complete preceding 3s history is required")
        now = self.times[-1]
        stamps = np.asarray(self.times)
        points = np.asarray(self.positions)
        query = now + HISTORY_OFFSETS_S
        indices = [int(np.abs(stamps - t).argmin()) for t in query]
        if not np.allclose(stamps[indices], query, rtol=0, atol=1e-8):
            raise ValueError("Incomplete observed 2Hz history; missing points are not interpolated")
        history = np.moveaxis(points[indices], 0, 1)
        return Observations(now, self.ids, self.kinds, self.sizes, self.yaws[-1], history, HISTORY_OFFSETS_S)


def model_inputs(observation: Observations):
    """Shared target-frame six-feature nearest-8/50m preprocessing; history only."""
    return observation_inputs(observation.history_scene_xy, observation.current_scene_xy,
                              observation.current_yaw_rad, observation.agent_type,
                              observation.target_ids)


class Predictor:
    def __init__(self, selection_path=None, device="auto", cpu_threads=1, model_seed=None):
        import torch
        from Trajectory.v2.training import build_model
        from Trajectory.v2.frozen import frozen_run
        selection, folder, config, run, hashes = frozen_run(selection_path, model_seed)
        checkpoint_path = folder / "best.pt"
        checkpoint_hash = hashes["checkpoint_sha256"]
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use CPU or auto")
        if self.device.type == "cpu":
            torch.set_num_threads(cpu_threads)
        self.model = build_model(config).to(self.device)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        if checkpoint.get("schema_version") != 2 or checkpoint.get("config") != config:
            raise ValueError("Checkpoint configuration differs from its frozen run")
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.model.eval()
        self.metadata = {"selected_variant": selection["selected_variant"],
                         "selected_run_dir": str(folder.relative_to(PROJECT_ROOT)),
                         "checkpoint_sha256": checkpoint_hash, "device": str(self.device),
                         **hashes,
                         "cpu_threads": cpu_threads, "torch_version": str(torch.__version__),
                         "model_version": MODEL_VERSION, "coordinate_frame": FRAME, "history_steps": 7, "future_steps": 10}
        self.metadata["model_seed"] = run["seed"]

    def predict_many(self, observations, batch_size=128):
        """Precompute robot-independent snapshots from input-only observations."""
        import torch
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        elapsed = perf_counter()
        inputs = [model_inputs(obs) for obs in observations]
        counts = [len(obs.target_ids) for obs in observations]
        total = sum(counts)
        if total:
            combined = {key: np.concatenate([item[key] for item in inputs]) for key in inputs[0]}
            chunks = {key: [] for key in ("trajectories_xy", "mode_logits", "mode_probabilities")}
            for start in range(0, total, batch_size):
                tensors = {key: torch.as_tensor(value[start:start + batch_size], device=self.device)
                           for key, value in combined.items()}
                output = self.model.predict(tensors)
                for key in chunks:
                    chunks[key].append(output[key].cpu().numpy())
            merged = {key: np.concatenate(values) for key, values in chunks.items()}
        snapshots, start = [], 0
        for observation, count in zip(observations, counts):
            if count:
                raw = {key: value[start:start + count] for key, value in merged.items()}
                scene = scene_predictions(raw, observation.current_scene_xy, observation.current_yaw_rad, horizon_s=5.0)
            else:
                scene = dict(trajectories_scene_xy=np.empty((0, 6, 10, 2)),
                             mode_probabilities=np.empty((0, 6)), future_offsets_s=FUTURE_OFFSETS_S.copy())
            snapshots.append(ScenePrediction(observation.time_s, observation.target_ids,
                             scene["trajectories_scene_xy"], scene["mode_probabilities"], scene["future_offsets_s"]))
            start += count
        return snapshots, perf_counter() - elapsed

    def predict(self, observation):
        return self.predict_many([observation])[0][0]
