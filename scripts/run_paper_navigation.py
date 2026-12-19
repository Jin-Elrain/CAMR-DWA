"""Independent navigation using exclusively the paper's final common configuration.

Load reader-trained six-mode checkpoints (or authorized original checkpoints)
without changing the original frozen-model archive. New outputs are independent
runs and cannot be represented as the original Table 6.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from DWA.config import DWAConfig, CostWeights, NavigationPolicy
from DWA.controller import ScenePrediction
from DWA.scenarios import STRATA, make_scenario
from DWA.prediction import model_inputs
from DWA.navigation_metrics import evaluate_episode
from DWA.simulator import run_episode
from RAP.risk_field import RiskConfig
from Trajectory.v2.training import build_model, validate_config
from Trajectory.v2.contract import scene_predictions


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for x in iter(lambda: f.read(1024 * 1024), b""):
            h.update(x)
    return h.hexdigest()


def load_predictor(path, device):
    saved = torch.load(path, weights_only=True, map_location=device)
    cfg = validate_config(saved["config"])
    if cfg["model"] != "transformer_multi" or cfg["variant_id"] != "V2_W384_L1_M10" or (
            cfg["width"], cfg["heads"], cfg["temporal_layers"], cfg["agent_layers"],
            cfg["probability_loss_weight"]) != (384, 8, 1, 1, .1):
        raise ValueError("Select a checkpoint retrained using the final paper multimodal configuration")
    net = build_model(cfg).to(device)
    net.load_state_dict(saved["model_state"], strict=True)
    net.eval()
    return net, cfg


@torch.inference_mode()
def forecast(net, observations, device):
    inputs = [model_inputs(o) for o in observations]
    counts = [len(o.target_ids) for o in observations]
    batches = {k: np.concatenate([a[k] for a in inputs]) for k in inputs[0]}
    chunks = defaultdict(list)
    for offset in range(0, sum(counts), 128):
        result = net({k: torch.as_tensor(v[offset:offset+128], device=device) for k, v in batches.items()})
        for k, v in result.items():
            chunks[k].append(v.cpu().numpy())
    all_predictions = {k: np.concatenate(v) for k, v in chunks.items()}
    start = 0
    out = []
    for observation, count in zip(observations, counts):
        raw = {k: v[start:start+count] for k, v in all_predictions.items()}
        scene = scene_predictions(raw, observation.current_scene_xy, observation.current_yaw_rad, horizon_s=5.)
        out.append(ScenePrediction(observation.time_s, observation.target_ids, scene["trajectories_scene_xy"],
                                   scene["mode_probabilities"], scene["future_offsets_s"]))
        start += count
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, nargs="+", required=True, help="Original or independently trained six-mode checkpoint(s)")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="One fixed synthetic scenario; diagnostic only")
    args = p.parse_args()
    if args.threads <= 0 or args.device == "cuda" and not torch.cuda.is_available():
        p.error("Invalid threads or unavailable CUDA")
    cfg_path = ROOT / "configs/paper_navigation.json"
    spec = json.loads(cfg_path.read_text())
    config = DWAConfig(**spec["controller"])
    policy = NavigationPolicy(**spec["policy"])
    weights = CostWeights(**spec["weights"])
    risk = RiskConfig(**spec["risk"])
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    models = []
    for f in args.checkpoint:
        net, cfg = load_predictor(f, device)
        models.append((net, cfg["seed"], sha(f)))
    if len({s for _, s, _ in models}) != len(models):
        raise ValueError("Provide at most one checkpoint per seed")
    if not args.smoke and {s for _, s, _ in models} != set(spec["model_seeds"]):
        raise ValueError("Full comparison requires all three paper seeds. Use --smoke with one checkpoint.")
    if args.smoke and len(models) != 1:
        raise ValueError("Smoke mode uses one checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {"scope": "NEW independent synthetic navigation, not original archived Table 6",
                "smoke": args.smoke, "paper_configuration_sha256": sha(cfg_path),
                "configuration": spec, "checkpoints": [{"seed": s, "sha256": h} for _, s, h in models],
                "device": args.device, "torch": str(torch.__version__), "numpy": np.__version__}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    records = []
    conditions = ("straight",) if args.smoke else spec["conditions"]
    seeds = [spec["environment_seeds"][0]] if args.smoke else spec["environment_seeds"]
    strata = (STRATA[0],) if args.smoke else STRATA
    for condition in conditions:
        for seed in seeds:
            for stratum in strata:
                base = make_scenario(stratum, seed, "confirmation")
                branch = "straight" if condition == "straight" else "smooth_" + condition
                case = replace(base, targets=tuple(replace(t, branch=branch) for t in base.targets))
                observations = case.observed_snapshots(config)
                def episode(method, model_seed, predictions):
                    r = run_episode(case, method, config, weights, observations, predictions,
                                    keep_steps=True, risk_config=risk, policy=policy)
                    raw = dict(r["metrics"], model_seed=model_seed)
                    checked = evaluate_episode(case, config, r["steps"], r["times"], r["states"], raw)
                    row = dict(raw, **checked, condition=condition)
                    records.append(row)
                    with (args.output / "episodes.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, allow_nan=False) + "\n")
                    print(condition, case.scenario_id, method, model_seed, row["status"], flush=True)
                for method in ("original", "current"):
                    episode(method, None, None)
                for net, model_seed, _ in models:
                    predictions = forecast(net, observations, device)
                    for method in ("top1", "multimodal"):
                        episode(method, model_seed, predictions)
    metrics = ("success", "target_collision", "workspace_collision", "timeout", "completion_time_penalty_s",
               "risk_exposure_risk_s", "minimum_distance_m")
    summary = []
    for method in ("original", "current", "top1", "multimodal"):
        rows = [r for r in records if r["method"] == method]
        summary.append({"method": method, "episodes": len(rows),
                        **{name: float(np.mean([r[name] for r in rows])) for name in metrics}})
    (args.output / "summary.json").write_text(json.dumps({"status": "complete", "protocol": protocol, "summary": summary}, indent=2) + "\n")
    print("Independent synthetic navigation complete.", flush=True)


if __name__ == "__main__":
    main()
