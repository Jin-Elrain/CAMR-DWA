"""One-time evaluation of the *unchanged* paper models on the reserved official nuScenes val split.

Run with authorized local processed data and the ORIGINAL model checkpoints.
Never modifies training/selection manifests or checkpoints, exposes test labels to
a predictor, or writes per-window data. Outputs aggregate statistics and provenance.
"""
import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import Dataset
from Trajectory.v2.contract import INPUT_FIELDS, FRAME, SCHEMA_VERSION, NEIGHBOR_RADIUS_M, FUTURE_OFFSETS_S
from Trajectory.v2.training import build_model, cv_predict, predict_dataset, validate_config
from Trajectory.v2.metrics import evaluate
from RAP.density_metrics import DensityConfig, METRICS, evaluate_density, summarize
from RAP.evaluate_density import method_forecasts, LABELS, aggregate


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _sha_310(f)


def _sha_310(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def digest_ids(ids):
    return hashlib.sha256(("\n".join(ids.tolist()) + "\n").encode()).hexdigest()


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class OfficialHoldout(Dataset):
    """Independent evaluation-only dataset. Training split restrictions remain unchanged."""
    def __init__(self, directory, scenes, quality):
        fields = (*INPUT_FIELDS, "target_future_xy", "scene_name", "instance_token", "sample_token")
        chunks = {field: [] for field in fields}
        quality_rows = {r["scene"]: r for r in quality["scenes"]}
        require(set(quality_rows) == set(scenes) and len(quality_rows) == 150, "quality report scene mismatch")
        require({p.stem for p in directory.glob("*.npz")} == set(scenes), "holdout files differ from fixed scene list")
        digest_lines = []
        for name in sorted(scenes):
            path = directory / (name + ".npz")
            r = quality_rows[name]
            actual = sha(path)
            require(actual == r["npz_sha256"] and path.stat().st_size == r["npz_bytes"], f"processed file changed: {name}")
            with np.load(path, allow_pickle=False) as d:
                require(int(d["schema_version"]) == SCHEMA_VERSION and str(d["coordinate_frame"]) == FRAME
                        and float(d["neighbor_radius_m"]) == NEIGHBOR_RADIUS_M, f"schema changed: {name}")
                ids = np.char.add(np.char.add(d["instance_token"], "_"), d["sample_token"])
                require(digest_ids(ids) == r["sample_ids_sha256"] and len(ids) == r["samples"], f"sample identity changed: {name}")
                require(np.all(d["scene_name"] == name), f"incorrect scene membership: {name}")
                for field in fields:
                    chunks[field].append(d[field].copy())
            digest_lines.append(name + " " + actual)
        a = {field: np.ascontiguousarray(np.concatenate(chunks[field])) for field in fields}
        self.inputs = {field: a[field] for field in INPUT_FIELDS}
        self.future = a["target_future_xy"]
        ids = np.char.add(np.char.add(a["instance_token"], "_"), a["sample_token"])
        self.scene_name = a["scene_name"]
        n = len(ids)
        shapes = {"target_history_xy": (n, 7, 2), "neighbor_history_xy": (n, 8, 7, 2),
                  "target_history_features": (n, 7, 6), "neighbor_history_features": (n, 8, 7, 6),
                  "neighbor_mask": (n, 8), "agent_type": (n,), "neighbor_type": (n, 8)}
        for k, shape in shapes.items():
            require(self.inputs[k].shape == shape and np.isfinite(self.inputs[k]).all(), "invalid holdout input " + k)
        require(n == quality["sample_count"] == 31064 and len(set(ids.tolist())) == n, "holdout count/identity mismatch")
        require(self.future.shape == (n, 10, 2) and np.isfinite(self.future).all(), "invalid labels")
        require(np.isin(self.inputs["agent_type"], (0, 1)).all() and len(np.unique(self.inputs["agent_type"])) == 2, "invalid classes")
        require(np.allclose(self.inputs["target_history_xy"][:, -1], 0, rtol=0, atol=1e-5), "invalid local origin")
        self.sample_ids_sha256 = digest_ids(ids)
        self.processed_files_digest = hashlib.sha256(("\n".join(digest_lines) + "\n").encode()).hexdigest()

    def __len__(self):
        return len(self.future)

    def __getitem__(self, i):
        # The inference DataLoader ignores its second item; even here return a dummy
        # rather than future labels. Ground truth is read only by metric functions.
        return {k: torch.as_tensor(v[i]) for k, v in self.inputs.items()}, 0


def preflight(args):
    inventory = {r["path"]: r for r in read(ROOT / "SOURCE_INVENTORY.json")}
    archived = args.author_root.resolve()

    def verified(name, parent=archived):
        path = parent / name
        require(name in inventory, "file not in original inventory: " + name)
        require(path.is_file() and sha(path) == inventory[name]["sha256"], "original inventory mismatch: " + name)
        return path

    dev_name = "Trajectory/data/manifests/development.json"
    hold_name = "Trajectory/data/manifests/official_val_holdout.json"
    pre_name = "Trajectory/data/manifests/v2/preprocessing_config.json"
    dev, hold, pre = map(verified, (dev_name, hold_name, pre_name))
    m = read(dev)
    train, internal, official = map(set, (m["development_train"], m["internal_val"], read(hold)["official_val"]))
    require(tuple(map(len, (train, internal, official))) == (560, 140, 150)
            and not (train & internal or train & official or internal & official), "split overlap or count mismatch")
    quality_path = args.quality_report.resolve()
    quality = read(quality_path)
    require(quality["status"] == "complete" and quality["config"] == read(pre), "quality/preprocessing config mismatch")
    require(quality["config"]["holdout_manifest_sha256"] == sha(hold)
            and quality["config"]["frozen_manifest_sha256"] == sha(dev), "preprocessing provenance mismatch")
    for name, digest in quality["source_sha256"].items():
        require((ROOT / name).is_file() and sha(ROOT / name) == digest, "preprocessing source mismatch: " + name)
    runs = []
    for name in sorted(inventory):
        if "/runs/" not in name or not name.endswith("/run.json"):
            continue
        folder = str(Path(name).parent)
        info = read(verified(name))
        config = validate_config(read(verified(folder + "/config.json")))
        require(info["status"] == "complete" and not info["smoke"] and info["train_split"] == "development_train"
                and info["validation_split"] == "internal_val" and info["seed"] == config["seed"]
                and info["model"] == config["model"], "not a fixed paper run: " + folder)
        require(info["data_manifest_sha256"] == sha(dev) and info["preprocessing_config_sha256"] == sha(pre), "run split mismatch")
        for src, digest in info["source_sha256"].items():
            # The development-search entry point is not part of the curated runtime.
            # For exact original-model provenance, obtain that original source from the
            # authorized original snapshot. Never waive the original hash check.
            source = archived / src if src == "Trajectory/v2/experiment.py" else ROOT / src
            require(source.is_file() and sha(source) == digest, "original model source missing or changed: " + src)
        cp = None if config["model"] == "CV" else verified(folder + "/best.pt")
        require(cp is None or sha(cp) == info["checkpoint_sha256"], "checkpoint mismatch: " + folder)
        runs.append((folder, config, cp))
    require(Counter(c["model"] for _, c, _ in runs) == {"CV": 1, "GRU": 1, "LSTM": 1, "transformer_single": 3, "transformer_multi": 3}, "paper model population changed")
    for model in ("transformer_single", "transformer_multi"):
        require({c["seed"] for _, c, _ in runs if c["model"] == model} == {20260801, 20260802, 20260803}, "paper seeds changed")
    ds = OfficialHoldout(args.data_root.resolve() / "official_val_holdout", official, quality["splits"]["official_val_holdout"])
    params_path = ROOT / "RAP/configs/density_v1.json"
    verified(str(params_path.relative_to(ROOT)), ROOT)
    protocol = {"protocol": "official_val_holdout_fixed_models_v1",
                "scenes": 150, "windows": len(ds), "vehicle_windows": int((ds.inputs["agent_type"] == 0).sum()),
                "pedestrian_windows": int((ds.inputs["agent_type"] == 1).sum()),
                "scene_disjoint": True, "development_manifest_sha256": sha(dev),
                "official_validation_manifest_sha256": sha(hold), "preprocessing_config_sha256": sha(pre),
                "quality_report_sha256": sha(quality_path), "sample_ids_sha256": ds.sample_ids_sha256,
                "processed_files_digest": ds.processed_files_digest,
                "runs": [{"run": f, "model": c["model"], "seed": c["seed"], "config_sha256": sha(archived / f / "config.json"),
                          "checkpoint_sha256": sha(p) if p else None} for f, c, p in runs],
                "device": args.device, "torch": str(torch.__version__), "numpy": np.__version__,
                "threads": args.threads, "density_config_sha256": sha(params_path),
                "eval_script_sha256": sha(Path(__file__)),
                "prediction_aggregation": "per-seed equal vehicle/pedestrian macro, then mean across original model seeds",
                "density_aggregation": "overall sample/time aggregation, then mean across original model seeds",
                "no_training_no_selection_no_tuning": True}
    return ds, runs, protocol


PRED = {"top1_ade_m": "top1_ade_m", "top1_fde_m": "top1_fde_m", "MR@1": "top1_endpoint_miss_rate_2",
        "minADE@6": "minade_6_m", "minFDE@6": "minfde_6_m", "MR@6": "endpoint_miss_rate_2_6"}


def table4(rows):
    out = []
    for model in ("CV", "GRU", "LSTM", "transformer_single", "transformer_multi"):
        group = [r["metrics"]["macro"] for r in rows if r["model"] == model]
        if not group:
            continue
        row = {"model": model, "K": 6 if model == "transformer_multi" else 1, "seeds": len(group)}
        for col, key in PRED.items():
            vals = [r[key] for r in group]
            applicable = row["K"] == 6 or col not in ("minADE@6", "minFDE@6", "MR@6")
            row[col] = statistics.mean(vals) if applicable else None
            row[col + "_sd"] = statistics.stdev(vals) if applicable and len(vals) > 1 else None
        out.append(row)
    return out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--author-root", type=Path, required=True, help="Authorized private original frozen model directory")
    p.add_argument("--data-root", type=Path, required=True, help="Locally materialized processed/v2")
    p.add_argument("--quality-report", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--density", action="store_true", help="Also evaluate the unchanged Table 5 density metric protocol")
    args = p.parse_args()
    require(args.threads > 0, "invalid thread count")
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    ds, runs, protocol = preflight(args)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    protocol["evaluate_density"] = args.density
    write_json(directory / "protocol.json", protocol)
    print(f"Verified original holdout: {len(ds)} windows, {protocol['scenes']} scenes, all nine runs. Device: {args.device}", flush=True)
    rows, density_rows, baseline_scores, density_outputs = [], [], {}, []
    config_density = DensityConfig(**read(ROOT / "RAP/configs/density_v1.json"))
    device = torch.device(args.device)
    for folder, cfg, cp in runs:
        start = time.perf_counter()
        model, seed = cfg["model"], cfg["seed"]
        print(f"START {model}/{seed}", flush=True)
        if cp is None:
            output = cv_predict(ds.inputs["target_history_xy"])
        else:
            checkpoint = torch.load(cp, map_location=device, weights_only=True)
            require(checkpoint["config"] == cfg and checkpoint["schema_version"] == SCHEMA_VERSION, "checkpoint config mismatch")
            network = build_model(cfg).to(device)
            network.load_state_dict(checkpoint["model_state"], strict=True)
            output = predict_dataset(network, ds, device, cfg["batch_size"])
            del network, checkpoint
        rows.append({"model": model, "seed": seed, "metrics": evaluate(output, ds.future, ds.inputs["target_history_xy"], ds.inputs["agent_type"])})
        write_json(directory / "progress_prediction.json", {"completed_runs": len(rows), "total_runs": len(runs), "per_seed": rows})
        print(f"DONE {model}/{seed}: {time.perf_counter()-start:.1f}s", flush=True)
        if args.density and model == "transformer_multi":
            # Retain only in RAM until Table 5 is evaluated; never publish predictions.
            density_outputs.append((seed, output))
        del output
    result = {"status": "complete", "protocol": protocol, "per_seed": rows, "aggregate": table4(rows)}
    write_json(directory / "official_val_prediction.json", result)
    write_csv(directory / "table4_official_val.csv", result["aggregate"])
    print("All prediction metrics complete; Table 4 written.", flush=True)
    if args.density:
        for seed, output in density_outputs:
            for method, (paths, weights) in method_forecasts(output, ds.inputs["target_history_xy"], len(ds)).items():
                print(f"DENSITY {method}/{seed}", flush=True)
                scores = baseline_scores.get(method)
                if scores is None:
                    scores = evaluate_density(paths, weights, ds.future, FUTURE_OFFSETS_S, config_density,
                                              progress=lambda n, total: print(f"  {n}/{total}", flush=True))
                    if method in ("current", "cv"):
                        baseline_scores[method] = scores
                types = ds.inputs["agent_type"]
                grouped = {g: summarize(scores, config_density, mask) for g, mask in (("overall", None), ("vehicle", types == 0), ("pedestrian", types == 1))}
                for group, vals in grouped.items():
                    density_rows.append({"model_seed": seed, "group": group, "method": LABELS[method], **vals})
                macro = {k: None if any(grouped[g][k] is None for g in ("vehicle", "pedestrian")) else float(np.mean([grouped[g][k] for g in ("vehicle", "pedestrian")])) for k in METRICS}
                density_rows.append({"model_seed": seed, "group": "macro_vehicle_pedestrian", "method": LABELS[method], **macro})
                write_json(directory / "progress_density.json", {"per_seed": density_rows})
        d = aggregate(density_rows)
        write_json(directory / "official_val_density.json", {"status": "complete", "protocol": protocol, "per_seed": density_rows, "aggregate": d})
        write_csv(directory / "table5_official_val.csv", [r for r in d if r["group"] == "overall"])
    print("Official holdout evaluation complete.", flush=True)


if __name__ == "__main__":
    main()
