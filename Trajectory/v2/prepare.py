"""Build v2 samples from existing Project1 metadata, preserving frozen scene lists."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from nuscenes.nuscenes import NuScenes
from Trajectory.data.prepare_v1 import (RAW_ROOT, CORE_TYPES, REQUIRED_MINI_TRAIN, STEP_US,
                                     TOLERANCE_US, category_lookup, load_scene, finite_annotation)
from Trajectory.common.artifacts import sha256, source_hashes, write_json
from .contract import (HISTORY, FUTURE, MAX_NEIGHBORS, NEIGHBOR_RADIUS_M, SCHEMA_VERSION, FRAME, PROCESSED_ROOT,
                       MANIFEST_ROOT, REPORT_ROOT, FROZEN_MANIFEST, DATA_ROOT,
                       observation_inputs, scene_to_agent, FEATURE_SCALES)


def annotation_yaw(annotation):
    q = np.asarray(annotation.get("rotation", []), np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid current annotation orientation")
    w, x, y, z = q / np.linalg.norm(q)
    return float(np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))


def history_for(view, index, instance):
    if index < HISTORY - 1 or not all(view.valid_step[index-HISTORY+2:index+1]):
        return None
    annotations = [view.annotations[j].get(instance) for j in range(index-HISTORY+1, index+1)]
    if any(a is None or not finite_annotation(a) for a in annotations):
        return None
    return np.asarray([a["translation"][:2] for a in annotations], np.float64)


def target_reason(view, index, instance):
    if index < HISTORY-1 or index+FUTURE >= len(view.samples):
        return "scene_boundary"
    annotations = [view.annotations[j].get(instance) for j in range(index-HISTORY+1, index+FUTURE+1)]
    if any(a is None for a in annotations):
        return "target_gap"
    if not all(view.valid_step[index-HISTORY+2:index+FUTURE+1]):
        return "timestamp_gap"
    if any(not finite_annotation(a) for a in annotations):
        return "invalid_numeric"
    try:
        annotation_yaw(view.annotations[index][instance])
    except ValueError:
        return "invalid_current_yaw"
    return None


def materialize_scene(view, categories, output):
    fields, counts, by_category = defaultdict(list), Counter(), defaultdict(Counter)
    for index, current in enumerate(view.annotations):
        valid_targets = []
        for instance in sorted(current):
            reason = target_reason(view, index, instance)
            by_category[categories[instance]]["candidate"] += 1
            by_category[categories[instance]][reason or "kept"] += 1
            if reason is None:
                valid_targets.append(instance)
        if not valid_targets:
            continue
        ids = sorted(current)
        histories = [history_for(view, index, instance) for instance in ids]
        complete = np.array([h is not None for h in histories], bool)
        history = np.asarray([h if h is not None else np.full((HISTORY, 2), np.nan) for h in histories])
        origins = np.asarray([current[i]["translation"][:2] for i in ids], np.float64)
        yaw = np.zeros(len(ids))
        for i, instance in enumerate(ids):
            try:
                yaw[i] = annotation_yaw(current[instance])
            except ValueError:
                # The agent may still be a neighbor: its own yaw is not used for neighbor features.
                yaw[i] = 0.
        kinds = np.array([CORE_TYPES[categories[i]] for i in ids], np.int64)
        inputs = observation_inputs(history, origins, yaw, kinds, ids, complete)
        lookup = {instance: i for i, instance in enumerate(ids)}
        for instance in valid_targets:
            i, ann = lookup[instance], current[instance]
            for field, value in inputs.items():
                fields[field].append(value[i])
            future_scene = np.asarray([view.annotations[j][instance]["translation"][:2] for j in range(index+1, index+FUTURE+1)], np.float64)
            distances = np.linalg.norm(origins - origins[i], axis=1)
            chosen = sorted((j for j in range(len(ids)) if j != i and complete[j] and distances[j] <= NEIGHBOR_RADIUS_M),
                            key=lambda j: (distances[j], ids[j]))[:MAX_NEIGHBORS]
            neighbor_scene = np.zeros((MAX_NEIGHBORS, HISTORY, 2), np.float64)
            neighbor_ids = [""] * MAX_NEIGHBORS
            neighbor_categories = [""] * MAX_NEIGHBORS
            neighbor_sizes = np.zeros((MAX_NEIGHBORS, 3), np.float32)
            for slot, j in enumerate(chosen):
                neighbor_scene[slot] = history[j]
                neighbor_ids[slot], neighbor_categories[slot] = ids[j], categories[ids[j]]
                neighbor_sizes[slot] = current[ids[j]]["size"]
            fields["target_future_xy"].append(scene_to_agent(future_scene, origins[i], yaw[i]).astype(np.float32))
            for field, value in {"target_history_scene_xy": history[i], "target_future_scene_xy": future_scene,
                                 "neighbor_history_scene_xy": neighbor_scene, "neighbor_instance_token": neighbor_ids,
                                 "neighbor_category": neighbor_categories, "neighbor_size_wlh": neighbor_sizes,
                                 "origin_scene_xy": origins[i], "current_yaw_rad": yaw[i], "target_size_wlh": ann["size"],
                                 "original_category": categories[instance], "scene_name": view.name, "instance_token": instance,
                                 "sample_token": view.samples[index]["token"], "timestamp_us": int(view.samples[index]["timestamp"]),
                                 "history_timestamp_us": [int(view.samples[j]["timestamp"]) for j in range(index-HISTORY+1,index+1)],
                                 "future_timestamp_us": [int(view.samples[j]["timestamp"]) for j in range(index+1,index+FUTURE+1)]}.items():
                fields[field].append(value)
            eligible = int((complete & (distances <= NEIGHBOR_RADIUS_M)).sum())-1
            counts.update(samples=1, excluded_incomplete_neighbor_opportunities=int((~complete).sum()),
                          eligible_neighbors=eligible, truncated_neighbors=max(0, eligible-MAX_NEIGHBORS),
                          targets_with_truncation=int(eligible>MAX_NEIGHBORS), targets_without_neighbors=int(not chosen))
    shapes = {"target_history_xy": (HISTORY,2), "neighbor_history_xy": (8,HISTORY,2),
              "target_history_features": (HISTORY,6), "neighbor_history_features": (8,HISTORY,6),
              "neighbor_mask": (8,), "neighbor_type": (8,), "agent_type": (), "target_future_xy": (FUTURE,2),
              "target_history_scene_xy": (HISTORY,2), "target_future_scene_xy": (FUTURE,2),
              "neighbor_history_scene_xy": (8,HISTORY,2), "neighbor_instance_token": (8,), "neighbor_category": (8,),
              "neighbor_size_wlh": (8,3), "origin_scene_xy": (2,), "current_yaw_rad": (), "target_size_wlh": (3,),
              "original_category": (), "scene_name": (), "instance_token": (), "sample_token": (), "timestamp_us": (),
              "history_timestamp_us": (HISTORY,), "future_timestamp_us": (FUTURE,)}
    strings = {"neighbor_instance_token", "neighbor_category", "original_category", "scene_name", "instance_token", "sample_token"}
    integers = {"neighbor_type", "agent_type", "timestamp_us", "history_timestamp_us", "future_timestamp_us"}
    arrays = {"schema_version": np.asarray(SCHEMA_VERSION), "coordinate_frame": np.asarray(FRAME),
              "neighbor_radius_m": np.asarray(NEIGHBOR_RADIUS_M)}
    for field, shape in shapes.items():
        dtype = "U48" if field in strings else "int64" if field in integers else "bool" if field == "neighbor_mask" else "float64" if "scene_xy" in field or field == "current_yaw_rad" else "float32"
        arrays[field] = np.asarray(fields[field], dtype=dtype).reshape((counts["samples"], *shape))
    identifiers = np.char.add(np.char.add(arrays["instance_token"], "_"), arrays["sample_token"])
    if len(set(identifiers.tolist())) != len(identifiers):
        raise AssertionError("Duplicate materialized sample IDs")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".npz.tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(tmp, output)
    return {"scene": view.name, **dict(counts), "samples": counts["samples"],
            "by_category": {k: dict(v) for k,v in by_category.items()},
            "sample_ids_sha256": hashlib.sha256(("\n".join(identifiers.tolist())+"\n").encode()).hexdigest(),
            "npz_sha256": sha256(output), "npz_bytes": output.stat().st_size}


def run(stage="full"):
    frozen_sha = sha256(FROZEN_MANIFEST)
    manifest = json.loads(FROZEN_MANIFEST.read_text())
    holdout_path = DATA_ROOT / "manifests/official_val_holdout.json"
    holdout_sha = sha256(holdout_path)
    holdout = json.loads(holdout_path.read_text())["official_val"]
    train, val = manifest["development_train"], manifest["internal_val"]
    if (len(train),len(val),len(holdout)) != (560,140,150) or set(train)&set(val) or set(holdout)&(set(train)|set(val)):
        raise ValueError("Frozen scene split integrity failed")
    mini = manifest["mini_train_overlap"]
    if set(mini) != REQUIRED_MINI_TRAIN or not set(mini).issubset(train):
        raise ValueError("Frozen mini/train overlap changed")
    config = {"schema_version": SCHEMA_VERSION, "coordinate_frame": FRAME, "history_steps": HISTORY,
              "future_steps": FUTURE, "expected_step_us": STEP_US, "tolerance_us": TOLERANCE_US,
              "neighbor_rule": {"max_neighbors": 8, "radius_m": NEIGHBOR_RADIUS_M, "complete_history": True, "tie_breaker": "instance_token"},
              "feature_order": ["x","y","dx","dy","dir_x","dir_y"], "feature_scales": list(FEATURE_SCALES),
              "core_types": CORE_TYPES, "frozen_manifest_sha256": frozen_sha, "holdout_manifest_sha256": holdout_sha,
              "split_rule": "reuse_existing_scene_lists_without_restratification"}
    write_json(MANIFEST_ROOT / "preprocessing_config.json", config)
    write_json(MANIFEST_ROOT / "development.json", manifest)
    write_json(MANIFEST_ROOT / "official_val_holdout.json", {"official_val": holdout})
    quality = {"schema_version": SCHEMA_VERSION, "status": "building", "config": config, "splits": {},
               "source_sha256": source_hashes([Path(__file__), Path(__file__).with_name("contract.py"), Path(__file__).parents[1]/"data/prepare_v1.py"])}
    for version, partitions in (("v1.0-trainval", [("development_train",train),("internal_val",val),("official_val_holdout",holdout)]) if stage == "full" else ("v1.0-trainval", []),
                                ("v1.0-mini", [("mini",mini)])):
        if not partitions:
            continue
        nusc = NuScenes(version=version, dataroot=str(RAW_ROOT), verbose=False)
        scene_lookup = {s["name"]: s for s in nusc.scene}
        categories = category_lookup(nusc)
        for label, names in partitions:
            rows = []
            for index, name in enumerate(sorted(names), 1):
                view = load_scene(nusc, scene_lookup[name], categories)
                rows.append(materialize_scene(view, categories, PROCESSED_ROOT / label / f"{name}.npz"))
                if index%25 == 0 or index == len(names):
                    print(f"v2 {label}: {index}/{len(names)} scenes, {sum(r['samples'] for r in rows)} samples", flush=True)
            quality["splits"][label] = {"scene_count":len(names), "sample_count":sum(r["samples"] for r in rows), "scenes":rows}
            write_json(REPORT_ROOT / ("quality.json" if stage=="full" else "mini_quality.json"), quality)
        del nusc
    if sha256(FROZEN_MANIFEST) != frozen_sha or sha256(holdout_path) != holdout_sha:
        raise AssertionError("Original frozen scene manifests changed")
    quality["status"] = "complete"
    write_json(REPORT_ROOT / ("quality.json" if stage=="full" else "mini_quality.json"), quality)
    print("v2 materialization complete; official validation was preprocessed, never evaluated", flush=True)
    return quality


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("mini", "full"), default="full")
    run(parser.parse_args().stage)
