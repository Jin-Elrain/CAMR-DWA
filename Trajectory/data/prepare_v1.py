"""Audit nuScenes metadata and build Project1 prediction samples.

Run from Project1 with:
  conda run -n traj python -m Trajectory.data.prepare --stage mini-audit
  conda run -n traj python -m Trajectory.data.prepare --stage full
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

DATA_DIR = Path(__file__).resolve().parent
RAW_ROOT = DATA_DIR / "raw" / "nuscenes"
MANIFEST_DIR = DATA_DIR / "manifests"
REPORT_DIR = DATA_DIR / "reports"
PROCESSED_DIR = DATA_DIR / "processed"
SEED = 20260801
HISTORY = 5
FUTURE = 12
STEP_US = 500_000
TOLERANCE_US = 100_000
SCHEMA_VERSION = 1
CORE_TYPES = {
    "vehicle.car": 0,
    "vehicle.truck": 0,
    "vehicle.bus.rigid": 0,
    "vehicle.bus.bendy": 0,
    "human.pedestrian.adult": 1,
    "human.pedestrian.child": 1,
    "human.pedestrian.construction_worker": 1,
    "human.pedestrian.police_officer": 1,
}
REQUIRED_MINI_TRAIN = {
    "scene-0061", "scene-0655", "scene-0757",
    "scene-1077", "scene-1094", "scene-1100",
}


def numpy_scalar(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True,
                                    default=numpy_scalar) + "\n", encoding="utf-8")
    os.replace(temporary, path)


@dataclass
class SceneView:
    name: str
    location: str
    samples: list[dict]
    annotations: list[dict[str, dict]]
    valid_step: list[bool]


def category_lookup(nusc: NuScenes) -> dict[str, str]:
    category_names = {row["token"]: row["name"] for row in nusc.category}
    return {
        row["token"]: category_names[row["category_token"]]
        for row in nusc.instance
        if category_names[row["category_token"]] in CORE_TYPES
    }


def load_scene(nusc: NuScenes, scene: dict, categories: dict[str, str]) -> SceneView:
    samples: list[dict] = []
    token = scene["first_sample_token"]
    seen: set[str] = set()
    while token:
        if token in seen:
            raise ValueError(f"Cycle in sample chain of {scene['name']}")
        seen.add(token)
        sample = nusc.get("sample", token)
        if sample["scene_token"] != scene["token"]:
            raise ValueError(f"Sample crosses scene boundary in {scene['name']}")
        samples.append(sample)
        token = sample["next"]
    if len(samples) != scene["nbr_samples"] or samples[-1]["token"] != scene["last_sample_token"]:
        raise ValueError(f"Scene sample count/last token mismatch: {scene['name']}")
    annotations: list[dict[str, dict]] = []
    for sample in samples:
        by_instance: dict[str, dict] = {}
        for annotation_token in sample["anns"]:
            annotation = nusc.get("sample_annotation", annotation_token)
            instance = annotation["instance_token"]
            if instance in categories:
                if instance in by_instance:
                    raise ValueError(f"Duplicate instance at {scene['name']} {sample['token']}")
                by_instance[instance] = annotation
        annotations.append(by_instance)
    valid_step = [True]
    for previous, current in zip(samples, samples[1:]):
        delta = int(current["timestamp"]) - int(previous["timestamp"])
        valid_step.append(delta > 0 and abs(delta - STEP_US) <= TOLERANCE_US)
    location = nusc.get("log", scene["log_token"])["location"]
    return SceneView(scene["name"], location, samples, annotations, valid_step)


def finite_annotation(annotation: dict) -> bool:
    return bool(np.isfinite(annotation["translation"]).all() and np.isfinite(annotation["size"]).all())


def history_for(view: SceneView, index: int, instance: str) -> np.ndarray | None:
    if index < HISTORY - 1:
        return None
    if not all(view.valid_step[j] for j in range(index - HISTORY + 2, index + 1)):
        return None
    sequence = [view.annotations[j].get(instance) for j in range(index - HISTORY + 1, index + 1)]
    if any(annotation is None or not finite_annotation(annotation) for annotation in sequence):
        return None
    return np.asarray([annotation["translation"][:2] for annotation in sequence], dtype=np.float64)


def target_reason(view: SceneView, index: int, instance: str) -> str | None:
    if index < HISTORY - 1 or index + FUTURE >= len(view.samples):
        return "scene_boundary"
    sequence = [view.annotations[j].get(instance) for j in range(index - HISTORY + 1, index + FUTURE + 1)]
    if any(annotation is None for annotation in sequence):
        return "target_gap"
    if not all(view.valid_step[j] for j in range(index - HISTORY + 2, index + FUTURE + 1)):
        return "timestamp_gap"
    if any(not finite_annotation(annotation) for annotation in sequence):
        return "invalid_numeric"
    return None


def audit_scene(view: SceneView, categories: dict[str, str]) -> dict:
    by_category: dict[str, Counter] = defaultdict(Counter)
    for index, current in enumerate(view.annotations):
        for instance in current:
            category = categories[instance]
            counter = by_category[category]
            counter["candidate"] += 1
            reason = target_reason(view, index, instance)
            counter["kept" if reason is None else reason] += 1
    vehicle = sum(row["kept"] for category, row in by_category.items() if CORE_TYPES[category] == 0)
    pedestrian = sum(row["kept"] for category, row in by_category.items() if CORE_TYPES[category] == 1)
    return {
        "scene": view.name,
        "location": view.location,
        "vehicle_kept": vehicle,
        "pedestrian_kept": pedestrian,
        "by_category": {category: dict(counter) for category, counter in sorted(by_category.items())},
    }


def aggregate_audits(audits: dict[str, dict], names: list[str]) -> dict:
    aggregate: dict[str, Counter] = defaultdict(Counter)
    for name in names:
        for category, counts in audits[name]["by_category"].items():
            aggregate[category].update(counts)
    return {category: dict(counter) for category, counter in sorted(aggregate.items())}


def stratified_split(train_names: list[str], audits: dict[str, dict], forced_train: set[str]) -> tuple[list[str], list[str], dict]:
    if len(train_names) != 700 or not forced_train.issubset(train_names):
        raise ValueError("Official train split or forced mini scenes are inconsistent")
    by_location: dict[str, list[str]] = defaultdict(list)
    for name in train_names:
        by_location[audits[name]["location"]].append(name)
    medians = {
        location: {
            "vehicle": float(np.median([audits[name]["vehicle_kept"] for name in names])),
            "pedestrian": float(np.median([audits[name]["pedestrian_kept"] for name in names])),
        }
        for location, names in by_location.items()
    }
    strata: dict[tuple[str, bool, bool], list[str]] = defaultdict(list)
    for name in train_names:
        audit = audits[name]
        location = audit["location"]
        strata[(location,
                audit["vehicle_kept"] > medians[location]["vehicle"],
                audit["pedestrian_kept"] > medians[location]["pedestrian"])].append(name)
    keys = sorted(strata)
    ideal = {key: 0.2 * len(strata[key]) for key in keys}
    quota = {key: min(math.floor(ideal[key]), len(set(strata[key]) - forced_train)) for key in keys}
    while sum(quota.values()) < 140:
        possible = [key for key in keys if quota[key] < len(set(strata[key]) - forced_train)]
        if not possible:
            raise ValueError("Cannot allocate 140 internal validation scenes")
        chosen = max(possible, key=lambda key: (ideal[key] - quota[key], tuple(map(str, key))))
        quota[chosen] += 1
    rng = np.random.default_rng(SEED)
    internal_val: list[str] = []
    allocation: list[dict] = []
    for key in keys:
        candidates = sorted(set(strata[key]) - forced_train)
        chosen = rng.permutation(candidates)[: quota[key]].tolist()
        internal_val.extend(chosen)
        allocation.append({
            "location": key[0], "vehicle_above_median": key[1],
            "pedestrian_above_median": key[2], "scene_count": len(strata[key]),
            "internal_val_count": quota[key], "forced_train_count": len(set(strata[key]) & forced_train),
        })
    internal_val = sorted(internal_val)
    development_train = sorted(set(train_names) - set(internal_val))
    if len(development_train) != 560 or len(internal_val) != 140 or not forced_train.issubset(development_train):
        raise AssertionError("Development scene split failed integrity checks")
    return development_train, internal_val, {"medians": medians, "allocation": allocation}


def valid_targets(view: SceneView, categories: dict[str, str]) -> dict[int, list[tuple[str, dict, str]]]:
    result: dict[int, list[tuple[str, dict, str]]] = defaultdict(list)
    for index, current in enumerate(view.annotations):
        for instance, annotation in current.items():
            if target_reason(view, index, instance) is None:
                result[index].append((instance, annotation, categories[instance]))
    return result


def eligible_neighbors(view: SceneView, index: int, categories: dict[str, str]) -> tuple[list[tuple[str, dict, str, np.ndarray]], int]:
    valid = []
    invalid = 0
    for instance, annotation in view.annotations[index].items():
        history = history_for(view, index, instance)
        if history is None:
            invalid += 1
        else:
            valid.append((instance, annotation, categories[instance], history))
    return valid, invalid


def choose_neighbor_limits(nusc: NuScenes, names: list[str], scene_by_name: dict[str, dict], categories: dict[str, str]) -> dict:
    nearest_distances: list[float] = []
    anchors = 0
    for position, name in enumerate(names, 1):
        view = load_scene(nusc, scene_by_name[name], categories)
        for index, targets in valid_targets(view, categories).items():
            neighbors, _ = eligible_neighbors(view, index, categories)
            if not neighbors:
                anchors += len(targets)
                continue
            positions = np.asarray([item[1]["translation"][:2] for item in neighbors], dtype=np.float64)
            for instance, annotation, _ in targets:
                anchors += 1
                distances = np.linalg.norm(positions - np.asarray(annotation["translation"][:2]), axis=1)
                possible = [float(distance) for item, distance in zip(neighbors, distances)
                            if item[0] != instance and distance <= 60.0]
                if possible:
                    nearest_distances.append(min(possible))
        if position % 100 == 0:
            print(f"Neighbor radius audit: {position}/{len(names)} scenes", flush=True)
    if nearest_distances:
        raw_radius = float(np.quantile(nearest_distances, 0.95, method="higher"))
        radius = int(np.clip(5 * math.ceil(raw_radius / 5), 20, 60))
    else:
        raw_radius, radius = 0.0, 20
    neighbor_counts: list[int] = []
    for name in names:
        view = load_scene(nusc, scene_by_name[name], categories)
        for index, targets in valid_targets(view, categories).items():
            neighbors, _ = eligible_neighbors(view, index, categories)
            positions = np.asarray([item[1]["translation"][:2] for item in neighbors], dtype=np.float64).reshape(-1, 2)
            for instance, annotation, _ in targets:
                distances = np.linalg.norm(positions - np.asarray(annotation["translation"][:2]), axis=1)
                neighbor_counts.append(int(sum(item[0] != instance and distance <= radius
                                               for item, distance in zip(neighbors, distances))))
    q95_count = int(np.quantile(neighbor_counts, 0.95, method="higher")) if neighbor_counts else 0
    next_power = 1 << (max(q95_count, 1) - 1).bit_length()
    maximum = int(np.clip(next_power, 4, 16))
    return {
        "radius_m": radius, "max_neighbors": maximum,
        "nearest_q95_raw_m": raw_radius, "neighbor_count_q95_raw": q95_count,
        "training_target_anchors": anchors, "anchors_with_neighbor_within_60m": len(nearest_distances),
        "anchors_truncated_at_max": sum(count > maximum for count in neighbor_counts),
    }


def _array(rows: list, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    if not rows:
        return np.zeros((0, *shape), dtype=dtype)
    result = np.asarray(rows, dtype=dtype)
    if result.shape[1:] != shape:
        raise AssertionError(f"Wrong array shape {result.shape}, expected trailing {shape}")
    return result


def _string_array(rows: list[str], width: int = 48) -> np.ndarray:
    return np.asarray(rows, dtype=f"U{width}")


def materialize_scene(view: SceneView, categories: dict[str, str], radius: int, maximum: int, output: Path) -> dict:
    fields: dict[str, list] = defaultdict(list)
    counts = Counter()
    sample_ids: list[str] = []
    targets_by_index = valid_targets(view, categories)
    for index in sorted(targets_by_index):
        neighbors, invalid_neighbor_count = eligible_neighbors(view, index, categories)
        for instance, annotation, category in targets_by_index[index]:
            origin = np.asarray(annotation["translation"][:2], dtype=np.float64)
            history_scene = history_for(view, index, instance)
            assert history_scene is not None
            future_scene = np.asarray(
                [view.annotations[j][instance]["translation"][:2]
                 for j in range(index + 1, index + FUTURE + 1)], dtype=np.float64,
            )
            available = []
            for neighbor_instance, neighbor_annotation, neighbor_category, neighbor_history in neighbors:
                if neighbor_instance == instance:
                    continue
                distance = float(np.linalg.norm(np.asarray(neighbor_annotation["translation"][:2]) - origin))
                if distance <= radius:
                    available.append((distance, neighbor_instance, neighbor_annotation,
                                      neighbor_category, neighbor_history))
            available.sort(key=lambda item: (item[0], item[1]))
            chosen = available[:maximum]
            counts["excluded_incomplete_neighbor_opportunities"] += invalid_neighbor_count
            counts["eligible_neighbors_in_radius"] += len(available)
            counts["truncated_neighbors"] += max(0, len(available) - maximum)
            counts["targets_with_truncation"] += int(len(available) > maximum)
            counts["targets_without_neighbors"] += int(not chosen)
            neighbor_relative = np.zeros((maximum, HISTORY, 2), dtype=np.float32)
            neighbor_scene = np.zeros((maximum, HISTORY, 2), dtype=np.float64)
            neighbor_mask = np.zeros(maximum, dtype=np.bool_)
            neighbor_type = np.full(maximum, -1, dtype=np.int8)
            neighbor_size = np.zeros((maximum, 3), dtype=np.float32)
            neighbor_category = [""] * maximum
            neighbor_instance = [""] * maximum
            for slot, (_, item_instance, item_annotation, item_category, item_history) in enumerate(chosen):
                neighbor_relative[slot] = (item_history - origin).astype(np.float32)
                neighbor_scene[slot] = item_history
                neighbor_mask[slot] = True
                neighbor_type[slot] = CORE_TYPES[item_category]
                neighbor_size[slot] = np.asarray(item_annotation["size"], dtype=np.float32)
                neighbor_category[slot] = item_category
                neighbor_instance[slot] = item_instance
            fields["target_history_xy"].append((history_scene - origin).astype(np.float32))
            fields["target_future_xy"].append((future_scene - origin).astype(np.float32))
            fields["target_history_scene_xy"].append(history_scene)
            fields["target_future_scene_xy"].append(future_scene)
            fields["neighbor_history_xy"].append(neighbor_relative)
            fields["neighbor_history_scene_xy"].append(neighbor_scene)
            fields["neighbor_mask"].append(neighbor_mask)
            fields["neighbor_type"].append(neighbor_type)
            fields["neighbor_size_wlh"].append(neighbor_size)
            fields["neighbor_category"].append(neighbor_category)
            fields["neighbor_instance_token"].append(neighbor_instance)
            fields["origin_scene_xy"].append(origin)
            fields["target_size_wlh"].append(annotation["size"])
            fields["agent_type"].append(CORE_TYPES[category])
            fields["original_category"].append(category)
            fields["scene_name"].append(view.name)
            fields["instance_token"].append(instance)
            fields["sample_token"].append(view.samples[index]["token"])
            fields["timestamp_us"].append(int(view.samples[index]["timestamp"]))
            fields["history_timestamp_us"].append([int(view.samples[j]["timestamp"]) for j in range(index - HISTORY + 1, index + 1)])
            fields["future_timestamp_us"].append([int(view.samples[j]["timestamp"]) for j in range(index + 1, index + FUTURE + 1)])
            sample_ids.append(f"{instance}_{view.samples[index]['token']}")
            counts["samples"] += 1
    arrays = {
        "schema_version": np.asarray(SCHEMA_VERSION, dtype=np.int16),
        "target_history_xy": _array(fields["target_history_xy"], (HISTORY, 2), "float32"),
        "target_future_xy": _array(fields["target_future_xy"], (FUTURE, 2), "float32"),
        "target_history_scene_xy": _array(fields["target_history_scene_xy"], (HISTORY, 2), "float64"),
        "target_future_scene_xy": _array(fields["target_future_scene_xy"], (FUTURE, 2), "float64"),
        "neighbor_history_xy": _array(fields["neighbor_history_xy"], (maximum, HISTORY, 2), "float32"),
        "neighbor_history_scene_xy": _array(fields["neighbor_history_scene_xy"], (maximum, HISTORY, 2), "float64"),
        "neighbor_mask": _array(fields["neighbor_mask"], (maximum,), "bool"),
        "neighbor_type": _array(fields["neighbor_type"], (maximum,), "int8"),
        "neighbor_size_wlh": _array(fields["neighbor_size_wlh"], (maximum, 3), "float32"),
        "neighbor_category": _array(fields["neighbor_category"], (maximum,), "U48"),
        "neighbor_instance_token": _array(fields["neighbor_instance_token"], (maximum,), "U48"),
        "origin_scene_xy": _array(fields["origin_scene_xy"], (2,), "float64"),
        "target_size_wlh": _array(fields["target_size_wlh"], (3,), "float32"),
        "agent_type": np.asarray(fields["agent_type"], dtype=np.int8),
        "original_category": _string_array(fields["original_category"]),
        "scene_name": _string_array(fields["scene_name"]),
        "instance_token": _string_array(fields["instance_token"]),
        "sample_token": _string_array(fields["sample_token"]),
        "timestamp_us": np.asarray(fields["timestamp_us"], dtype=np.int64),
        "history_timestamp_us": _array(fields["history_timestamp_us"], (HISTORY,), "int64"),
        "future_timestamp_us": _array(fields["future_timestamp_us"], (FUTURE,), "int64"),
    }
    if len(sample_ids) != len(set(sample_ids)):
        raise AssertionError(f"Duplicate sample IDs in {view.name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, output)
    return {
        "scene": view.name,
        "samples": counts["samples"],
        "excluded_incomplete_neighbor_opportunities": counts["excluded_incomplete_neighbor_opportunities"],
        "eligible_neighbors_in_radius": counts["eligible_neighbors_in_radius"],
        "truncated_neighbors": counts["truncated_neighbors"],
        "targets_with_truncation": counts["targets_with_truncation"],
        "targets_without_neighbors": counts["targets_without_neighbors"],
        "sample_ids_sha256": hashlib.sha256(("\n".join(sample_ids) + "\n").encode()).hexdigest(),
        "npz_bytes": output.stat().st_size,
    }


def scene_fingerprint(view: SceneView) -> str:
    sha = hashlib.sha256()
    for sample, annotations in zip(view.samples, view.annotations):
        sha.update(sample["token"].encode())
        sha.update(str(sample["timestamp"]).encode())
        for instance, annotation in sorted(annotations.items()):
            sha.update(instance.encode())
            sha.update(annotation["token"].encode())
            sha.update(json.dumps(annotation["translation"], separators=(",", ":")).encode())
    return sha.hexdigest()


def write_split(nusc: NuScenes, names: list[str], label: str,
                scene_by_name: dict[str, dict], categories: dict[str, str],
                radius: int, maximum: int) -> dict:
    rows = []
    for position, name in enumerate(names, 1):
        view = load_scene(nusc, scene_by_name[name], categories)
        rows.append(materialize_scene(view, categories, radius, maximum,
                                      PROCESSED_DIR / label / f"{name}.npz"))
        if position % 50 == 0 or position == len(names):
            print(f"{label}: {position}/{len(names)} scenes", flush=True)
    return {
        "split": label,
        "scene_count": len(names),
        "sample_count": sum(row["samples"] for row in rows),
        "total_npz_bytes": sum(row["npz_bytes"] for row in rows),
        "excluded_incomplete_neighbor_opportunities": sum(row["excluded_incomplete_neighbor_opportunities"] for row in rows),
        "truncated_neighbors": sum(row["truncated_neighbors"] for row in rows),
        "targets_with_truncation": sum(row["targets_with_truncation"] for row in rows),
        "scenes": rows,
    }


def run_mini_audit() -> None:
    nusc = NuScenes(version="v1.0-mini", dataroot=str(RAW_ROOT), verbose=False)
    official = create_splits_scenes()
    overlap = set(official["mini_train"]) & set(official["train"])
    if overlap != REQUIRED_MINI_TRAIN:
        raise AssertionError(f"Unexpected mini/train overlap: {sorted(overlap)}")
    scene_by_name = {scene["name"]: scene for scene in nusc.scene}
    categories = category_lookup(nusc)
    audits = {name: audit_scene(load_scene(nusc, scene_by_name[name], categories), categories)
              for name in sorted(overlap)}
    report = {
        "phase": "mini_audit", "scenes": audits,
        "by_category": aggregate_audits(audits, sorted(overlap)),
        "excluded_mini_scenes": sorted(set(official["mini_train"]) - overlap | set(official["mini_val"])),
    }
    save_json(REPORT_DIR / "mini_audit.json", report)
    print(f"Mini audit: {len(audits)} selected scenes, {sum(row['vehicle_kept'] + row['pedestrian_kept'] for row in audits.values())} samples", flush=True)


def run_full() -> None:
    official = create_splits_scenes()
    official_train, official_val = sorted(official["train"]), sorted(official["val"])
    overlap = set(official["mini_train"]) & set(official_train)
    if len(official_train) != 700 or len(official_val) != 150 or overlap != REQUIRED_MINI_TRAIN:
        raise AssertionError("Official split sizes or mini overlap differ from protocol")
    nusc = NuScenes(version="v1.0-trainval", dataroot=str(RAW_ROOT), verbose=False)
    scene_by_name = {scene["name"]: scene for scene in nusc.scene}
    expected = set(official_train) | set(official_val)
    if set(scene_by_name) != expected or len(scene_by_name) != 850:
        raise AssertionError("Downloaded trainval metadata does not contain the expected 850 scenes")
    categories = category_lookup(nusc)
    audits = {}
    for position, name in enumerate(sorted(expected), 1):
        audits[name] = audit_scene(load_scene(nusc, scene_by_name[name], categories), categories)
        if position % 100 == 0:
            print(f"Target audit: {position}/850 scenes", flush=True)
    development_train, internal_val, strata = stratified_split(official_train, audits, overlap)
    if set(development_train) & set(internal_val) or set(official_val) & (set(development_train) | set(internal_val)):
        raise AssertionError("Scene splits overlap")
    save_json(MANIFEST_DIR / "development.json", {
        "seed": SEED, "mini_train_overlap": sorted(overlap),
        "development_train": development_train, "internal_val": internal_val,
        "stratification": strata,
    })
    save_json(MANIFEST_DIR / "official_val_holdout.json", {"official_val": official_val})
    save_json(REPORT_DIR / "target_audit.json", {
        "by_scene": audits,
        "development_train_by_category": aggregate_audits(audits, development_train),
        "internal_val_by_category": aggregate_audits(audits, internal_val),
        "official_val_by_category": aggregate_audits(audits, official_val),
    })
    limits = choose_neighbor_limits(nusc, development_train, scene_by_name, categories)
    config = {
        "seed": SEED, "history_steps": HISTORY, "future_steps": FUTURE,
        "expected_step_us": STEP_US, "tolerance_us": TOLERANCE_US,
        "core_types": CORE_TYPES, "neighbor_rule": limits,
        "sample_stride_steps": 1, "coordinate_frame": "target_current_translation_only_meters",
    }
    save_json(MANIFEST_DIR / "preprocessing_config.json", config)
    reports = {}
    for label, names in (("development_train", development_train),
                         ("internal_val", internal_val),
                         ("official_val_holdout", official_val)):
        reports[label] = write_split(nusc, names, label, scene_by_name, categories,
                                     limits["radius_m"], limits["max_neighbors"])
    full_fingerprints = {
        name: scene_fingerprint(load_scene(nusc, scene_by_name[name], categories))
        for name in sorted(overlap)
    }
    del nusc
    mini = NuScenes(version="v1.0-mini", dataroot=str(RAW_ROOT), verbose=False)
    mini_scenes = {scene["name"]: scene for scene in mini.scene}
    mini_categories = category_lookup(mini)
    for name in sorted(overlap):
        actual = scene_fingerprint(load_scene(mini, mini_scenes[name], mini_categories))
        if actual != full_fingerprints[name]:
            raise AssertionError(f"Mini/full annotation mismatch in {name}")
    reports["mini"] = write_split(mini, sorted(overlap), "mini", mini_scenes,
                                  mini_categories, limits["radius_m"], limits["max_neighbors"])
    report = {
        "splits": reports,
        "neighbor_rule": limits,
        "mini_full_fingerprints_match": True,
        "remaining_disk_bytes": shutil.disk_usage(DATA_DIR).free,
    }
    save_json(REPORT_DIR / "quality.json", report)
    print(f"Complete: {sum(item['sample_count'] for item in reports.values())} samples across four splits", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("mini-audit", "full"), required=True)
    args = parser.parse_args()
    if args.stage == "mini-audit":
        run_mini_audit()
    else:
        run_full()


if __name__ == "__main__":
    main()
