"""Data integrity, checkpoint replay and small CPU overfitting validation."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from Trajectory.common.artifacts import sha256, write_json
from .contract import (PROCESSED_ROOT, REPORT_ROOT, FROZEN_MANIFEST, DATA_ROOT, MANIFEST_ROOT,
                       FRAME, SCHEMA_VERSION, HISTORY, FUTURE, MAX_NEIGHBORS, FUTURE_OFFSETS_S,
                       agent_to_scene, state_features, MODEL_VERSION, PROJECT_ROOT, NEIGHBOR_RADIUS_M)
from .dataset import TrajectoryDataset, to_device
from .metrics import evaluate, multimodal_loss, selection_key
from .training import build_model, predict_dataset, cv_predict, default_config


def compare_metrics(actual, expected, label="metrics"):
    if isinstance(actual,dict):
        if not isinstance(expected,dict) or actual.keys()!=expected.keys():
            raise AssertionError(f"Changed keys: {label}")
        for key in actual:
            compare_metrics(actual[key],expected[key],f"{label}.{key}")
    elif isinstance(actual,list):
        if not isinstance(expected,list) or len(actual)!=len(expected):
            raise AssertionError(f"Changed list: {label}")
        for i,(left,right) in enumerate(zip(actual,expected)):
            compare_metrics(left,right,f"{label}[{i}]")
    elif isinstance(actual,float):
        if not isinstance(expected,(int,float)) or not np.isclose(actual,expected,rtol=1e-5,atol=1e-6):
            raise AssertionError(f"Changed value: {label}")
    elif actual!=expected:
        raise AssertionError(f"Changed value: {label}")


def validate_data(stage="full"):
    quality_path=REPORT_ROOT/("quality.json" if stage=="full" else "mini_quality.json")
    quality=json.loads(quality_path.read_text())
    if (quality["status"]!="complete" or sha256(FROZEN_MANIFEST)!=quality["config"]["frozen_manifest_sha256"]
            or quality["config"]["neighbor_rule"]["radius_m"] != NEIGHBOR_RADIUS_M):
        raise ValueError("Incomplete materialization or changed frozen scene lists")
    if sha256(DATA_ROOT/"manifests/official_val_holdout.json")!=quality["config"]["holdout_manifest_sha256"]:
        raise ValueError("Frozen holdout scene list changed")
    frozen=json.loads(FROZEN_MANIFEST.read_text())
    holdout=json.loads((DATA_ROOT/"manifests/official_val_holdout.json").read_text())["official_val"]
    expected={"development_train":frozen["development_train"],"internal_val":frozen["internal_val"],
              "official_val_holdout":holdout,"mini":frozen["mini_train_overlap"]}
    if stage=="full" and set(quality["splits"])!=set(expected):
        raise ValueError("Not all four v2 partitions were materialized")
    partitions={}; identifiers={}; instances={}; samples={}; largest_neighbor_distance=0.
    for split,section in quality["splits"].items():
        names=expected[split]
        if sorted(r["scene"] for r in section["scenes"])!=sorted(names):
            raise AssertionError("V2 scene membership changed")
        split_ids=[]; split_instances=set(); split_samples=set(); neighbor_total=0
        for row in section["scenes"]:
            path=PROCESSED_ROOT/split/f"{row['scene']}.npz"
            if sha256(path)!=row["npz_sha256"]:
                raise AssertionError(f"Materialized NPZ fingerprint changed: {path}")
            with np.load(path,allow_pickle=False) as a:
                # NPZ arrays are lazy: cache once before per-sample checks.
                a = {field:a[field].copy() for field in a.files}
                n=len(a["instance_token"])
                if (int(a["schema_version"])!=2 or str(a["coordinate_frame"])!=FRAME or n!=row["samples"]
                        or float(a["neighbor_radius_m"]) != NEIGHBOR_RADIUS_M):
                    raise AssertionError("Schema/frame/count changed")
                for field,shape in {"target_history_xy":(n,7,2),"target_future_xy":(n,10,2),
                                    "neighbor_history_xy":(n,8,7,2),"target_history_features":(n,7,6),
                                    "neighbor_history_features":(n,8,7,6),"neighbor_mask":(n,8),"neighbor_type":(n,8),
                                    "current_yaw_rad":(n,),"origin_scene_xy":(n,2)}.items():
                    if a[field].shape!=shape or not np.isfinite(a[field]).all():
                        raise AssertionError(f"Invalid data field: {field}")
                mask=a["neighbor_mask"]
                if not np.all(a["target_history_xy"][:,-1]==0) or not np.isin(a["agent_type"],(0,1)).all():
                    raise AssertionError("Origin or classes invalid")
                if (np.any(a["neighbor_type"][~mask]!=-1) or not np.isin(a["neighbor_type"][mask],(0,1)).all()
                        or np.any(a["neighbor_history_features"][~mask]!=0)
                        or np.any(a["neighbor_history_xy"][~mask]!=0)
                        or np.any(a["neighbor_instance_token"][~mask]!="")):
                    raise AssertionError("Invalid padding")
                if not np.array_equal(a["target_history_features"],state_features(a["target_history_xy"])) or not np.array_equal(a["neighbor_history_features"],state_features(a["neighbor_history_xy"])):
                    raise AssertionError("Six-feature calculation changed")
                for local,scene in (("target_history_xy","target_history_scene_xy"),("target_future_xy","target_future_scene_xy")):
                    restored=agent_to_scene(a[local],a["origin_scene_xy"],a["current_yaw_rad"])
                    if not np.allclose(restored,a[scene],rtol=0,atol=2e-4):
                        raise AssertionError("Coordinate round-trip failed")
                restored=agent_to_scene(a["neighbor_history_xy"],a["origin_scene_xy"],a["current_yaw_rad"])
                if not np.allclose(restored[mask],a["neighbor_history_scene_xy"][mask],rtol=0,atol=2e-4):
                    raise AssertionError("Neighbor frame differs from target frame")
                timestamps=np.concatenate((a["history_timestamp_us"],a["future_timestamp_us"]),axis=1)
                differences=np.diff(timestamps,axis=1)
                if np.any(abs(differences-500000)>100000) or np.any(differences<=0) or not np.array_equal(a["timestamp_us"],a["history_timestamp_us"][:,-1]):
                    raise AssertionError("Timestamp continuity invalid")
                if n:
                    distance=np.linalg.norm(a["neighbor_history_xy"][:,:, -1],axis=-1)
                    neighbor_total+=int(mask.sum())
                    if mask.any():
                        largest_neighbor_distance=max(largest_neighbor_distance,float(distance[mask].max()))
                    for i in range(n):
                        # Float32 rotation can perturb equal distances; order by scene coordinates instead.
                        world_dist=np.linalg.norm(a["neighbor_history_scene_xy"][i,:,-1]-a["origin_scene_xy"][i],axis=-1)
                        if np.any(world_dist[mask[i]] > NEIGHBOR_RADIUS_M + 1e-9):
                            raise AssertionError("Neighbor outside the configured 50m radius")
                        chosen=[(float(world_dist[j]),str(a["neighbor_instance_token"][i,j])) for j in np.flatnonzero(mask[i])]
                        if chosen!=sorted(chosen) or str(a["instance_token"][i]) in a["neighbor_instance_token"][i].tolist():
                            raise AssertionError("Neighbor sort or target exclusion invalid")
                ids=np.char.add(np.char.add(a["instance_token"],"_"),a["sample_token"])
                digest=hashlib.sha256(("\n".join(ids.tolist())+"\n").encode()).hexdigest()
                if digest!=row["sample_ids_sha256"] or not np.all(a["scene_name"]==row["scene"]):
                    raise AssertionError("Sample IDs or scene names changed")
                split_ids.extend(ids.tolist()); split_instances.update(a["instance_token"].tolist()); split_samples.update(a["sample_token"].tolist())
            if len(split_ids)!=len(set(split_ids)):
                raise AssertionError("Duplicate split sample IDs")
            if len(split_ids) % 10000 < n:
                print(f"Validated v2 {split}: {len(split_ids)} samples", flush=True)
        if len(split_ids)!=section["sample_count"]:
            raise AssertionError("Partition sample count changed")
        partitions[split]={"scenes":len(names),"samples":len(split_ids),"valid_neighbor_slots":neighbor_total}
        identifiers[split]=set(split_ids); instances[split]=split_instances; samples[split]=split_samples
    if stage=="full":
        for left,right in (("development_train","internal_val"),("development_train","official_val_holdout"),("internal_val","official_val_holdout")):
            for sets in (identifiers,instances,samples):
                if sets[left]&sets[right]:
                    raise AssertionError("Sample/entity/frame leakage across full-data partitions")
        if not identifiers["mini"].issubset(identifiers["development_train"]):
            raise AssertionError("Mini samples differ from the same full-training scenes")
        for name in frozen["mini_train_overlap"]:
            with np.load(PROCESSED_ROOT/"mini"/f"{name}.npz",allow_pickle=False) as mini, np.load(PROCESSED_ROOT/"development_train"/f"{name}.npz",allow_pickle=False) as full:
                if mini.files!=full.files or not all(np.array_equal(mini[k],full[k]) for k in mini.files):
                    raise AssertionError("Mini/full samples differ")
    result={"status":"passed","schema_version":2,"partitions":partitions,"scene_lists_unchanged":True,
            "coordinates_features_timestamps_and_padding_verified":True,"full_split_isolation_verified":stage=="full",
            "largest_selected_neighbor_distance_m":largest_neighbor_distance,"official_validation_evaluated":False}
    write_json(REPORT_ROOT/("validation.json" if stage=="full" else "mini_validation.json"),result)
    return result


def load_config_snapshot(folder):
    from .training import validate_config
    folder=Path(folder).resolve()
    if not folder.is_relative_to(PROJECT_ROOT/"Trajectory"):
        raise ValueError("Run must be inside Project1/Trajectory")
    return validate_config(json.loads((folder/"config.json").read_text()))


def audit_archive(folder,dataset=None):
    folder=Path(folder)
    config=load_config_snapshot(folder)
    info=json.loads((folder/"run.json").read_text())
    dataset=dataset or TrajectoryDataset(info["validation_split"])
    if (info["status"]!="complete" or info.get("schema_version")!=2
            or info["validation_sample_ids_sha256"]!=dataset.sample_ids_sha256
            or info["validation_samples"]!=len(dataset) or info["validation_scenes"]!=dataset.scene_count
            or info["train_split"] != ("mini" if info["smoke"] else "development_train")):
        raise AssertionError("Incomplete run or changed population")
    if sha256(folder/"predictions.npz")!=info["prediction_sha256"] or sha256(FROZEN_MANIFEST)!=info["data_manifest_sha256"] or sha256(MANIFEST_ROOT/"preprocessing_config.json")!=info["preprocessing_config_sha256"]:
        raise AssertionError("Prediction/data provenance changed")
    with np.load(folder/"predictions.npz",allow_pickle=False) as data:
        expected={**dataset.metadata,"sample_id":dataset.sample_id,"scene_name":dataset.scene_name,
                  "instance_token":dataset.instance_token,"sample_token":dataset.sample_token,
                  "agent_type":dataset.inputs["agent_type"],"target_history_xy":dataset.inputs["target_history_xy"],
                  "ground_truth_xy":dataset.future,"future_offsets_s":FUTURE_OFFSETS_S,
                  "coordinate_frame":np.asarray(FRAME),"schema_version":np.asarray(2),"model_version":np.asarray(config["model_version"]),
                  "checkpoint_sha256":np.asarray(info.get("checkpoint_sha256", "CV-no-checkpoint"))}
        for field,value in expected.items():
            if not np.array_equal(data[field],value):
                raise AssertionError(f"Prediction archive changed: {field}")
        output=({field:data[field].copy() for field in ("trajectories_xy","mode_logits","mode_probabilities")}
                if config["mode"]=="multi" else data["prediction_xy"].copy())
    metrics=evaluate(output,dataset.future,dataset.inputs["target_history_xy"],dataset.inputs["agent_type"])
    saved=json.loads((folder/"metrics.json").read_text())
    for field,value in metrics.items():
        compare_metrics(value,saved[field],field)
    return output,metrics,info


def verify_run(folder,dataset=None):
    folder=Path(folder)
    config=load_config_snapshot(folder)
    info=json.loads((folder/"run.json").read_text())
    dataset=dataset or TrajectoryDataset(info["validation_split"],limit=info.get("smoke_overrides",{}).get("limit") if info.get("smoke_overrides") else None)
    expected,metrics,info=audit_archive(folder,dataset)
    if config["model"]=="CV":
        actual=cv_predict(dataset.inputs["target_history_xy"])
    else:
        if sha256(folder/"best.pt")!=info["checkpoint_sha256"]:
            raise AssertionError("Checkpoint hash changed")
        device=torch.device(info["device"])
        if device.type=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("Replay requires the recorded CUDA device")
        model=build_model(config).to(device)
        checkpoint=torch.load(folder/"best.pt",map_location=device,weights_only=True)
        saved=json.loads((folder/"metrics.json").read_text())
        if checkpoint["config"]!=config or checkpoint["epoch"]!=saved["best_epoch"] or checkpoint["selection_key"]!=saved["selection_key"]:
            raise AssertionError("Checkpoint config/selection changed")
        model.load_state_dict(checkpoint["model_state"],strict=True)
        actual=predict_dataset(model,dataset,device,config["batch_size"])
        epochs=[json.loads(line) for line in (folder/"epochs.jsonl").read_text().splitlines()]
        if min(epochs,key=lambda row:tuple(row["selection_key"]))["epoch"]!=checkpoint["epoch"]:
            raise AssertionError("Checkpoint tie-break selection differs from epoch log")
    for field in actual if isinstance(actual,dict) else (None,):
        left,right=(actual[field],expected[field]) if field else (actual,expected)
        if not np.allclose(left,right,rtol=1e-5,atol=1e-4):
            raise AssertionError(f"Checkpoint replay differs: {field}")
    compare_metrics(evaluate(actual,dataset.future,dataset.inputs["target_history_xy"],dataset.inputs["agent_type"]),metrics)
    return {"status":"passed","run_dir":str(folder),"samples":len(dataset),"predictions_and_metrics_reproduced":True,
            "smoke_only":info["smoke"]}


def cpu_overfit(steps=200):
    from Trajectory.common.training_v1 import seed_everything
    seed_everything(20260801)
    dataset=TrajectoryDataset("mini")
    moving=np.linalg.norm(dataset.inputs["target_history_xy"][:,-1]-dataset.inputs["target_history_xy"][:,0],axis=-1)>=.75
    indices=[]
    for kind in (0,1):
        for motion in (True,False):
            indices.extend(np.flatnonzero((dataset.inputs["agent_type"]==kind)&(moving==motion))[:4].tolist())
    inputs={key:torch.as_tensor(value[indices]) for key,value in dataset.inputs.items()}
    future=torch.as_tensor(dataset.future[indices])
    results={}
    for name in ("transformer_single","transformer_multi"):
        config=default_config(name)
        config.update(width=64,heads=4,feedforward=256,temporal_layers=1,agent_layers=1,dropout=0.)
        model=build_model(config)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0.)
        def loss_value():
            output=model(inputs)
            return multimodal_loss(output,future,.5)["loss"] if name.endswith("multi") else torch.linalg.vector_norm(output-future,dim=-1).mean()
        initial=float(loss_value().detach())
        for _ in range(steps):
            optimizer.zero_grad(); loss=loss_value(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
        final=float(loss_value().detach())
        if final>=initial*.5:
            raise AssertionError(f"Small-data overfit did not reduce {name} loss sufficiently: {initial}->{final}")
        results[name]={"initial_loss":initial,"final_loss":final,"loss_ratio":final/initial,"steps":steps}
    result={"status":"passed","purpose":"CPU pipeline validation; no formal accuracy claim","samples":len(indices),"models":results}
    write_json(REPORT_ROOT/"cpu_overfit.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("mini","full"),default="full")
    parser.add_argument("--run",type=Path)
    parser.add_argument("--overfit",action="store_true")
    args=parser.parse_args()
    print(json.dumps(verify_run(args.run) if args.run else cpu_overfit() if args.overfit else validate_data(args.stage),indent=2))
