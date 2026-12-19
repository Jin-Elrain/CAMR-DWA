"""Versioned training, prediction archives and CUDA-only formal neural runs."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from Trajectory.common.artifacts import sha256, source_hashes, write_json
from Trajectory.common.training_v1 import seed_everything
from .contract import (PROJECT_ROOT, FROZEN_MANIFEST, MANIFEST_ROOT, MODEL_VERSION, SINGLE_VERSION,
                       FRAME, SCHEMA_VERSION, FUTURE_OFFSETS_S, HISTORY_OFFSETS_S, SEEDS, NEIGHBOR_RADIUS_M)
from .dataset import TrajectoryDataset, training_loader, to_device
from .models import SingleTrajectoryTransformer, MultiTrajectoryTransformer, RecurrentPredictor
from .metrics import evaluate, multimodal_loss, selection_key


def default_config(model="transformer_single", seed=SEEDS[0]):
    recurrent = model in ("GRU", "LSTM")
    config = {"schema_version": SCHEMA_VERSION, "coordinate_frame": FRAME, "seed": seed,
              "model": model, "mode": "multi" if model == "transformer_multi" else "single",
              "variant_id": "V2_W256_L2" + ("_M05" if model == "transformer_multi" else ""),
              "config_index": 13 if model == "transformer_multi" else 4 if model == "transformer_single" else 0,
              "num_modes": 6 if model == "transformer_multi" else 1,
              "width":256, "heads":8, "feedforward":1024, "temporal_layers":2, "agent_layers":2,
              "dropout":.1, "batch_size":128, "learning_rate":.001 if recurrent else .0003,
              "weight_decay":.0001, "max_epochs":100, "early_stop_patience":20,
              "gradient_clip_norm":1., "warmup_epochs":5, "min_learning_rate":.00001,
              "sampling":"equal_vehicle_pedestrian_with_replacement_N_per_epoch",
              "moving_displacement_m":.75, "feature_scales":[10.,10.,5.,5.,1.,1.],
              "output_scale_m":10., "selection_metric":"macro_minade_5s_k6" if model=="transformer_multi" else "macro_ade_5s",
              "neighbor_radius_m": NEIGHBOR_RADIUS_M,
              "model_version": MODEL_VERSION if model=="transformer_multi" else SINGLE_VERSION if model=="transformer_single" else f"{model.lower()}_v2_3s5s",
              "probability_loss_weight":.5, "hidden_size":128}
    return config


def validate_config(config):
    expected_version = (MODEL_VERSION if config.get("model") == "transformer_multi" else SINGLE_VERSION
                        if config.get("model") == "transformer_single" else f"{config.get('model', '').lower()}_v2_3s5s")
    if (config["schema_version"] != SCHEMA_VERSION or config["coordinate_frame"] != FRAME
            or config["model"] not in ("transformer_single","transformer_multi","GRU","LSTM","CV")
            or config["feature_scales"] != [10.,10.,5.,5.,1.,1.] or config["output_scale_m"] != 10.
            or config["sampling"] != "equal_vehicle_pedestrian_with_replacement_N_per_epoch"
            or config["moving_displacement_m"] != .75 or config.get("neighbor_radius_m") != NEIGHBOR_RADIUS_M
            or config.get("model_version") != expected_version):
        raise ValueError("Incompatible v2 config")
    multi = config["model"] == "transformer_multi"
    for name in ("width","heads","temporal_layers","agent_layers","batch_size","max_epochs","early_stop_patience","hidden_size"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"Invalid {name}")
    if (config["num_modes"] != (6 if multi else 1) or config["mode"] != ("multi" if multi else "single")
            or config["selection_metric"] != ("macro_minade_5s_k6" if multi else "macro_ade_5s")
            or config["probability_loss_weight"] not in (.1,.5,1.)
            or config["width"] % config["heads"] or config["feedforward"] != 4*config["width"]):
        raise ValueError("Invalid v2 mode, loss or dimensions")
    if (not 0<=config["dropout"]<1 or not 0<config["min_learning_rate"]<=config["learning_rate"]
            or config["weight_decay"]<0 or config["gradient_clip_norm"]<=0 or config["warmup_epochs"]<0):
        raise ValueError("Invalid optimizer config")
    return config


def config_file(model):
    folder = "transformer" if model.startswith("transformer") else model
    name = "multi_v2.json" if model=="transformer_multi" else "single_v2.json" if model=="transformer_single" else "baseline_v2.json"
    return PROJECT_ROOT / "Trajectory" / folder / "configs" / name


def load_config(path=None, seed=None, model="transformer_single"):
    path = Path(path or config_file(model)).resolve()
    if not path.is_relative_to(PROJECT_ROOT / "Trajectory"):
        raise ValueError("Config must be inside Project1/Trajectory")
    config = json.loads(path.read_text())
    if seed is not None:
        config["seed"] = seed
    validate_config(config)
    return config


def build_model(config):
    validate_config(config)
    if config["model"] in ("GRU","LSTM"):
        return RecurrentPredictor(config["model"], config["hidden_size"], config["dropout"])
    arguments = {key:config[key] for key in ("width","heads","feedforward","temporal_layers","agent_layers","dropout")}
    return (MultiTrajectoryTransformer if config["mode"]=="multi" else SingleTrajectoryTransformer)(**arguments)


def learning_rate_for_epoch(config, epoch):
    warmup = config["warmup_epochs"]
    if warmup and epoch<=warmup:
        return config["learning_rate"]*epoch/warmup
    progress = min(1., max(0., (epoch-warmup)/max(1,config["max_epochs"]-warmup)))
    return config["min_learning_rate"] + .5*(config["learning_rate"]-config["min_learning_rate"])*(1+math.cos(math.pi*progress))


def cv_predict(history):
    if history.ndim != 3 or history.shape[1:] != (7,2) or not np.isfinite(history).all():
        raise ValueError("CV requires finite [N,7,2] histories")
    centered = HISTORY_OFFSETS_S-HISTORY_OFFSETS_S.mean()
    velocity = np.einsum("t,ntc->nc",centered,history.astype(np.float64))/np.dot(centered,centered)
    return (velocity[:,None]*FUTURE_OFFSETS_S[None,:,None]).astype(np.float32)


def predict_dataset(model, dataset, device, batch_size):
    loader = DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=0,pin_memory=device.type=="cuda")
    model.eval()
    chunks = []
    with torch.inference_mode():
        for inputs, _ in loader:
            output = model(to_device(inputs,device))
            chunks.append({k:v.cpu().numpy() for k,v in output.items()} if isinstance(output,dict) else output.cpu().numpy())
    if isinstance(chunks[0],dict):
        return {key:np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
    return np.concatenate(chunks)


def make_run_dir(model, seed, smoke):
    folder = "transformer" if model.startswith("transformer") else model
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = PROJECT_ROOT/"Trajectory"/folder/"runs"/f"v2_{'smoke' if smoke else 'formal'}_{model}_{stamp}_seed{seed}"
    path.mkdir(parents=True,exist_ok=False)
    return path


def save_predictions(path, dataset, output, config, checkpoint=None):
    fields = dict(dataset.metadata)
    fields.update(sample_id=dataset.sample_id,scene_name=dataset.scene_name,instance_token=dataset.instance_token,
                  sample_token=dataset.sample_token,agent_type=dataset.inputs["agent_type"],target_history_xy=dataset.inputs["target_history_xy"],
                  ground_truth_xy=dataset.future,future_offsets_s=FUTURE_OFFSETS_S,coordinate_frame=np.asarray(FRAME),
                  schema_version=np.asarray(SCHEMA_VERSION),model_version=np.asarray(config["model_version"]),
                  checkpoint_sha256=np.asarray(sha256(checkpoint) if checkpoint is not None else "CV-no-checkpoint"))
    if isinstance(output,dict):
        fields.update(output)
        fields["top1_mode_index"] = output["mode_probabilities"].argmax(1)
    else:
        fields["prediction_xy"] = output
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream,**fields)
    os.replace(temporary,path)


def run(model="transformer_single", smoke=False, config_path=None, seed=None, limit=None, max_batches=None, epochs=None):
    config = load_config(config_path,seed,model)
    if config["model"] != model:
        raise ValueError("Entry point and config model differ")
    if not smoke and (limit is not None or max_batches is not None or epochs is not None):
        raise ValueError("Partial/CPU debugging overrides are restricted to smoke runs")
    if any(value is not None and value <= 0 for value in (limit, max_batches, epochs)):
        raise ValueError("Smoke limits and counts must be positive")
    if model != "CV" and not smoke and not torch.cuda.is_available():
        raise RuntimeError("Formal v2 neural training requires CUDA; use --smoke for CPU validation")
    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = TrajectoryDataset("mini" if smoke else "development_train",limit=limit)
    validation = train if smoke else TrajectoryDataset("internal_val")
    run_dir = make_run_dir(model,config["seed"],smoke)
    write_json(run_dir/"config.json",config)
    sources = list(Path(__file__).parent.glob("*.py")) + [Path(__file__).parents[1] / "common/training_v1.py"]
    info = {"status":"running","schema_version":2,"model":model,"model_version":config["model_version"],
            "variant_id":config["variant_id"],"seed":config["seed"],"device":str(device),"smoke":smoke,
            "torch_version":str(torch.__version__),"train_split":train.split,"validation_split":validation.split,
            "train_scenes":train.scene_count,"validation_scenes":validation.scene_count,
            "train_samples":len(train),"validation_samples":len(validation),
            "train_sample_ids_sha256":train.sample_ids_sha256,"validation_sample_ids_sha256":validation.sample_ids_sha256,
            "data_manifest_sha256":sha256(FROZEN_MANIFEST),"preprocessing_config_sha256":sha256(MANIFEST_ROOT/"preprocessing_config.json"),
            "source_sha256":source_hashes(sources),"validation_policy":"natural_frequency_no_holdout_access",
            "smoke_overrides":{"limit":limit,"max_batches":max_batches,"epochs":epochs} if smoke else None}
    write_json(run_dir/"run.json",info)
    for source in sources:
        snapshot=run_dir/"sources"/source.relative_to(PROJECT_ROOT)
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(source.read_bytes())
    try:
        if model=="CV":
            output=cv_predict(validation.inputs["target_history_xy"])
            metrics=evaluate(output,validation.future,validation.inputs["target_history_xy"],validation.inputs["agent_type"])
            info["parameter_count"]=0
        else:
            network=build_model(config).to(device)
            info["parameter_count"]=sum(p.numel() for p in network.parameters() if p.requires_grad)
            optimizer=torch.optim.AdamW(network.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
            loader=training_loader(train,config["batch_size"],config["seed"],device)
            best_key=None
            stale=0
            maximum=(epochs or 1) if smoke else config["max_epochs"]
            history_path=run_dir/"epochs.jsonl"
            for epoch in range(1,maximum+1):
                network.train()
                lr=learning_rate_for_epoch(config,epoch)
                for group in optimizer.param_groups:
                    group["lr"]=lr
                total=count=0
                for batch_index,(inputs,future) in enumerate(loader):
                    optimizer.zero_grad(set_to_none=True)
                    future=future.to(device)
                    output=network(to_device(inputs,device))
                    loss=(multimodal_loss(output,future,config["probability_loss_weight"])["loss"] if config["mode"]=="multi"
                          else torch.linalg.vector_norm(output-future,dim=-1).mean())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite v2 training loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(network.parameters(),config["gradient_clip_norm"])
                    optimizer.step()
                    total+=float(loss.detach())*len(future)
                    count+=len(future)
                    if max_batches is not None and batch_index+1>=max_batches:
                        break
                output=predict_dataset(network,validation,device,config["batch_size"])
                metrics=evaluate(output,validation.future,validation.inputs["target_history_xy"],validation.inputs["agent_type"])
                key=selection_key(metrics,config["mode"],config["config_index"],epoch)
                row={"epoch":epoch,"train_loss":total/count,"learning_rate":lr,
                     "validation_macro_ade_m":metrics["top1_macro_ade_m"],
                     "validation_macro_minade_6_m":metrics["selection_macro_minade_6_m"],
                     "validation_macro_fde_m":metrics["macro"]["top1_fde_m"],
                     "validation_macro_minfde_6_m":metrics["macro"]["minfde_6_m"],"selection_key":list(key)}
                with history_path.open("a") as stream:
                    stream.write(json.dumps(row)+"\n")
                print(f"v2 {model} {config['variant_id']} epoch {epoch}: loss={total/count:.5f}, macro_ADE={metrics['top1_macro_ade_m']:.5f}, macro_minADE={metrics['selection_macro_minade_6_m']:.5f}",flush=True)
                if best_key is None or key<best_key:
                    best_key,best_epoch,stale=key,epoch,0
                    temporary=run_dir/"best.pt.tmp"
                    torch.save({"model_state":network.state_dict(),"config":config,"epoch":epoch,
                                "selection_key":list(key),"schema_version":2},temporary)
                    os.replace(temporary,run_dir/"best.pt")
                else:
                    stale+=1
                    if stale>=config["early_stop_patience"]:
                        break
            checkpoint=torch.load(run_dir/"best.pt",map_location=device,weights_only=True)
            network.load_state_dict(checkpoint["model_state"],strict=True)
            output=predict_dataset(network,validation,device,config["batch_size"])
            metrics=evaluate(output,validation.future,validation.inputs["target_history_xy"],validation.inputs["agent_type"])
            metrics.update(best_epoch=best_epoch,epochs_ran=epoch,selection_key=list(best_key))
            info["checkpoint_sha256"]=sha256(run_dir/"best.pt")
        metrics["parameter_count"]=info["parameter_count"]
        write_json(run_dir/"metrics.json",metrics)
        save_predictions(run_dir/"predictions.npz",validation,output,config,run_dir/"best.pt" if model!="CV" else None)
        info["prediction_sha256"]=sha256(run_dir/"predictions.npz")
        info["status"]="complete"
        write_json(run_dir/"run.json",info)
        from .reporting import generate_run_output
        generate_run_output(run_dir,validation)
        print(f"Completed {'CPU/GPU smoke only' if smoke else 'formal internal-validation'} run: {run_dir}",flush=True)
        return run_dir
    except Exception as error:
        info.update(status="failed",error_type=type(error).__name__,error=str(error))
        write_json(run_dir/"run.json",info)
        raise


def cli(model="transformer_single"):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default=model,choices=("CV","GRU","LSTM","transformer_single","transformer_multi"))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--config",type=Path)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--max-batches",type=int)
    parser.add_argument("--epochs",type=int)
    args=parser.parse_args()
    run(args.model,args.smoke,args.config,args.seed,args.limit,args.max_batches,args.epochs)


if __name__=="__main__":
    cli()
