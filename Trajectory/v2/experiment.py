"""Shared nine-backbone search, 27 multi trials, and independent three-seed confirmation."""
import argparse
from datetime import datetime, timezone
import json
import statistics
from pathlib import Path
import torch
from Trajectory.common.artifacts import write_json, sha256
from .contract import PROJECT_ROOT, SEEDS, SELECTION_PATH, SINGLE_SELECTION_PATH, FRAME, MODEL_VERSION, SINGLE_VERSION
from .training import default_config, run
from .metrics import selection_key


def grid(model):
    results=[]
    for width,heads in ((192,6),(256,8),(384,8)):
        for layers in (1,2,3):
            for weight in ((.1,.5,1.) if model=="transformer_multi" else (.5,)):
                config=default_config(model)
                suffix=f"_M{int(weight*100):02d}" if model=="transformer_multi" else ""
                config.update(width=width,heads=heads,feedforward=4*width,temporal_layers=layers,agent_layers=layers,
                              probability_loss_weight=weight,config_index=len(results),variant_id=f"V2_W{width}_L{layers}{suffix}")
                results.append(config)
    return results


def write_configs():
    root=PROJECT_ROOT/"Trajectory/transformer/configs/v2_search"
    for model in ("transformer_single","transformer_multi"):
        for config in grid(model):
            write_json(root/f"{model}_{config['variant_id']}.json",config)
    return root


def completed_run(folder, model, config):
    folder=Path(folder)
    info=json.loads((folder/"run.json").read_text())
    saved=json.loads((folder/"config.json").read_text())
    if info["status"]!="complete" or info["smoke"] or info["model"]!=model or saved!=config:
        raise ValueError("Experiment ledger has an incomplete/incompatible run")
    if sha256(folder/"best.pt")!=info["checkpoint_sha256"] or sha256(folder/"predictions.npz")!=info["prediction_sha256"]:
        raise ValueError("Experiment artifacts changed")
    from .contract import FROZEN_MANIFEST, MANIFEST_ROOT
    if (info["data_manifest_sha256"] != sha256(FROZEN_MANIFEST)
            or info["preprocessing_config_sha256"] != sha256(MANIFEST_ROOT / "preprocessing_config.json")):
        raise ValueError("Experiment data contract changed")
    return json.loads((folder/"metrics.json").read_text())


def run_experiment(mode="both", resume=None):
    if not torch.cuda.is_available():
        raise RuntimeError("Formal v2 search requires CUDA; CPU validation never selects a formal model")
    config_root=write_configs()
    if resume:
        root=Path(resume).resolve()
        if not root.is_relative_to(PROJECT_ROOT/"Trajectory/transformer/experiments_v2"):
            raise ValueError("Resume ledger must be inside Project1 experiments_v2")
        ledger=json.loads((root/"ledger.json").read_text())
        if ledger["mode"]!=mode:
            raise ValueError("Resume mode differs from ledger")
    else:
        root=PROJECT_ROOT/"Trajectory/transformer/experiments_v2"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        ledger={"schema_version":2,"mode":mode,"status":"running","search_seed":SEEDS[0],"models":{},
                "selection_rule":"round(primary,4), Top1 macro ADE, macro FDE/minFDE, config index, epoch",
                "extra_multi_budget":"classification weights .1/.5/1 on the shared nine backbones"}
    models=["transformer_single","transformer_multi"] if mode=="both" else [f"transformer_{mode}"]
    ledger["status"]="running"
    write_json(root/"ledger.json",ledger)
    for model in models:
        record=ledger["models"].setdefault(model,{"trials":{},"confirmations":{}})
        for config in grid(model):
            variant=config["variant_id"]
            if variant not in record["trials"]:
                path=config_root/f"{model}_{variant}.json"
                try:
                    folder=run(model,config_path=path)
                except Exception as error:
                    ledger.update(status="failed",error=str(error),failed_variant=variant)
                    write_json(root/"ledger.json",ledger)
                    raise
                record["trials"][variant]=str(folder.relative_to(PROJECT_ROOT))
                write_json(root/"ledger.json",ledger)
            completed_run(PROJECT_ROOT/record["trials"][variant],model,config)
        candidates=[]
        for config in grid(model):
            folder=PROJECT_ROOT/record["trials"][config["variant_id"]]
            metrics=completed_run(folder,model,config)
            candidates.append((selection_key(metrics,config["mode"],config["config_index"],metrics["best_epoch"]),config,folder,metrics))
        _,chosen,folder,metrics=min(candidates,key=lambda item:item[0])
        record["selected_variant"]=chosen["variant_id"]
        record["confirmations"][str(SEEDS[0])]=str(folder.relative_to(PROJECT_ROOT))
        for seed in SEEDS[1:]:
            expected={**chosen,"seed":seed}
            if str(seed) not in record["confirmations"]:
                confirmation=run(model,config_path=config_root/f"{model}_{chosen['variant_id']}.json",seed=seed)
                record["confirmations"][str(seed)]=str(confirmation.relative_to(PROJECT_ROOT))
                write_json(root/"ledger.json",ledger)
            completed_run(PROJECT_ROOT/record["confirmations"][str(seed)],model,expected)
        info=json.loads((folder/"run.json").read_text())
        selection={"schema_version":2,"model_version":MODEL_VERSION if model.endswith("multi") else SINGLE_VERSION,
                   "coordinate_frame":FRAME,"num_modes":chosen["num_modes"],"selected_variant":chosen["variant_id"],
                   "selection_seed":SEEDS[0],"selected_run_dir":str(folder.relative_to(PROJECT_ROOT)),
                   "checkpoint_sha256":info["checkpoint_sha256"],"sample_ids_sha256":info["validation_sample_ids_sha256"],
                   "data_manifest_sha256":info["data_manifest_sha256"],"preprocessing_config_sha256":info["preprocessing_config_sha256"],
                   "confirmations":record["confirmations"],"experiment_ledger":str((root/"ledger.json").relative_to(PROJECT_ROOT)),
                   "search_trials":len(candidates),"selection_key":list(selection_key(metrics,chosen["mode"],chosen["config_index"],metrics["best_epoch"]))}
        write_json(SELECTION_PATH if model.endswith("multi") else SINGLE_SELECTION_PATH,selection)
        summary=[]
        for seed,relative in record["confirmations"].items():
            m=json.loads((PROJECT_ROOT/relative/"metrics.json").read_text())
            summary.append({"seed":int(seed),"macro":m["macro"],"run_dir":relative})
        report_root=(SELECTION_PATH if model.endswith("multi") else SINGLE_SELECTION_PATH).parent
        macro_mean={key:statistics.fmean(row["macro"][key] for row in summary) for key in summary[0]["macro"]}
        macro_sd={key:statistics.stdev(row["macro"][key] for row in summary) for key in summary[0]["macro"]}
        report={"search":record,"three_seed_results":summary,"macro_mean":macro_mean,"macro_sample_sd":macro_sd,
                "holdout_evaluated":False,"selection_seed_only":SEEDS[0],
                "confirmation_policy":"independent seeds; do not reselect architecture or loss"}
        write_json(report_root/"REPORT.json",report)
        lines=[f"# v2 {model} 共享骨干搜索与三种子复核","",f"选中 {chosen['variant_id']}；K={chosen['num_modes']}；按种子{SEEDS[0]}的内部验证结果选参，复核种子不重新选参。","",
               "| 配置 | 宏平均minADE | 宏平均Top-1 ADE | 宏平均minFDE | 分类权重 |","| --- | ---: | ---: | ---: | ---: |"]
        for _,c,trial,m in candidates:
            lines.append(f"| {c['variant_id']} | {m['macro']['minade_6_m']:.5f} | {m['macro']['top1_ade_m']:.5f} | {m['macro']['minfde_6_m']:.5f} | {c['probability_loss_weight'] if model.endswith('multi') else '—'} |")
        lines.extend(["","| 复核种子 | 宏平均Top-1 ADE | 宏平均minADE |","| --- | ---: | ---: |"])
        for row in summary:
            lines.append(f"| {row['seed']} | {row['macro']['top1_ade_m']:.5f} | {row['macro']['minade_6_m']:.5f} |")
        lines.extend(["",f"Top-1 ADE：{macro_mean['top1_ade_m']:.5f} ± {macro_sd['top1_ade_m']:.5f} m（样本标准差）。",
                      f"minADE：{macro_mean['minade_6_m']:.5f} ± {macro_sd['minade_6_m']:.5f} m。","",
                      "官方验证未参与；多模态覆盖与Top-1分别报告，不预设排名。全部运行与概率诊断见REPORT.json。",""])
        (report_root/"REPORT.md").write_text("\n".join(lines))
    ledger["status"]="complete"
    write_json(root/"ledger.json",ledger)
    return root


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("single","multi","both"),default="both")
    parser.add_argument("--write-configs",action="store_true")
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    print(write_configs() if args.write_configs else run_experiment(args.mode,args.resume))
