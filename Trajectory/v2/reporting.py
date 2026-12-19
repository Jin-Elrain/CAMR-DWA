"""Independent v2 per-run plots, common sample selection and honest comparison tables."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from Trajectory.common.artifacts import write_json, sha256
from .contract import PROJECT_ROOT, REPORT_ROOT, FUTURE_OFFSETS_S, MOVING_DISPLACEMENT_M, SEEDS
from .dataset import TrajectoryDataset
from .metrics import evaluate, GROUPS


def plot_selection(dataset):
    """Eight examples chosen without using any prediction errors."""
    rng=np.random.default_rng(SEEDS[0])
    moving=np.linalg.norm(dataset.inputs["target_history_xy"][:,-1]-dataset.inputs["target_history_xy"][:,0],axis=-1)>=MOVING_DISPLACEMENT_M
    selected=[]
    used_scenes=set()
    for kind in (0,1):
        for motion in (True,False):
            candidates=np.flatnonzero((dataset.inputs["agent_type"]==kind)&(moving==motion))
            candidates=sorted(candidates,key=lambda i:str(dataset.sample_id[i]))
            order=rng.permutation(candidates)
            group=[]
            for require_new_scene in (True,False):
                for i in order:
                    i=int(i)
                    if i in group or require_new_scene and str(dataset.scene_name[i]) in used_scenes:
                        continue
                    group.append(i); used_scenes.add(str(dataset.scene_name[i]))
                    if len(group)==2:
                        break
                if len(group)==2:
                    break
            selected.extend(group)
    return selected


MODE_COLORS = ("#9467bd", "#b28ad7", "#ce9ac9", "#e59cab", "#f5b7a1", "#ffd08a")


def draw_trajectory_panel(ax, history, future, paths, probabilities, title="", neighbors=None):
    """Reference style: observed blue, truth green, pastel modes, probability Top-1."""
    visible=[history, future, paths.reshape(-1, 2)]
    if neighbors is not None:
        for neighbor in neighbors:
            ax.plot(neighbor[:,0],neighbor[:,1],color=".75",alpha=.5,linewidth=1.,zorder=1)
            visible.append(neighbor)
    ax.plot(history[:,0],history[:,1],"o-",color="#1f77b4",label="history",linewidth=2.,markersize=5,zorder=4)
    ax.plot(future[:,0],future[:,1],"o-",color="#2ca02c",label="ground truth",linewidth=2.,markersize=5,zorder=4)
    top=int(probabilities.argmax())
    for k,path in enumerate(paths):
        best=k==top
        ax.plot(path[:,0],path[:,1],linestyle="-" if best else "--",marker="o" if best else None,
                color=MODE_COLORS[k],alpha=.65 if best else .48,linewidth=2. if best else 1.4,
                markersize=5 if best else 0,zorder=5 if best else 2,
                label=f"k{k}: {probabilities[k]:.2f}" if len(paths)>1 else "prediction")
    ax.scatter([0.],[0.],s=70,facecolors="white",edgecolors="black",linewidths=1.4,label="current",zorder=6)
    if len(paths)>1:
        text="\n".join(f"k{k}: {probabilities[k]:.2f}{' *' if k==top else ''}" for k in range(len(paths)))
        ax.text(.02,.98,text,transform=ax.transAxes,va="top",ha="left",fontsize=9,
                bbox={"facecolor":"white","edgecolor":".75","alpha":.85,"boxstyle":"square,pad=.3"},zorder=7)
    all_points=np.concatenate(visible)
    low, high=all_points.min(0),all_points.max(0)
    centre=(low+high)/2
    span=max(float((high-low).max()),2.)*1.18
    ax.set(xlim=(centre[0]-span/2,centre[0]+span/2),ylim=(centre[1]-span/2,centre[1]+span/2),
           xlabel="Relative X (m)",ylabel="Relative Y (m)",title=title)
    ax.set_aspect("equal",adjustable="box"); ax.grid(alpha=.3); ax.legend(loc="upper right",fontsize=8,framealpha=.9)
    return top


def overview_indices(selected, records):
    """Six panels from the same frozen examples, retaining every represented group."""
    chosen=[]; seen=set()
    for index,record in zip(selected,records):
        if record["group"] not in seen:
            chosen.append(index); seen.add(record["group"])
    moving=[index for index,record in zip(selected,records) if record["moving"]]
    for index in moving + selected:
        if len(chosen)>=6:
            break
        if index not in chosen:
            chosen.append(index)
    return chosen[:6]


def generate_run_output(folder, dataset=None):
    folder=Path(folder).resolve()
    info=json.loads((folder/"run.json").read_text())
    if info.get("schema_version")!=2 or info.get("status")!="complete":
        raise ValueError("Only completed v2 runs may be reported")
    dataset=dataset or TrajectoryDataset(info["validation_split"])
    with np.load(folder/"predictions.npz",allow_pickle=False) as archive:
        if not np.array_equal(archive["sample_id"],dataset.sample_id) or not np.array_equal(archive["ground_truth_xy"],dataset.future):
            raise AssertionError("Report population or labels changed")
        output=({field:archive[field].copy() for field in ("trajectories_xy","mode_logits","mode_probabilities")}
                if "trajectories_xy" in archive.files else archive["prediction_xy"].copy())
    metrics=evaluate(output,dataset.future,dataset.inputs["target_history_xy"],dataset.inputs["agent_type"])
    saved=json.loads((folder/"metrics.json").read_text())
    for group in (*GROUPS,"macro"):
        if saved[group]!=metrics[group]:
            raise AssertionError("Stored metrics changed before reporting")
    destination=folder.parent.parent/"output/v2"/folder.name
    destination.mkdir(parents=True,exist_ok=True)
    write_json(destination/"metrics.json",saved)
    selected=plot_selection(dataset)
    records=[]
    for i in selected:
        kind=int(dataset.inputs["agent_type"][i])
        moving=bool(np.linalg.norm(dataset.inputs["target_history_xy"][i,-1]-dataset.inputs["target_history_xy"][i,0])>=MOVING_DISPLACEMENT_M)
        records.append({"sample_id":str(dataset.sample_id[i]),"scene_name":str(dataset.scene_name[i]),
                        "agent_type":kind,"moving":moving,
                        "group":f"{'vehicle' if kind==0 else 'pedestrian'}_{'moving' if moving else 'stationary'}"})
    selection={"seed":SEEDS[0],"split":dataset.split,"sample_ids_sha256":dataset.sample_ids_sha256,
               "rule":"two_per_class_and_motion_state_where_available_no_prediction_selection","samples":records}
    if dataset.split=="internal_val":
        selection_path=REPORT_ROOT/"plot_selection_internal_val.json"
        if selection_path.exists() and json.loads(selection_path.read_text())!=selection:
            raise AssertionError("Frozen v2 example selection changed")
        write_json(selection_path,selection)
    write_json(destination/"plot_selection.json",selection)
    paths=output["trajectories_xy"] if isinstance(output,dict) else output[:,None]
    probabilities=output["mode_probabilities"] if isinstance(output,dict) else np.ones((len(dataset),1))
    for i in selected:
        history=dataset.inputs["target_history_xy"][i]
        title=f"{'vehicle' if dataset.inputs['agent_type'][i]==0 else 'pedestrian'} | 3s history / 5s future"
        if info["smoke"]:
            title+=" | CPU smoke"
        for context in (False, True):
            fig,ax=plt.subplots(figsize=(6.4,6.4),layout="constrained")
            neighbors=dataset.inputs["neighbor_history_xy"][i][dataset.inputs["neighbor_mask"][i]] if context else None
            draw_trajectory_panel(ax,history,dataset.future[i],paths[i],probabilities[i],title,neighbors)
            prefix="trajectory_context" if context else "trajectory"
            fig.savefig(destination/f"{prefix}_{dataset.sample_id[i]}.png",dpi=150); plt.close(fig)
    if info["model"].startswith("transformer"):
        panels=overview_indices(selected,records)
        fig,axes=plt.subplots(2,3,figsize=(18,11),layout="constrained")
        for ax,i in zip(axes.flat,panels):
            draw_trajectory_panel(ax,dataset.inputs["target_history_xy"][i],dataset.future[i],paths[i],probabilities[i],
                                  "vehicle" if dataset.inputs["agent_type"][i]==0 else "pedestrian")
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        fig.suptitle(f"{'Multimodal' if paths.shape[1]>1 else 'Single-modal'} Transformer | K={paths.shape[1]} | agent frame (+y forward)"
                     + (" | CPU smoke, not formal accuracy" if info["smoke"] else ""),fontsize=15)
        fig.savefig(destination/"transformer_overview.png",dpi=150); plt.close(fig)
        write_json(destination/"overview_selection.json",{"sample_ids":[str(dataset.sample_id[i]) for i in panels],
                                                         "rule":"all_represented_groups_then_frozen_order_no_prediction_errors"})
    errors=np.linalg.norm(paths-dataset.future[:,None],axis=-1)
    top=probabilities.argmax(1)
    fig,ax=plt.subplots(figsize=(6.4,4),layout="constrained")
    ax.plot(FUTURE_OFFSETS_S,errors[np.arange(len(dataset)),top].mean(0),label="Probability Top-1")
    if paths.shape[1]>1:
        winner=errors.mean(-1).argmin(1)
        ax.plot(FUTURE_OFFSETS_S,errors[np.arange(len(dataset)),winner].mean(0),label="Whole-trajectory ADE matched candidate")
    ax.set(xlabel="Future time (s)",ylabel="Mean error (m)"); ax.legend(); ax.grid(alpha=.2)
    fig.savefig(destination/"error_over_time.png",dpi=130); plt.close(fig)
    if (folder/"epochs.jsonl").exists():
        rows=[json.loads(line) for line in (folder/"epochs.jsonl").read_text().splitlines()]
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        marker="o" if len(rows)<=3 else None
        axes[0].plot([r["epoch"] for r in rows],[r["train_loss"] for r in rows],marker=marker); axes[0].set(xlabel="Epoch",ylabel="Training loss (mixed units for multimodal)")
        for field,label in (("validation_macro_ade_m","Top-1 ADE"),("validation_macro_minade_6_m","minADE")):
            axes[1].plot([r["epoch"] for r in rows],[r[field] for r in rows],label=label,marker=marker)
        axes[1].set(xlabel="Epoch",ylabel="Validation macro error (m)"); axes[1].legend()
        if len(rows)==1:
            for ax in axes:
                ax.set_xticks([rows[0]["epoch"]]); ax.set_xlim(rows[0]["epoch"]-.5, rows[0]["epoch"]+.5)
        fig.savefig(destination/"training_curve.png",dpi=130); plt.close(fig)
    lines=[f"# v2 {info['model']} 预测报告","", "CPU/GPU smoke 验证，不能作为正式精度证据。" if info["smoke"] else "完整内部验证结果；官方验证未参与选模。",
           "", "历史3s/7点，未来5s/10点；终点MR与整轨迹MR分别计算，严格大于2m才记miss。",
           "", "| 分组 | N | Top-1 ADE | Top-1 FDE | 终点MR@1 | 整轨迹MR@1 | minADE | minFDE | 终点MR@K | 整轨迹MR@K |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group in (*GROUPS,"macro"):
        row=metrics[group]
        values=[row.get("count","—")]+[row[field] for field in ("top1_ade_m","top1_fde_m","top1_endpoint_miss_rate_2","top1_path_miss_rate_2","minade_6_m","minfde_6_m","endpoint_miss_rate_2_6","path_miss_rate_2_6")]
        lines.append("| "+group+" | "+" | ".join("—" if v is None else f"{v:.5f}" if isinstance(v,float) else str(v) for v in values)+" |")
    if info["model"].startswith("transformer"):
        lines.extend(["", "Transformer参考样式总览：", "", "![Transformer overview](transformer_overview.png)", "",
                      "蓝色history、绿色ground truth、淡色候选；概率Top-1以圆点突出，左上角*标记。每个共同样本另有独立图与邻居context图。"])
    lines.extend(["","匹配标签NLL/Brier与模式诊断见metrics.json；这些标签不代表真实意图，也不证明概率校准。","",f"源运行：`{folder.relative_to(PROJECT_ROOT)}`。", ""])
    (destination/"README.md").write_text("\n".join(lines))
    write_json(destination/"generator.json",{"source_sha256":sha256(Path(__file__)),
                                           "purpose":"report rendering; numerical predictions/checkpoints remain as recorded"})
    write_json(destination/"artifacts.json",{p.name:sha256(p) for p in destination.iterdir() if p.is_file() and p.name!="artifacts.json"})
    return destination


def latest_formal(model):
    directory=PROJECT_ROOT/"Trajectory"/("transformer" if model.startswith("transformer") else model)/"runs"
    candidates=[]
    for folder in directory.glob("v2_formal_*"):
        info=json.loads((folder/"run.json").read_text())
        if info.get("status")=="complete" and info.get("model")==model and not info.get("smoke"):
            candidates.append(folder)
    if not candidates:
        raise FileNotFoundError(f"No completed v2 {model} formal run; legacy results are not substituted")
    return sorted(candidates)[-1]


def compare(include_multi=True):
    from .contract import SINGLE_SELECTION_PATH, SELECTION_PATH
    models=["CV","GRU","LSTM","transformer_single"]+(["transformer_multi"] if include_multi else [])
    rows={}; reference=None
    for model in models:
        if model.startswith("transformer"):
            selection_path=SELECTION_PATH if model.endswith("multi") else SINGLE_SELECTION_PATH
            if not selection_path.exists():
                raise FileNotFoundError(f"Missing frozen v2 selection: {selection_path}")
            selection=json.loads(selection_path.read_text())
            folder=PROJECT_ROOT/selection["selected_run_dir"]
        else:
            folder=latest_formal(model)
        info=json.loads((folder/"run.json").read_text())
        if info["validation_split"]!="internal_val" or info["smoke"] or info["status"]!="complete":
            raise ValueError("Only complete formal internal-validation results may be compared")
        with np.load(folder/"predictions.npz",allow_pickle=False) as data:
            current=[data[k].copy() for k in ("sample_id","agent_type","target_history_xy","ground_truth_xy")]
            if reference is not None and not all(np.array_equal(a,b) for a,b in zip(reference,current)):
                raise AssertionError("Comparison sample IDs, history, labels or types differ")
            reference=current
            output=({k:data[k].copy() for k in ("trajectories_xy","mode_logits","mode_probabilities")} if "trajectories_xy" in data else data["prediction_xy"].copy())
            metrics=evaluate(output,current[-1],current[-2],current[1])
        rows[model]={"run_dir":str(folder.relative_to(PROJECT_ROOT)),"metrics":metrics,"parameter_count":info["parameter_count"]}
    destination=REPORT_ROOT/("PREDICTION_COMPARISON" if include_multi else "SINGLE_TRAJECTORY_COMPARISON")
    write_json(destination.with_suffix(".json"),rows)
    lines=["# v2 内部验证预测对比","", "所有方法使用相同目标与输入窗口。minADE/minFDE为候选覆盖；Top-1由预测概率选择。旧6秒结果不混入本表。","",
           "| 模型 | K | 宏平均Top-1 ADE | 宏平均Top-1 FDE | 宏平均minADE | 宏平均minFDE | 宏平均终点MR@K | 宏平均整轨迹MR@K |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model,row in rows.items():
        m=row["metrics"]; macro=m["macro"]
        lines.append(f"| {model} | {m['num_modes']} | "+" | ".join(f"{macro[k]:.5f}" for k in ("top1_ade_m","top1_fde_m","minade_6_m","minfde_6_m","endpoint_miss_rate_2_6","path_miss_rate_2_6"))+" |")
    destination.with_suffix(".md").write_text("\n".join(lines)+"\n")
    return destination.with_suffix(".md")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    parser.add_argument("--compare",action="store_true")
    args=parser.parse_args()
    print(compare() if args.compare else generate_run_output(args.run))
