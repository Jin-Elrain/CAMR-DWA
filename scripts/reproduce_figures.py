#!/usr/bin/env python3
"""Recreate manuscript Figures 2--4 with the original layout and approved 10% font increase.

Data stay local: Figure 2 uses locally authorized nuScenes and a frozen checkpoint,
or an exact verified prediction archive. Figures 3--4 use a completed synthetic
navigation replay. No manuscript or original experimental file is written.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FACTOR = 1.10
# Fixed panel indices in the exact frozen, SHA-256-checked sample population.
FIGURE2_INDICES = (25125, 31164, 25034, 28111, 18545, 6604)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def fig2(args):
    from Trajectory.transformer import visualize_representative as v
    selected = json.loads(v.SELECTION.read_text())
    run = ROOT / selected["selected_run_dir"]
    info = json.loads((run/"run.json").read_text())
    if args.prediction_archive:
        if sha(args.prediction_archive) != info["prediction_sha256"]:
            raise ValueError("Original prediction archive SHA-256 mismatch")
        with np.load(args.prediction_archive, allow_pickle=False) as z:
            a = {k:z[k] for k in z.files}
        assert str(a["checkpoint_sha256"]) == selected["checkpoint_sha256"]
        mode = "verified_original_prediction_archive"
    else:
        if args.data_root is None:
            raise ValueError("Figure 2 requires --data-root or --prediction-archive")
        import torch
        from Trajectory.v2.dataset import TrajectoryDataset
        from Trajectory.v2.training import build_model, validate_config, predict_dataset
        from Trajectory.v2.contract import FRAME, FUTURE_OFFSETS_S
        from Trajectory.v2.frozen import frozen_run
        assert selected["selection_seed"] == 20260801
        selection, folder, config, run_info, hashes = frozen_run()
        assert folder == run
        assert hashes["checkpoint_sha256"] == selected["checkpoint_sha256"]
        ds=TrajectoryDataset("internal_val", data_root=args.data_root)
        assert len(ds)==33090 and ds.scene_count==140
        assert ds.sample_ids_sha256 == selected["sample_ids_sha256"]
        torch.set_num_threads(args.threads)
        device=torch.device(args.device)
        cfg=validate_config(config)
        ckpt=torch.load(run/"best.pt",map_location=device,weights_only=True)
        assert ckpt["config"]==cfg
        net=build_model(cfg).to(device)
        net.load_state_dict(ckpt["model_state"],strict=True)
        out=predict_dataset(net,ds,device,cfg["batch_size"])
        a=dict(sample_id=ds.sample_id,scene_name=ds.scene_name,instance_token=ds.instance_token,
               agent_type=ds.inputs["agent_type"],target_history_xy=ds.inputs["target_history_xy"],
               ground_truth_xy=ds.future,coordinate_frame=np.asarray(FRAME),
               future_offsets_s=FUTURE_OFFSETS_S,**out)
        a["top1_mode_index"]=out["mode_probabilities"].argmax(1)
        mode="fresh_frozen_checkpoint_inference"
    assert len(a["sample_id"])==33090
    # Do not reselect qualitative examples when platform-dependent floating
    # point rounding changes a ranking near the selection thresholds.
    # The 33,090-window sample hash fixes the mapping of indices to samples.
    m=v.analyze(a)
    ranked, _ = v.choose(a,m)
    if mode == "verified_original_prediction_archive":
        assert tuple(ranked)==FIGURE2_INDICES
    indices=list(FIGURE2_INDICES)
    records=[]
    for panel,(i,(kind, direction, title, title_zh)) in enumerate(zip(indices,v.CASES)):
        assert int(a["agent_type"][i])==kind
        r=dict(index=i,panel=chr(65+panel),title=title,title_zh=title_zh,
               sample_id=str(a["sample_id"][i]),scene_name=str(a["scene_name"][i]),
               instance_token=str(a["instance_token"][i]),agent_type=kind,
               mode_probabilities=a["mode_probabilities"][i].tolist())
        r.update({k:int(x[i]) if k in ("top","best") else float(x[i]) for k,x in m.items()})
        records.append(r)
    assert len({r["scene_name"] for r in records})==6
    plt.rcdefaults()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.unicode_minus":False,
                         "svg.fonttype":"path","savefig.facecolor":"white","pdf.fonttype":42})
    f=plt.figure(figsize=(18,11.8))
    grid=f.add_gridspec(2,3,left=.06,right=.975,bottom=.055,top=.93,hspace=.31,wspace=.23)
    for slot,r in zip(grid,records):
        v.panel(f,slot,a,r,False)
    # Only local audit evidence, potentially contains dataset identifiers.
    return f, {"source_mode":mode,"selection_indices":indices,"diagnostic_reranked_indices":ranked,"panels":records}


def checked_navigation(path):
    path = path.resolve()
    manifest=json.loads((path/"selected_manifest.json").read_text())
    assert manifest["protocol"]=="selected_navigation_release_v2"
    assert manifest["episode_count"]==2240
    for n,h in manifest["artifact_sha256"].items():
        p=Path(n)
        assert not p.is_absolute() and ".." not in p.parts
        assert sha(path/p)==h,n
    data=json.loads((path/"all_episodes.json").read_text())
    assert set(data)=={"straight","yield","left","right"}
    assert all(set(v)=={"selected"} and len(v["selected"])==560 for v in data.values())
    return path


def fig3(args):
    import RAP.visualize_paper as v
    nav=checked_navigation(args.navigation_run)
    # The original routine records paths relative to ROOT. The supplied replay
    # may be in another directory, so record relative to the verified run.
    v.NAV_ROOT=nav
    v.ROOT=nav
    with tempfile.TemporaryDirectory(prefix="camrdwa-fig3-") as td:
        items=v.navigation(Path(td))
        if args.audit_arrays:
            args.audit_arrays.mkdir(parents=True,exist_ok=True)
            import shutil
            for file in Path(td).glob("*.npz"):
                shutil.copyfile(file,args.audit_arrays/file.name)
    plt.rcdefaults()
    v.fonts("en")
    plt.rcParams.update({"pdf.fonttype":42})
    f,axs=plt.subplots(2,3,figsize=(18,11.5))
    f.subplots_adjust(left=.055,right=.91,bottom=.065,top=.93,hspace=.32,wspace=.23)
    for row,item in enumerate(items):
        for col,method in enumerate(v.METHODS):
            im=v.navigation_panel(axs[row,col],item,method,3*row+col,False)
    cax=f.add_axes([.932,.13,.012,.70])
    bar=f.colorbar(im,cax=cax,ticks=np.linspace(0,1,6))
    bar.set_label("Soft risk cost",labelpad=9)
    return f,{"source_mode":"verified_synthetic_navigation_replay",
              "cases":[{"case_id":it["case_id"],"motion":it["motion"],
                        "independent_geometry_max_error":it["reference_checks"],
                        "risk_cost_replay_absolute_error":it["replay_checks"]} for it in items]}


def fig4(args):
    import plot_figure4_layout as v
    nav=checked_navigation(args.navigation_run)
    data=json.loads((nav/"all_episodes.json").read_text())
    method_order=("original","current","top1","multimodal")
    motions=("straight","yield","left","right")
    strata=("crossing_vehicle","crossing_pedestrian","head_on_vehicle","head_on_pedestrian","multi_vehicle","multi_pedestrian","multi_mixed")
    all_selected=[r for phase in data.values() for r in phase["selected"]]
    assert len(all_selected)==2240
    groups={"motion":[data[m]["selected"] for m in motions],
            "composition":[[r for r in all_selected if r["stratum"]==s] for s in strata]}
    evidence={}
    for key, rows in groups.items():
        counts=[[sum(r["success"] for r in z if r["method"]==m) for m in method_order] for z in rows]
        totals=[[sum(r["method"]==m for r in z) for m in method_order] for z in rows]
        assert all(t==v.DATA[key]["denominators"] for t in totals)
        assert counts==v.DATA[key]["successes"],(key,counts)
        v.DATA[key]["successes"]=counts
        evidence[key]={"successes":counts,"denominators":totals,"groups":list(motions if key=="motion" else strata)}
    plt.rcdefaults()
    return v.build_figure("en"),{"source_mode":"verified_synthetic_navigation_replay","group_counts":evidence}


def nonempty_texts(fig):
    return [t for t in fig.findobj(match=Text) if t.get_visible() and t.get_text()]


def snapshot(fig):
    return {"axes_positions":[list(x.get_position().bounds) for x in fig.axes],
            "xlims":[list(x.get_xlim()) for x in fig.axes],
            "ylims":[list(x.get_ylim()) for x in fig.axes],
            "ticks":[[ax.get_xticks().tolist(),ax.get_yticks().tolist()] for ax in fig.axes],
            "texts":sorted(Counter(t.get_text() for t in nonempty_texts(fig)).items()),
            "legend_labels":[[t.get_text() for t in ax.legend_.get_texts()] if ax.legend_ is not None else [] for ax in fig.axes],
            "figure_legend_labels":[[t.get_text() for t in leg.get_texts()] for leg in fig.legends]}


def revise(n, fig, out, evidence):
    fig.canvas.draw()
    baseline=snapshot(fig)
    for ax in fig.axes:
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(FixedLocator(axis.get_majorticklocs()))
    fig.canvas.draw()
    assert baseline==snapshot(fig)
    fonts=[(t,t.get_fontsize()) for t in nonempty_texts(fig)]
    for t,size in fonts:
        t.set_fontsize(size*FACTOR)
    fig.canvas.draw()
    assert baseline==snapshot(fig), "Axes/ticks/text changed after font enlargement"
    assert all(np.isclose(t.get_fontsize(),size*FACTOR) for t,size in fonts)
    file=out/f"Figure_{n}.pdf"
    if file.exists(): raise FileExistsError(file)
    fig.savefig(file,dpi=600,facecolor="white",**({"bbox_inches":"tight","pad_inches":.06} if n==4 else {}))
    plt.close(fig)
    evidence.update(font_multiplier=FACTOR,original_axes_ticks_and_labels_preserved=True,
                    text_objects=len(fonts),pdf_sha256=sha(file))
    (out/f"Figure_{n}_audit.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(f"PASS Figure {n}: {file}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figures",nargs="+",type=int,choices=(2,3,4),default=[2,3,4])
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--data-root",type=Path)
    p.add_argument("--prediction-archive",type=Path,help="Optional exact original prediction NPZ; local authorized copy only")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--navigation-run",type=Path)
    p.add_argument("--audit-arrays",type=Path,help="Optional local synthetic Figure 3 audit matrices")
    args=p.parse_args()
    if any(n in args.figures for n in (3,4)) and args.navigation_run is None:
        p.error("--navigation-run is required for Figures 3/4")
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for n in args.figures:
        f,evidence=globals()[f"fig{n}"](args)
        revise(n,f,args.output_dir,evidence)

if __name__=="__main__":
    main()
