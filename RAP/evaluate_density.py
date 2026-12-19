"""Evaluate frozen v2 predictions offline; never imports/modifies the planner."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import platform
import shutil
import time
from zoneinfo import ZoneInfo

import numpy as np
import scipy

from .archive import PROJECT_ROOT, project_path, read_json, selected_source, sha256
from .density_metrics import DensityConfig, METRICS, evaluate_density, summarize
from Trajectory.v2.contract import FUTURE_OFFSETS_S, SEEDS
from Trajectory.v2.training import cv_predict


DEFAULT_CONFIG = PROJECT_ROOT/"RAP/configs/density_v1.json"
LABELS = {"current": "Current Risk", "cv": "CV Risk",
          "top1": "Transformer Top-1 Risk", "multimodal": "Multi-modal Risk"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(rows):
    lines = ["| method | "+" | ".join(METRICS)+" |",
             "| --- | "+" | ".join(["---:"]*len(METRICS))+" |"]
    for row in rows:
        values = ["not reached" if row[k] is None else f"{row[k]:.6f}" for k in METRICS]
        lines.append("| "+row["method"]+" | "+" | ".join(values)+" |")
    return "\n".join(lines)


def offline_labels(source, data, limit=None):
    """Explicit offline-only label read; prediction-only archive loader stays intact."""
    with np.load(PROJECT_ROOT/source["run_dir"]/"predictions.npz", allow_pickle=False) as archive:
        history = archive["target_history_xy"].copy()
        truth = archive["ground_truth_xy"].copy()
        if not np.array_equal(archive["sample_id"], data["sample_id"]):
            raise ValueError("Offline label IDs disagree with predictions")
    n = len(data["sample_id"])
    if (history.shape != (n, 7, 2) or truth.shape != (n, 10, 2)
            or not np.isfinite(history).all() or not np.isfinite(truth).all()
            or not np.allclose(history[:, -1], 0, rtol=0, atol=1e-5)
            or not np.array_equal(data["future_offsets_s"], FUTURE_OFFSETS_S)):
        raise ValueError("Offline truth/history contract mismatch")
    return history[:limit], truth[:limit]


def method_forecasts(data, history, count):
    paths = data["trajectories_xy"][:count]
    probabilities = data["mode_probabilities"][:count]
    top = probabilities.argmax(1)
    # No truth argument: selecting a mode cannot use future labels.
    return {"current": (np.zeros((count, 1, 10, 2)), np.ones((count, 1))),
            "cv": (cv_predict(history)[:, None], np.ones((count, 1))),
            "top1": (paths[np.arange(count), top][:, None], np.ones((count, 1))),
            "multimodal": (paths, probabilities)}


def aggregate(rows):
    output = []
    for group in ("overall", "vehicle", "pedestrian", "macro_vehicle_pedestrian"):
        for method in LABELS.values():
            chosen = [r for r in rows if r["group"] == group and r["method"] == method]
            entry = {"group": group, "method": method, "model_seeds": len(chosen),
                     "independent_model_evaluations": 1 if method in (LABELS["current"], LABELS["cv"]) else len(chosen)}
            for key in METRICS:
                values = [r[key] for r in chosen]
                complete = all(v is not None for v in values)
                entry[key] = float(np.mean(values)) if complete else None
                entry[key+"_sd"] = float(np.std(values, ddof=1)) if complete and len(values) > 1 else None
            output.append(entry)
    return output


def run(config_path=DEFAULT_CONFIG, seeds=SEEDS, max_samples=None):
    config_path = project_path(config_path)
    config = DensityConfig(**read_json(config_path))
    if (not seeds or len(set(seeds)) != len(seeds) or any(s not in SEEDS for s in seeds)
            or (max_samples is not None and max_samples < 1)):
        raise ValueError("Expected unique frozen seeds and positive sample limit")
    started = time.perf_counter()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    output = project_path("RAP/output")/f"density_v1_{'smoke_' if max_samples else ''}{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/"sources"
    snapshot.mkdir()
    sources = ("RAP/density_metrics.py", "RAP/evaluate_density.py", "RAP/verify_density.py",
               "RAP/tests/test_density_metrics.py", "RAP/configs/density_v1.json")
    hashes = {}
    for name in sources:
        source = PROJECT_ROOT/name
        hashes[name] = sha256(source)
        target = snapshot/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(config_path, output/"config.json")
    manifest = {"status": "running", "protocol": config.protocol, "config": asdict(config),
                "config_sha256": sha256(config_path), "source_sha256": hashes,
                "split": "internal_val", "official_holdout_evaluated": False,
                "smoke": max_samples is not None, "model_seeds": list(seeds), "sources": [],
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "scipy": scipy.__version__, "platform": platform.platform(), "device": "CPU"},
                "semantics": "single-target position density m^-2; not footprint risk or collision probability",
                "temperature": 1., "bandwidth_fitted": False,
                "probability_handling": "archived ratios unchanged; normalize float32 sum roundoff only",
                "hdr_definition": "cell-centre density sorted descending, stable row-major ties; include crossing cell; normalize inside-grid mass",
                "grid_nll_definition": "mean -log(max(raw density at GT cell centre, configured density floor)); outside GT uses floor; no cell-area multiplication",
                "area_definition": "fixed top-area fraction needed for configured empirical recall; configured search range/step; null if unreached; descriptive evaluation statistic, not calibrated HDR95",
                "boundary": "grid [min,max) per axis, cell centres; outside GT retained as miss in every recall denominator and floor NLL",
                "aggregation": "window/time pooled overall and per type; vehicle/pedestrian equal macro; then model-seed mean/sample SD; no independent-repeat claim for baselines",
                "methods": {"current": "one mean at current local origin",
                            "cv": "v2 seven-history-point least-squares velocity extrapolation",
                            "top1": "highest-probability whole mode, unit weight",
                            "multimodal": "all six modes, original probability ratios"}}
    write_json(output/"manifest.json", manifest)
    rows, baseline_scores, reference = [], {}, None
    try:
        for seed in seeds:
            print(f"Loading frozen seed {seed}", flush=True)
            source, data = selected_source(seed)
            history, truth = offline_labels(source, data, max_samples)
            count = len(truth)
            identity = {k: data[k][:count] for k in ("sample_id", "scene_name", "agent_type")}
            identity.update(history=history, truth=truth)
            if reference is None:
                reference = identity
                np.savez_compressed(output/"samples.npz", **identity, future_offsets_s=FUTURE_OFFSETS_S)
            elif any(not np.array_equal(reference[k], v) for k, v in identity.items()):
                raise ValueError("Seed populations/history/truth must be identical")
            folder = output/f"seed_{seed}"
            folder.mkdir()
            seed_rows = []
            for method, (paths, weights) in method_forecasts(data, history, count).items():
                tick = time.perf_counter()
                reused = method in baseline_scores
                if reused:
                    scores = baseline_scores[method]
                else:
                    print(f"Seed {seed} / {method}: {count} windows", flush=True)
                    scores = evaluate_density(paths, weights, truth, FUTURE_OFFSETS_S, config,
                        lambda done, total: print(f"  {method}: {done}/{total} positions", flush=True))
                    if method in ("current", "cv"):
                        baseline_scores[method] = scores
                np.savez_compressed(folder/f"{method}_positions.npz", **scores)
                grouped = {}
                for group, mask in (("overall", None), ("vehicle", identity["agent_type"] == 0),
                                    ("pedestrian", identity["agent_type"] == 1)):
                    grouped[group] = summarize(scores, config, mask)
                    row = {"model_seed": seed, "group": group, "method": LABELS[method], **grouped[group]}
                    rows.append(row)
                    seed_rows.append(row)
                macro = {key: None if any(grouped[g][key] is None for g in ("vehicle", "pedestrian"))
                         else float(np.mean([grouped[g][key] for g in ("vehicle", "pedestrian")])) for key in METRICS}
                rows.append({"model_seed": seed, "group": "macro_vehicle_pedestrian", "method": LABELS[method], **macro})
                per_time = [summarize({k: v[:, j:j+1] for k, v in scores.items()}, config)
                            for j in range(len(FUTURE_OFFSETS_S))]
                write_json(folder/f"{method}_diagnostics.json", {"baseline_reused": reused,
                    "elapsed_seconds": time.perf_counter()-tick, "groups": grouped, "by_time": per_time})
            write_json(folder/"risk_comparison.json", seed_rows)
            write_csv(folder/"risk_comparison.csv", [r for r in seed_rows if r["group"] == "overall"])
            manifest["sources"].append(source)
            write_json(output/"manifest.json", manifest)
        summary = aggregate(rows)
        write_json(output/"per_seed.json", rows)
        write_json(output/"aggregate.json", summary)
        write_csv(output/"aggregate.csv", summary)
        primary = [{"method": r["method"], **{k: r[k] for k in METRICS}}
                   for r in summary if r["group"] == "overall"]
        write_csv(output/"risk_comparison.csv", primary)
        (output/"risk_comparison.md").write_text("# Risk Comparison\n\n"+table(primary)+"\n", encoding="utf-8")
        report = ["# Project1 RAP 位置密度评价", "", "状态：内部验证；不是官方留出测试。", "",
                  f"冻结种子：{list(seeds)}；每种子{len(reference['sample_id']):,}窗口、10个未来时刻。",
                  f"车辆{int((reference['agent_type']==0).sum()):,}窗口，行人{int((reference['agent_type']==1).sum()):,}窗口。",
                  "模型、核宽度、模式概率温度均未拟合或调整；不预设方法排名。", "",
                  "总体表（自然样本频率、十时刻等权，再对模型种子取均值）：", "", table(primary), "",
                  "车辆/行人等权宏平均表（每类先独立算指标，包括面积，再等权平均）：", "",
                  table([r for r in summary if r["group"] == "macro_vehicle_pedestrian"]), "",
                  "完整分类型、三种子标准差见aggregate.csv；逐时域/出界/网格外质量见seed目录诊断文件。",
                  "HDR列是5%/10%/20%网格内概率质量区域的经验命中率，不是固定面积召回，也不代表碰撞概率校准。",
                  "Grid NLL使用GT网格单元中心的原始位置密度（m^-2），不乘单元面积；网格外GT使用密度下限并计为未命中。",
                  f"Area@95Recall是达到经验95%召回所需的固定最高密度面积比例；搜索{config.area_search_step:.1%}至{config.area_search_max:.1%}，未达到记not reached/null。",
                  f"网格面积{config.cells*config.resolution_m**2:g}m²；实际单元取整面积另见诊断文件。不是95%质量HDR面积，此量不反向调整模型/带宽。",
                  "Current/CV不依赖模型种子，复用同一份结果；其重复值不是三次独立实验。",
                  "这套离线密度评价不改变在线RiskField、DWA、旧风险图和冻结模型。", "",
                  "独立逐栅格排序核验：python -m RAP.verify_density --run RAP/output/<本目录>"]
        if max_samples:
            report.insert(2, "**SMOKE：仅流程验证，不作为全量论文结果。**\n")
        (output/"REPORT.md").write_text("\n".join(report)+"\n", encoding="utf-8")
        manifest.update(status="complete", elapsed_seconds=time.perf_counter()-started,
                        windows=len(reference["sample_id"]), positions=len(reference["sample_id"])*10)
        manifest["artifacts_sha256"] = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*"))
                                          if p.is_file() and p.name != "manifest.json"}
        write_json(output/"manifest.json", manifest)
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc))
        write_json(output/"manifest.json", manifest)
        raise
    print(f"OUTPUT={output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--max-samples", type=int, help="Smoke only: first N archive windows")
    args = parser.parse_args()
    run(args.config, args.model_seeds, args.max_samples)
