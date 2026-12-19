"""Render reproducible, explicitly curated examples from the frozen v2 K=6 run.

Run from Project1: python -m Trajectory.transformer.visualize_representative
No inference, training, smoothing, or changes to the frozen reporting selection.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SELECTION = ROOT / "Trajectory/transformer/multimodal_v2/selection.json"
COLORS = dict(history="#25649A", truth="#218557", top="#D46A36", other="#ADB4C4")
CASES = [
    (0, -1, "Vehicle · negative-X bend", "车辆：负X方向弯曲"),
    (0, 1, "Vehicle · positive-X bend", "车辆：正X方向弯曲"),
    (0, 0, "Vehicle · longitudinal alternatives", "车辆：纵向运动差异"),
    (1, -1, "Pedestrian · negative-X bend", "行人：负X方向弯曲"),
    (1, 1, "Pedestrian · positive-X bend", "行人：正X方向弯曲"),
    (1, 0, "Pedestrian · longitudinal alternatives", "行人：纵向运动差异"),
]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def analyze(a):
    h, y, z, p = (a[k] for k in ("target_history_xy", "ground_truth_xy", "trajectories_xy", "mode_probabilities"))
    n = len(y)
    assert h.shape == (n, 7, 2) and z.shape == (n, 6, 10, 2)
    assert y.shape == (n, 10, 2) and p.shape == (n, 6)
    assert all(np.isfinite(v).all() for v in (h, y, z, p))
    assert np.allclose(h[:, -1], 0, atol=1e-5)
    assert np.allclose(p.sum(1), 1, atol=1e-5) and (p >= 0).all()
    assert str(a["coordinate_frame"]) == "target_agent_y_forward_meters"
    assert np.allclose(a["future_offsets_s"], np.arange(1, 11) * .5)
    error = np.linalg.norm(z - y[:, None], axis=-1)
    ade = error.mean(-1)
    ii = np.arange(n)
    top, best = p.argmax(1), ade.argmin(1)
    assert np.array_equal(top, a["top1_mode_index"])
    distance = np.linalg.norm(y[:, -1], axis=1)
    return dict(
        top=top, best=best, top_ade=ade[ii, top], best_ade=ade[ii, best],
        top_fde=error[ii, top, -1], matched_fde=error[ii, best, -1],
        min_fde=error[:, :, -1].min(1), best_probability=p[ii, best],
        top_probability=p[ii, top], gain=ade[ii, top] - ade[ii, best],
        history_displacement=np.linalg.norm(h[:, -1] - h[:, 0], axis=1),
        future_displacement=distance,
        lateral_ratio=np.divide(y[:, -1, 0], distance, out=np.zeros(n), where=distance > 1e-6),
        terminal_angle_deg=np.degrees(np.arctan2(y[:, -1, 0] - y[:, -3, 0], y[:, -1, 1] - y[:, -3, 1])),
        separation=np.linalg.norm(z[ii, top, -1] - z[ii, best, -1], axis=1),
    )


def choose(a, m):
    selected, scenes, records = [], set(), []
    for kind, direction, title, title_zh in CASES:
        mask = ((a["agent_type"] == kind) & (m["history_displacement"] >= .75)
                & (m["top"] != m["best"]) & (m["best_probability"] >= .08)
                & (m["best_ade"] < (.8 if kind == 0 else .3))
                & (m["matched_fde"] < (1.5 if kind == 0 else .65))
                & (m["gain"] > (.9 if kind == 0 else .4))
                & (m["top_ade"] < (6 if kind == 0 else 1.8))
                & (m["future_displacement"] > (5 if kind == 0 else 2)))
        if direction:
            mask &= (direction * m["lateral_ratio"] > .22) & (direction * m["terminal_angle_deg"] > 15)
        else:
            mask &= (abs(m["lateral_ratio"]) < .15) & (m["future_displacement"] < (40 if kind == 0 else 15))
            mask &= m["separation"] > (3 if kind == 0 else 1.3)
            # Keep the Top-1 endpoint clear of the origin for a readable speed comparison.
            top_y = a["trajectories_xy"][np.arange(len(mask)), m["top"], -1, 1]
            mask &= top_y > .5 * m["future_displacement"]
        score = np.minimum(m["gain"] / (1.0 if kind == 0 else .4), 3) * np.sqrt(m["best_probability"]) / (m["best_ade"] + .3)
        if direction:
            score *= np.minimum(abs(m["terminal_angle_deg"]) / 40, 1)
        candidates = sorted(np.flatnonzero(mask), key=lambda i: (-float(score[i]), str(a["sample_id"][i])))
        eligible = [i for i in candidates if str(a["scene_name"][i]) not in scenes]
        if not eligible:
            raise ValueError(f"No qualifying example for {title}; do not silently relax selection")
        i = int(eligible[0])
        selected.append(i)
        scenes.add(str(a["scene_name"][i]))
        record = dict(index=i, panel=chr(65 + len(selected) - 1), title=title, title_zh=title_zh,
                      sample_id=str(a["sample_id"][i]), scene_name=str(a["scene_name"][i]),
                      instance_token=str(a["instance_token"][i]), agent_type=int(a["agent_type"][i]),
                      qualifying_candidates=len(candidates), score=float(score[i]))
        record.update({k: int(v[i]) if k in ("top", "best") else float(v[i]) for k, v in m.items()})
        record["mode_probabilities"] = a["mode_probabilities"][i].tolist()
        records.append(record)
    assert len(scenes) == 6 and len(set(a["instance_token"][selected])) == 6
    return selected, records


def legend(zh=False):
    labels = (["历史轨迹（3秒）", "真实未来（5秒）", "最高概率 Top-1", "其他预测候选", "当前位置"] if zh else
              ["History (3 s)", "Ground truth (5 s)", "Probability Top-1", "Other candidates", "Current position"])
    return [Line2D([], [], color=COLORS["history"], lw=2, marker="o", ms=3, label=labels[0]),
            Line2D([], [], color=COLORS["truth"], lw=2, marker="o", mfc="white", ms=3, label=labels[1]),
            Line2D([], [], color=COLORS["top"], lw=2, ls="--", label=labels[2]),
            Line2D([], [], color=COLORS["other"], lw=1.2, ls="--", label=labels[3]),
            Line2D([], [], color="#253449", marker="o", mfc="white", ms=5, ls="", label=labels[4])]


def panel(fig, spec, a, r, zh=False, large=False):
    ax = fig.add_subplot(spec)
    i, top = r["index"], r["top"]
    h, y, z, p = (a[k][i] for k in ("target_history_xy", "ground_truth_xy", "trajectories_xy", "mode_probabilities"))
    connect = lambda points: np.vstack(([0., 0.], points))
    for k in range(6):
        if k == top:
            continue
        path = connect(z[k])
        ax.plot(*path.T, color=COLORS["other"], ls=(0, (3, 2)), lw=1.5, alpha=.95, zorder=2)
        ax.plot(*path[-1], marker=".", color=COLORS["other"], ms=4, zorder=2)
    path = connect(z[top])
    ax.plot(*path.T, color=COLORS["top"], ls=(0, (4, 2)), lw=2.1, zorder=3)
    ax.plot(*path[-1], marker="^", color=COLORS["top"], ms=7, zorder=7)
    ax.plot(*h.T, color=COLORS["history"], lw=2.1, marker="o", ms=3.4, zorder=5)
    ax.plot(*connect(y).T, color=COLORS["truth"], lw=2.0, marker="o", ms=3.7,
            markerfacecolor="white", markeredgewidth=1, zorder=6)
    ax.scatter([0], [0], s=49, facecolor="white", edgecolor="#253449", lw=1.4, zorder=8)
    points = np.vstack((h, y, z.reshape(-1, 2)))
    low, high = points.min(0), points.max(0)
    mid = (high + low) / 2
    # Reserve an empty band inside the axes above every original trajectory.
    # Equal scaling is retained: limits change, coordinates do not.
    span = max(float(high[0]-low[0]) * 1.17, float(high[1]-low[1]) / .65, 3)
    ax.set_xlim(mid[0] - span/2, mid[0] + span/2)
    ax.set_ylim(low[1] - .07*span, low[1] + .93*span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("相对 X（米）" if zh else "Relative X (m)", labelpad=4)
    ax.set_ylabel("相对 Y（米）" if zh else "Relative Y (m)", labelpad=4)
    ax.grid(color="#E5E9EF", lw=.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_color("#CFD6DF")
    title = r["title_zh"] if zh else r["title"]
    ax.set_title(f"({r['panel'].lower()}) {title}", loc="left", fontsize=12 if large else 10.8, fontweight="bold", pad=25)
    ax.text(0, 1.018, r["scene_name"], transform=ax.transAxes, fontsize=9, color="#526078")
    key = ax.legend(handles=legend(zh), loc="upper left", frameon=True, framealpha=.97,
                    facecolor="white", edgecolor="#CFD6DF", fontsize=10 if large else 8.2,
                    handlelength=2.1, labelspacing=.55, borderpad=.6, handletextpad=.65,
                    borderaxespad=.65)
    rows = [TextArea("模式概率" if zh else "Mode probability",
                     textprops={"size": 10 if large else 8.2, "weight": "bold", "color": "#364357"})]
    for k, value in enumerate(p):
        rows.append(TextArea(f"M{k+1}  {value:5.1%}",
                    textprops={"family": "DejaVu Sans Mono", "size": 9.5 if large else 8,
                               "color": COLORS["top"] if k == top else "#364357",
                               "weight": "bold" if k == top else "normal"}))
    probability = AnchoredOffsetbox(loc="upper right", child=VPacker(children=rows, align="left", pad=0, sep=3),
                                    pad=.5, borderpad=.65, frameon=True)
    probability.patch.set(facecolor="white", edgecolor="#CFD6DF", alpha=.97)
    ax.add_artist(probability)
    return ax, key, probability


def save_figures(a, records, out, language, dpi):
    zh = language == "zh"
    if zh and not any(f.name == "Noto Sans CJK SC" for f in font_manager.fontManager.ttflist):
        # Matplotlib reads only the first (Japanese) face of the system TTC.
        # Extract the installed Simplified Chinese face, without changing system fonts.
        from fontTools.ttLib import TTCollection
        cache = Path(tempfile.gettempdir()) / "transformer-viz-fonts"
        cache.mkdir(exist_ok=True)
        for weight in ("Regular", "Bold"):
            target = cache / f"NotoSansCJKsc-{weight}.otf"
            if not target.exists():
                collection = TTCollection(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
                font = next(f for f in collection.fonts if f["name"].getDebugName(1) == "Noto Sans CJK SC")
                font.save(target)
                collection.close()
            font_manager.fontManager.addfont(str(target))
    plt.rcParams.update({"font.family": "Noto Sans CJK SC" if zh else "DejaVu Sans", "font.size": 9,
                         "axes.unicode_minus": False, "svg.fonttype": "path", "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(18, 11.8))
    grid = fig.add_gridspec(2, 3, left=.06, right=.975, bottom=.055, top=.93, hspace=.31, wspace=.23)
    for slot, r in zip(grid, records):
        panel(fig, slot, a, r, zh)
    stem = out / f"transformer_multimodal_overview_{language}"
    for ext in ("png", "svg"):
        fig.savefig(stem.with_suffix("."+ext), dpi=dpi)
    plt.close(fig)
    for r in records:
        fig = plt.figure(figsize=(7.8, 8.0))
        grid = fig.add_gridspec(1, 1, left=.13, right=.96, bottom=.11, top=.86)
        panel(fig, grid[0], a, r, zh, large=True)
        stem = out / f"case_{r['panel']}_{r['scene_name']}_{language}"
        for ext in ("png", "svg"):
            fig.savefig(stem.with_suffix("."+ext), dpi=dpi)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/transformer_visualization_20261103")
    parser.add_argument("--language", choices=("en", "zh", "both"), default="both")
    parser.add_argument("--dpi", type=int, default=400)
    args = parser.parse_args()
    selection = json.loads(SELECTION.read_text())
    run_dir = ROOT / selection["selected_run_dir"]
    info = json.loads((run_dir / "run.json").read_text())
    assert info["status"] == "complete" and not info["smoke"] and info["validation_split"] == "internal_val"
    source = run_dir / "predictions.npz"
    source_hash = digest(source)
    assert source_hash == info["prediction_sha256"]
    with np.load(source, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    assert str(a["checkpoint_sha256"]) == selection["checkpoint_sha256"] == info["checkpoint_sha256"]
    m = analyze(a)
    indices, records = choose(a, m)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), out / Path(__file__).name)
    fields = ["index", "sample_id", "scene_name", "agent_type", *m.keys()]
    with (out / "population_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i in range(len(a["sample_id"])):
            writer.writerow([i, a["sample_id"][i], a["scene_name"][i], a["agent_type"][i], *[v[i] for v in m.values()]])
    # Archive the exact original arrays used in the six panels for direct auditing.
    np.savez_compressed(out / "selected_original_predictions.npz",
                        **{k: a[k][indices] for k in ("sample_id", "scene_name", "instance_token", "agent_type", "target_history_xy", "ground_truth_xy", "trajectories_xy", "mode_probabilities")},
                        future_offsets_s=a["future_offsets_s"], coordinate_frame=a["coordinate_frame"])
    manifest = dict(source_run=str(run_dir.relative_to(ROOT)), source_predictions_sha256=source_hash,
                    checkpoint_sha256=info["checkpoint_sha256"], script_sha256=digest(Path(__file__)),
                    population=len(a["sample_id"]), split="internal_val", seed=info["seed"],
                    visual_layout="2 rows x 3 columns; legend upper-left inside each trajectory axes / probabilities upper-right inside the same axes; no ADE-match highlighting or error annotations",
                    selection_bias="Error-based curated successful coverage examples; not a random or representative performance estimate.",
                    score="min(gain / (1.0 vehicle, 0.4 pedestrian), 3) * sqrt(best_probability) / (best_ADE + 0.3); bends multiply min(abs(terminal_angle_deg)/40, 1)",
                    rule="See choose() for exact fixed thresholds; descending score, sample_id tie break, distinct scene and instance; no silent threshold relaxation.",
                    samples=records)
    (out / "selection_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    for language in (("en", "zh") if args.language == "both" else (args.language,)):
        save_figures(a, records, out, language, args.dpi)
    lines = ["Transformer 六模态轨迹预测：精选成功覆盖案例", "",
             "推荐：transformer_multimodal_overview_zh.png（中文总览），英文论文使用 _en.svg。",
             "PNG为400 dpi；SVG为矢量图、文字转路径。case_A至case_F各有中英文独立图。", "",
             "数据：Project1 v2 / interaction_v5_3s5s_k6，冻结种子20260801，内部验证33090窗口。",
             "历史3秒7点、未来5秒10点、时间间隔0.5秒、目标坐标系（当前朝向为+Y）、单位米。",
             "只画原始历史、真实未来、同一个模型的六条原始候选；折线从当前位置连接，未平滑、旋转、拉伸、重训或修改预测。",
             "各图横纵轴等比例；不同图坐标范围随轨迹长度变化，不应按视觉长度跨图比较。", "",
             "排版：总览2行×3列；每个坐标轴内部左上角放图例、右上角放模式概率。蓝色：历史；绿色：真实未来；橙色虚线：概率Top-1；灰色虚线：其余五候选。",
             "右侧保留六个模式的原始概率，不重新归一化。M1至M6仅为原数组模式索引加1，Top-1单独说明。图中不显示ADE匹配候选、误差数值或误差箭头。",
             "ADE为10个未来点欧氏距离的均值。minADE@6为六条完整轨迹ADE的最小值。",
             "matched FDE为同一条ADE匹配轨迹的终点误差，不能称作minFDE@6；两者在manifest中分别保存。", "",
             "筛选：预设车辆/行人×负X弯曲/正X弯曲/纵向差异六组；先限制运动、覆盖精度、概率、Top-1差距，再按明确分数排序，每场景最多一个。",
             "这是按效果筛选的定性成功覆盖示例，不是随机样本，不用于重新估计整体性能，也不是官方测试结果。",
             "弯曲与纵向差异由轨迹几何定义，不包含地图、路口或意图的人工语义标注；不能把候选分支称为已验证的真实意图。",
             "不声称Top-1整体精度优于独立单模态Transformer；这里只比较同一六模态模型的Top-1与候选覆盖。", "",
             f"来源：{run_dir.relative_to(ROOT)}", "",
             "案例（米，B为事后整轨迹ADE匹配）："]
    for r in records:
        lines.append(f"{r['panel']} {r['title_zh']} | {r['scene_name']} | Top-1 ADE {r['top_ade']:.3f} → minADE@6 {r['best_ade']:.3f} | B概率 {r['best_probability']:.1%} | sample_id {r['sample_id']}")
    lines.extend(["", "复现（从Project1根目录）：", "conda run --no-capture-output -n traj python -m Trajectory.transformer.visualize_representative", "",
                  "selection_manifest.json：样本ID、筛选阈值入口、指标及源文件SHA256。",
                  "population_metrics.csv：完整33090个窗口的逐样本指标，可核查筛选。",
                  "selected_original_predictions.npz：六个案例未经修改的原始数组。", "",
                  "可直接使用的图注：", "Transformer六模态轨迹预测的定性可视化。蓝线为3秒历史，绿线为5秒真实未来，橙色虚线为最高概率候选，灰色虚线为其余五条候选。图例位于每个坐标轴内部左上角，各候选的原始预测概率位于轴内右上角。所选车辆和行人案例展示：最高概率候选偏离真实未来时，候选集合仍可能保留更接近真实未来的预测。案例根据内部验证误差筛选，仅用于展示候选覆盖能力。", ""])
    (out / "README.txt").write_text("\n".join(lines))
    (out / "selection_workflow.mmd").write_text('flowchart LR\n  A["Frozen v2 K=6 predictions"] --> B["Verify hashes and array schema"]\n  B --> C["Compute full-trajectory ADE for each mode"]\n  C --> D["Six fixed geometry groups and coverage thresholds"]\n  D --> E["Rank deterministically; six different scenes"]\n  E --> F["Render original points + probabilities + Top-1"]\n')
    (out / "artifacts_sha256.json").write_text(json.dumps({p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "artifacts_sha256.json"}, indent=2)+"\n")
    print(json.dumps({"output": str(out), "cases": [{k: r[k] for k in ("panel", "index", "scene_name", "top_ade", "best_ade")} for r in records]}, indent=2))


if __name__ == "__main__":
    main()
