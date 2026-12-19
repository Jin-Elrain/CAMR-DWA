"""Paper figures: isolated RAP mechanisms and archived closed-loop navigation.

Run from Project1: python -m RAP.visualize_paper
Only risk grids are evaluated; no new inference, navigation, or parameter search.
"""
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
import numpy as np

from RAP.archive import selected_source, field_for_snapshot
from RAP.plotting import draw_footprint
from RAP.risk_field import RiskField, RiskConfig, METHODS
from RAP.reference import risk as reference_risk
from DWA.scenarios import load_manifest
from Trajectory.v2.contract import agent_to_scene

ROOT = Path(__file__).resolve().parents[1]
NAV_ROOT = ROOT / "DWA/output/frozen_confirmation_20261015_2359"
MECHANISM_CASES = (30410, 28111)
NAV_CASES = (("left", "multi_vehicle_confirmation_5003"), ("right", "multi_mixed_confirmation_5000"))
SEED = 20260801
RISK = RiskConfig(buffer_base_m=.5, buffer_growth_m_per_s=.05)
ROBOT_RADIUS = .3
OBSERVATION = 4.0
FORECAST = 1.5
BLUE, GREEN, ORANGE, GREY = "#25649A", "#218557", "#D46A36", "#68758A"
CMAP = LinearSegmentedColormap.from_list("rap_warm", ["#FFFFFF", "#FFF4D8", "#F8D68A", "#EBA05B", "#CE6546", "#91394B"])
LABELS = {"en": ["Current Risk", "Top-1 RAP", "Multimodal RAP"], "zh": ["Current 风险场", "Top-1 RAP", "多模态 RAP"]}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def fonts(language):
    if language == "zh":
        from fontTools.ttLib import TTCollection
        cache = Path(tempfile.gettempdir()) / "rap-paper-fonts"
        cache.mkdir(exist_ok=True)
        for weight in ("Regular", "Bold"):
            path = cache / f"NotoSansCJKsc-{weight}.otf"
            if not path.exists():
                collection = TTCollection(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc")
                face = next(f for f in collection.fonts if f["name"].getDebugName(1) == "Noto Sans CJK SC")
                face.save(path)
                collection.close()
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": "Noto Sans CJK SC" if language == "zh" else "DejaVu Sans",
                         "font.size": 9, "axes.unicode_minus": False, "svg.fonttype": "path"})


def footprint(ax, point, yaw, kind, size, color, alpha=.65, fill=False, dashed=False):
    patch = draw_footprint(ax, point, yaw, kind, size, color, .3, alpha=alpha)
    patch.set_fill(fill)
    patch.set_linewidth(1.05)
    patch.set_linestyle("--" if dashed else "-")
    patch.set_zorder(4)
    return patch


def axis_style(ax, xlabel, ylabel):
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#CDD5E0", alpha=.45, lw=.55)
    for spine in ax.spines.values():
        spine.set_color("#B7C2D1")


def heat(ax, item, method):
    x, y = item["x"], item["y"]
    dx, dy = x[1] - x[0], y[1] - y[0]
    image = ax.imshow(item["maps"][method], origin="lower", cmap=CMAP, vmin=0, vmax=1,
                      extent=(x[0] - dx/2, x[-1] + dx/2, y[0] - dy/2, y[-1] + dy/2),
                      interpolation="nearest", zorder=0)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    return image


def probability_box(ax, p, zh):
    top = int(p.argmax())
    rows = [TextArea("模式概率" if zh else "Mode probability", textprops={"size": 8, "weight": "bold"})]
    for k, value in enumerate(p):
        rows.append(TextArea(f"M{k+1}  {value:5.1%}", textprops={"size": 7.7, "family": "DejaVu Sans Mono",
                            "color": ORANGE if k == top else GREY, "weight": "bold" if k == top else "normal"}))
    box = AnchoredOffsetbox(loc="upper right", child=VPacker(children=rows, align="left", pad=0, sep=2.5),
                            frameon=True, pad=.5, borderpad=.6)
    box.patch.set(facecolor="white", edgecolor="#CBD3DF", alpha=.96)
    ax.add_artist(box)


def mechanisms(out):
    source, data = selected_source(SEED)
    records = []
    for index in MECHANISM_CASES:
        kind = int(data["agent_type"][index])
        origin, yaw = data["origin_scene_xy"][index], float(data["current_yaw_rad"][index])
        paths = data["trajectories_xy"][index, :, :6].astype(float)
        points = np.vstack(([0, 0], paths.reshape(-1, 2)))
        # Account for the actual rectangle/circle and soft halo when defining the view.
        padding = max(2.5, float(np.linalg.norm(data["target_size_wlh"][index, :2])) / 2 + 1.8) if kind == 0 else 2.2
        low, high = points.min(0) - padding, points.max(0) + padding
        span = max(high[0] - low[0], (high[1] - low[1]) / .66)
        cx = (low[0] + high[0]) / 2
        x = np.linspace(cx - span/2, cx + span/2, 301)
        y = np.linspace(low[1], low[1] + span, 301)
        xx, yy = np.meshgrid(x, y)
        grid = np.stack((xx, yy), -1)
        scene_grid = agent_to_scene(grid, origin, yaw)
        # Independent rigid-transform check: same geometry in target coordinates.
        local_prediction = dict(trajectories_scene_xy=data["trajectories_xy"][index:index+1],
                                mode_probabilities=data["mode_probabilities"][index:index+1],
                                future_offsets_s=data["future_offsets_s"])
        maps, poses, checks, reference_checks = {}, {}, {}, {}
        for method in METHODS:
            field = field_for_snapshot(data, np.array([index]), robot_radius_m=ROBOT_RADIUS, method=method, config=RISK)
            maps[method] = field.query(scene_grid, 3.)
            local = RiskField(local_prediction, current_scene_xy=np.zeros((1, 2)), target_ids=data["instance_token"][index:index+1],
                              agent_type=np.array([kind]), target_size_wlh=data["target_size_wlh"][index:index+1],
                              current_yaw_rad=np.array([np.pi/2]), robot_radius_m=ROBOT_RADIUS, config=RISK, method=method)
            position, orientation = local._poses(np.array([3.]))
            poses[method] = (position[0, :, 0], orientation[0, :, 0], local._weights[0])
            probes = grid[::30, ::30]
            difference = np.max(abs(local.query(probes, 3.) - field.query(agent_to_scene(probes, origin, yaw), 3.)))
            assert difference < 1e-8
            checks[method] = float(difference)
            reference = reference_risk(probes, 3., local_prediction, np.zeros((1, 2)), np.array([np.pi/2]),
                                       np.array([kind]), data["target_size_wlh"][index:index+1], ROBOT_RADIUS, RISK, method)
            reference_checks[method] = float(np.max(abs(reference-maps[method][::30, ::30])))
            assert reference_checks[method] < 1e-8
        name = "vehicle" if kind == 0 else "pedestrian"
        item = dict(kind=kind, index=index, name=name, sample_id=str(data["sample_id"][index]), scene=str(data["scene_name"][index]),
                    size=data["target_size_wlh"][index], paths=paths, p=data["mode_probabilities"][index], x=x, y=y,
                    maps=maps, poses=poses, rigid_transform_max_error=checks, independent_geometry_max_error=reference_checks)
        np.savez_compressed(out/f"mechanism_{name}_data.npz", **maps, x_m=x, y_m=y, trajectories_xy=paths,
                            mode_probabilities=item["p"], size_wlh=item["size"], sample_id=np.asarray(item["sample_id"]),
                            robot_radius_m=ROBOT_RADIUS, forecast_offset_s=3., current_yaw_rad=np.pi/2)
        records.append(item)
    return records, source


def navigation(out):
    records = []
    for motion, case_id in NAV_CASES:
        folder = NAV_ROOT / motion
        case = next(c for c in load_manifest(folder/"scenarios.json") if c.scenario_id == case_id)
        cache_path = folder/f"predictions/{SEED}/{case_id}.npz"
        with np.load(cache_path) as archive:
            cache = {k: archive[k] for k in archive.files}
        j = int(np.flatnonzero(np.isclose(cache["times_s"], OBSERVATION))[0])
        assert np.array_equal(cache["target_ids"], [t.target_id for t in case.targets])
        x = y = np.linspace(-7, 7, 281)
        xx, yy = np.meshgrid(x, y)
        grid = np.stack((xx, yy), -1)
        item = dict(case=case, case_id=case_id, motion=motion, x=x, y=y, maps={}, poses={}, routes={}, metrics={},
                    files={str(cache_path.relative_to(ROOT)): sha(cache_path)}, replay_checks={}, reference_checks={})
        for filename in ("scenarios.json", "config.json"):
            item["files"][str((folder/filename).relative_to(ROOT))] = sha(folder/filename)
        for method in METHODS:
            seed_folder = "shared" if method == "current" else str(SEED)
            episode = folder/f"evaluations/confirm_selected/{seed_folder}/{case_id}/{method}"
            metrics = json.loads((episode/"metrics.json").read_text())
            config = RiskConfig(**metrics["risk_config"])
            assert asdict(config) == asdict(RISK)
            common = dict(current_scene_xy=case.positions(OBSERVATION), target_ids=cache["target_ids"],
                          agent_type=np.array([t.agent_type for t in case.targets]),
                          target_size_wlh=np.array([t.size_wlh for t in case.targets]), current_yaw_rad=case.yaws(OBSERVATION),
                          robot_radius_m=ROBOT_RADIUS, config=config, generated_at_s=OBSERVATION)
            prediction = dict(trajectories_scene_xy=cache["trajectories_scene_xy"][j],
                              mode_probabilities=cache["mode_probabilities"][j], future_offsets_s=cache["future_offsets_s"])
            if method == "current":
                field = RiskField.from_current_observations(**common)
            else:
                prediction = dict(trajectories_scene_xy=cache["trajectories_scene_xy"][j],
                                  mode_probabilities=cache["mode_probabilities"][j], future_offsets_s=cache["future_offsets_s"])
                field = RiskField(prediction, method=method, **common)
            item["maps"][method] = field.query(grid, FORECAST)
            reference = reference_risk(grid[::28, ::28], FORECAST, prediction, case.positions(OBSERVATION),
                                       case.yaws(OBSERVATION), common["agent_type"], common["target_size_wlh"],
                                       ROBOT_RADIUS, config, method)
            item["reference_checks"][method] = float(np.max(abs(reference-item["maps"][method][::28, ::28])))
            assert item["reference_checks"][method] < 1e-8
            position, orientation = field._poses(np.array([FORECAST]))
            item["poses"][method] = (position[:, :, 0], orientation[:, :, 0], field._weights)
            with np.load(episode/"trajectory.npz") as trajectory:
                item["routes"][method] = {k: trajectory[k].copy() for k in trajectory.files}
            with gzip.open(episode/"steps.jsonl.gz", "rt") as stream:
                step = next(json.loads(line) for line in stream if abs(json.loads(line)["time_s"]-OBSERVATION)<1e-8)
            selected = np.array(step["selected_trajectory"])[None, :, :2]
            offsets = np.arange(selected.shape[1]) * .1
            score = field.score_trajectories(selected, offsets)
            difference = abs(float(score["integrated_risk_s"][0])-step["costs"]["integrated_risk_s"])
            assert difference < 1e-6, (case_id, method, difference)
            item["replay_checks"][method] = float(difference)
            item["metrics"][method] = metrics
            for filename in ("metrics.json", "trajectory.npz", "steps.jsonl.gz"):
                path = episode/filename
                item["files"][str(path.relative_to(ROOT))] = sha(path)
        np.savez_compressed(out/f"navigation_{case_id}_data.npz", **item["maps"], x_m=x, y_m=y,
                            observation_time_s=OBSERVATION, forecast_offset_s=FORECAST,
                            **{f"{m}_route_xy": item["routes"][m]["states"][:, :2] for m in METHODS},
                            **{f"{m}_times_s": item["routes"][m]["times_s"] for m in METHODS})
        records.append(item)
    return records


def mechanism_panel(ax, item, method, number, zh):
    image = heat(ax, item, method)
    p, paths, kind = item["p"], item["paths"], item["kind"]
    top = int(p.argmax())
    if method != "current":
        for mode in ([top] if method == "top1" else range(6)):
            path = np.vstack(([0, 0], paths[mode]))
            ax.plot(*path.T, color=ORANGE if mode == top else BLUE, ls="--", lw=1.7 if mode == top else 1.,
                    alpha=.95 if mode == top else .6, zorder=5)
    footprint(ax, [0, 0], np.pi/2, kind, item["size"], GREY, alpha=.85, dashed=method!="current")
    positions, yaws, weights = item["poses"][method]
    if method != "current":
        for point, yaw, weight in zip(positions, yaws, weights):
            footprint(ax, point, yaw, kind, item["size"], ORANGE if method == "top1" else BLUE,
                      alpha=1 if method == "top1" else .35+.5*float(weight))
    ax.plot(0, 0, "o", color=GREY, mfc="white", ms=4, zorder=6)
    handles = [Line2D([], [], color=GREY, lw=1.2, label="当前实体轮廓" if zh else "Current footprint")]
    if method != "current":
        handles.append(Line2D([], [], color=ORANGE, ls="--", lw=1.5, label="Top-1预测" if zh else "Top-1 forecast"))
        if method == "multimodal":
            handles.append(Line2D([], [], color=BLUE, ls="--", lw=1, label="其他候选" if zh else "Other candidates"))
        handles.append(Line2D([], [], color=BLUE if method == "multimodal" else ORANGE, lw=1,
                              label="预测实体轮廓" if zh else "Forecast footprint"))
    ax.legend(handles=handles, loc="upper left", fontsize=7.8, framealpha=.96, edgecolor="#CBD3DF")
    if method == "multimodal":
        probability_box(ax, p, zh)
    elif method == "top1":
        ax.text(.98, .98, f"M{top+1} · p={p[top]:.1%}", transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(facecolor="white", edgecolor="#CBD3DF", alpha=.96, pad=4))
    kind_name = ("车辆" if kind == 0 else "行人") if zh else ("Vehicle" if kind == 0 else "Pedestrian")
    label = LABELS["zh" if zh else "en"][METHODS.index(method)]
    ax.set_title(f"({chr(97+number)}) {kind_name} · {label}", loc="left", fontsize=11, weight="bold", pad=24)
    ax.text(0, 1.018, f"{item['scene']}   |   Δt = 3.0 s", transform=ax.transAxes, fontsize=8.5, color=GREY)
    axis_style(ax, "相对 X（米）" if zh else "Relative X (m)", "相对 Y（米）" if zh else "Relative Y (m)")
    return image


def navigation_panel(ax, item, method, number, zh):
    image = heat(ax, item, method)
    case = item["case"]
    for target in case.targets:
        footprint(ax, target.position(OBSERVATION), float(target.yaw(OBSERVATION)), target.agent_type,
                  target.size_wlh, GREY, fill=True, alpha=.23)
    if method != "current":
        positions, yaws, weights = item["poses"][method]
        for n, target in enumerate(case.targets):
            for mode in range(positions.shape[1]):
                footprint(ax, positions[n, mode], yaws[n, mode], target.agent_type, target.size_wlh, ORANGE,
                          alpha=.8 if method == "top1" else .18+.5*float(weights[n, mode]), dashed=True)
    route = item["routes"][method]
    path = route["states"][:, :2]
    line, = ax.plot(*path.T, color=BLUE, lw=2.1, zorder=7)
    line.set_path_effects([pe.Stroke(linewidth=3.7, foreground="white", alpha=.9), pe.Normal()])
    observed = int(np.flatnonzero(np.isclose(route["times_s"], OBSERVATION))[0])
    ax.plot(*path[observed], "o", ms=7, mfc="white", mec=BLUE, mew=1.6, zorder=9)
    ax.plot(*case.start[:2], "o", color=GREEN, ms=5, zorder=9)
    ax.plot(*case.goal, "*", color=GREEN, ms=12, zorder=9)
    ax.annotate("起点" if zh else "Start", case.start[:2], xytext=(3, -14), textcoords="offset points", color=GREEN, fontsize=8)
    ax.annotate("终点" if zh else "Goal", case.goal, xytext=(-18, 10), textcoords="offset points", color=GREEN, fontsize=8)
    metric = item["metrics"][method]
    if not metric["success"]:
        ax.plot(*path[-1], "x", color="#AF3549", ms=9, mew=2, zorder=10)
    handles = [Line2D([], [], color=BLUE, lw=2, label="实际执行全程" if zh else "Full executed route"),
               Line2D([], [], color=GREY, lw=4, alpha=.6, label="观测时实体" if zh else "Observed footprints"),
               Line2D([], [], color=BLUE, marker="o", mfc="white", ls="", label="机器人 t0" if zh else "Robot at t0")]
    if method != "current":
        handles.append(Line2D([], [], color=ORANGE, ls="--", lw=1, label="预测实体轮廓" if zh else "Forecast footprints"))
    ax.legend(handles=handles, loc="upper left", fontsize=7.5, framealpha=.96, edgecolor="#CBD3DF")
    success = ("成功" if metric["success"] else "碰撞") if zh else ("Success" if metric["success"] else "Collision")
    ax.text(.98, .98, f"{success}\nT = {metric['elapsed_sim_s']:.1f} s\nL = {metric['path_length_m']:.1f} m",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
            color=GREEN if metric["success"] else "#AF3549", bbox=dict(facecolor="white", edgecolor="#CBD3DF", alpha=.96, pad=4))
    name = ("多车辆·左侧移" if item["motion"] == "left" else "车人混合·右侧移") if zh else ("Vehicles · left shift" if item["motion"] == "left" else "Mixed · right shift")
    label = LABELS["zh" if zh else "en"][METHODS.index(method)]
    ax.set_title(f"({chr(97+number)}) {name} · {label}", loc="left", fontsize=10.5, weight="bold", pad=24)
    ax.text(0, 1.018, f"Risk: t0 = {OBSERVATION:.1f} s, Δt = {FORECAST:.1f} s", transform=ax.transAxes, fontsize=8.3, color=GREY)
    axis_style(ax, "X（米）" if zh else "X (m)", "Y（米）" if zh else "Y (m)")
    ax.set_xticks(np.arange(-6, 7, 2))
    ax.set_yticks(np.arange(-6, 7, 2))
    return image


def render(items, category, out, language, dpi):
    fonts(language)
    zh = language == "zh"
    draw = mechanism_panel if category == "mechanism" else navigation_panel
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.5))
    fig.subplots_adjust(left=.055, right=.91, bottom=.065, top=.93, hspace=.32, wspace=.23)
    for row, item in enumerate(items):
        for col, method in enumerate(METHODS):
            image = draw(axes[row, col], item, method, row*3+col, zh)
    cax = fig.add_axes([.932, .13, .012, .70])
    bar = fig.colorbar(image, cax=cax, ticks=np.linspace(0, 1, 6))
    bar.set_label("软风险代价" if zh else "Soft risk cost", labelpad=9)
    for extension in ("png", "svg"):
        fig.savefig(out/f"rap_{category}_comparison_{language}.{extension}", dpi=dpi, facecolor="white")
    plt.close(fig)
    for row, item in enumerate(items):
        for col, method in enumerate(METHODS):
            fig, ax = plt.subplots(figsize=(7.2, 7.2))
            fig.subplots_adjust(left=.13, right=.84, bottom=.10, top=.87)
            image = draw(ax, item, method, row*3+col, zh)
            cax = fig.add_axes([.88, .17, .022, .63])
            bar = fig.colorbar(image, cax=cax, ticks=np.linspace(0, 1, 6))
            bar.set_label("软风险代价" if zh else "Soft risk cost")
            for extension in ("png", "svg"):
                fig.savefig(out/f"rap_{category}_{row+1}_{method}_{language}.{extension}", dpi=dpi, facecolor="white")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/rap_visualization_20261103")
    parser.add_argument("--dpi", type=int, default=400)
    parser.add_argument("--language", choices=("en", "zh", "both"), default="both")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mechanism, source = mechanisms(out)
    nav = navigation(out)
    for language in (("en", "zh") if args.language == "both" else (args.language,)):
        render(mechanism, "mechanism", out, language, args.dpi)
        render(nav, "navigation", out, language, args.dpi)
    shutil.copy2(Path(__file__), out/Path(__file__).name)
    manifest = dict(protocol="rap_paper_visualization_v1", risk_config=asdict(RISK), robot_radius_m=ROBOT_RADIUS,
                    raw_prediction_source=source, source_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                        (Path(__file__), ROOT/"RAP/risk_field.py", ROOT/"RAP/geometry.py", ROOT/"RAP/reference.py", ROOT/"DWA/scenarios.py")},
                    mechanism=[{k: item[k] for k in ("index", "name", "sample_id", "scene", "rigid_transform_max_error", "independent_geometry_max_error")} for item in mechanism],
                    navigation=[dict(case_id=item["case_id"], motion=item["motion"], source_sha256=item["files"],
                        risk_cost_replay_absolute_error=item["replay_checks"],
                        independent_geometry_max_error=item["reference_checks"],
                        metrics={method: {k: item["metrics"][method][k] for k in ("success", "status", "elapsed_sim_s", "path_length_m", "risk_config")} for method in METHODS}) for item in nav],
                    selection="Curated qualitative examples: car and pedestrian prediction spread; vehicle rescue case and mixed-agent efficiency case. Not population estimates.",
                    navigation_background="One frozen forecast: observation at 4.0s, forecast offset 1.5s. Foreground route is the archived full executed episode, not a rollout planned on one static field.",
                    simulation_run=False, inference_run=False, ground_truth_used_for_risk=False)
    dump(out/"manifest.json", manifest)
    (out/"README.txt").write_text("""RAP论文可视化：单目标机制图与多目标导航图

推荐先比较 rap_mechanism_comparison_zh.png 和 rap_navigation_comparison_zh.png。
英文论文版本为同名 _en.svg。中英文总览均为2行×3列，每组另有六张独立图。
PNG默认400dpi；SVG的线条与标注为矢量，热图保留嵌入式栅格。无总览大标题或底部标注，图例位于坐标轴内部。

1. 机制图：两行分别为真实nuScenes内部验证中的车辆和行人；三列分别为Current、Top-1、六模态RAP。
使用冻结模型seed20260801的原始预测，仅取一个目标，展示t=0观测条件下Δt=3秒的瞬时软风险场。
坐标为目标局部坐标，+Y为当前朝向。车辆使用真实长宽矩形，行人使用半径0.30m的圆。
灰色为当前实体轮廓，橙色虚线为Top-1预测，蓝色虚线为其他候选；有色实体轮廓对应预测时刻。
Top-1的风险权重是1，而不是其原概率；多模态按原六概率加权，不重新校准。
色标统一0至1，多模态融合会同时改变风险范围与峰值，不等于处处风险更大。
选图基于定性展示；未绘制或读取真实未来来构造风险场。已核对目标坐标与场景坐标计算一致。

2. 导航图：两行分别为人工多车辆左侧移、车人混合右侧移场景，来源为已完成的新种子确认实验。
环境种子分别5003、5000，模型种子20260801；三列用同一组冻结权重与风险宽度，方法分别为Current、Top-1、多模态。
背景固定为t0=4秒时，由当时观测/预测生成、Δt=1.5秒处的瞬时RAP风险，即绝对时刻5.5秒的预测风险。
灰色实体为观测时刻4秒的位置，有色虚线实体为预测时刻5.5秒的位置；这些预测不使用真实未来。
蓝线是从日志读取的整个回合的实际执行路线，白心蓝圈是机器人在观测时刻4秒的位置。
背景只是该时刻的一张风险切片，不能把整条实际路线解释为对这个静态背景的一次性规划。
绿色圆点为起点，绿色星号为终点，红叉为实际碰撞终止位置；右上角显示实际成功/碰撞、终止时间T和行驶路长L。
人工导航场景与机制图的nuScenes内部验证样本来源不同，不能将其称为真实街景导航实验。
这两例按效果挑选，只用于定性展示；失败路线提前结束，不能仅凭其较短路长判断效率更好。

3. 两组共用当前已采用的有效风险参数：机器人圆半径0.30m；软核宽s(t)=0.50+0.05t米。
这是DWA冻结配置的width_multiplier=0.5作用后的宽度；并非直接复制RAP旧离线地图的1.0+0.1t。
单模式核g=exp[-0.5(max(d,0)/s(t))²]；d为机器人圆与车辆矩形/行人圆的有符号净间距。
单目标r_i=sum_k p_ik*g_ik；跨目标R=1-product_i(1-r_i)。R是软风险代价，不是已校准碰撞概率。
导航图背景复用每个回合保存的原始预测缓存与risk_config；已在观测时刻重算所选DWA圆弧的积分风险，与steps日志逐项核对。
本次只读取旧日志、计算绘图所需栅格；未训练、重新推理、重新运行导航或改参数。

manifest.json保存来源、SHA256、参数、样本ID、逐回合指标和复算误差。
mechanism_*_data.npz与navigation_*_data.npz保存绘图风险栅格和原始路线等数组。
所有地图使用原始采样值，不平滑、不将不同方法的风险值分别归一化。

复现（Project1根目录）：
conda run --no-capture-output -n traj python -m RAP.visualize_paper

机制图图注建议：车辆与行人的RAP风险场对比。三列依次为保持当前位姿、最高概率候选和六模态原概率融合。在相同轮廓几何与风险核下，多模态融合反映多个候选未来位置及其相对权重。
导航图图注建议：多目标人工导航场景中的RAP与实际执行路线。底图为同一观测时刻的预测风险切片，蓝线为各方法完整回合的实际路线；背景风险与完整执行路线覆盖的时间范围不同。
""")
    (out/"rap_workflow.mmd").write_text('flowchart LR\n A["Observed footprints + six forecast modes"] --> B["Signed footprint clearance d"]\n B --> C["Soft clearance kernel g(d,t)"]\n C --> D["Per-target sum of p_k * g_k"]\n D --> E["Across targets: 1 - product(1-r_i)"]\n E --> F["Time-dependent spatial risk field"]\n F --> G["DWA rollout risk integral"]\n')
    dump(out/"artifacts_sha256.json", {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="artifacts_sha256.json"})
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for p in sorted(out.iterdir()):
            if p.is_file():
                archive.write(p, arcname=f"{out.name}/{p.name}")
    print(json.dumps({"output": str(out), "mechanism_transform_checks": [i["rigid_transform_max_error"] for i in mechanism],
                      "navigation_replay_checks": [i["replay_checks"] for i in nav]}, indent=2))


if __name__ == "__main__":
    main()
