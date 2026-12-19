"""Recompute summaries and independently sort selected full real density maps."""
import argparse
from pathlib import Path

import numpy as np

from .archive import PROJECT_ROOT, project_path, read_json, selected_source, sha256
from .density_metrics import DensityConfig, METRICS, summarize
from .evaluate_density import LABELS, method_forecasts, offline_labels, write_json


def verify(folder):
    folder = project_path(folder)
    manifest = read_json(folder/"manifest.json")
    if manifest["status"] != "complete":
        raise ValueError("Evaluation is incomplete")
    for name, expected in manifest["source_sha256"].items():
        if sha256(PROJECT_ROOT/name) != expected:
            raise ValueError("Verifier/execution source changed: "+name)
    for name, expected in manifest["artifacts_sha256"].items():
        if sha256(folder/name) != expected:
            raise ValueError("Changed artifact: "+name)
    config = DensityConfig(**manifest["config"])
    config_hash = sha256(folder/"config.json")
    if config_hash != manifest["config_sha256"]:
        raise ValueError("Config changed")
    per_seed = read_json(folder/"per_seed.json")
    checked = 0
    max_density_error = 0.
    recomputed = {}
    rng = np.random.default_rng(20261023)
    for source_record in manifest["sources"]:
        source, data = selected_source(source_record["seed"])
        if source != source_record:
            raise ValueError("Frozen source mismatch")
        count = manifest["windows"]
        history, truth = offline_labels(source, data, count)
        with np.load(folder/"samples.npz", allow_pickle=False) as samples:
            for key in ("sample_id", "scene_name", "agent_type"):
                np.testing.assert_array_equal(samples[key], data[key][:count])
            np.testing.assert_array_equal(samples["truth"], truth)
            np.testing.assert_array_equal(samples["history"], history)
        # Fixed random samples of each category, plus furthest-travel window.
        picks = []
        for kind in (0, 1):
            ids = np.flatnonzero(data["agent_type"][:count] == kind)
            picks.extend(rng.choice(ids, min(6, len(ids)), replace=False).tolist())
        picks.append(int(np.argmax(np.linalg.norm(truth[:, -1], axis=1))))
        for method, (paths, weights) in method_forecasts(data, history, count).items():
            with np.load(folder/f"seed_{source['seed']}"/f"{method}_positions.npz", allow_pickle=False) as saved:
                scores = {k: saved[k] for k in saved.files}
            for group, mask in (("overall", None), ("vehicle", data["agent_type"][:count] == 0),
                                ("pedestrian", data["agent_type"][:count] == 1)):
                expected = next(r for r in per_seed if r["model_seed"] == source["seed"]
                                and r["group"] == group and r["method"] == LABELS[method])
                actual = summarize(scores, config, mask)
                recomputed[(source["seed"], group, LABELS[method])] = actual
                for key in METRICS:
                    if expected[key] is None:
                        assert actual[key] is None
                    else:
                        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-12)
            diagnostics = read_json(folder/f"seed_{source['seed']}"/f"{method}_diagnostics.json")
            for t, expected in enumerate(diagnostics["by_time"]):
                actual = summarize({k: v[:, t:t+1] for k, v in scores.items()}, config)
                for key, value in expected.items():
                    if value is None:
                        assert actual[key] is None
                    else:
                        np.testing.assert_allclose(actual[key], value, rtol=0, atol=1e-12)
            for i in sorted(set(picks)):
                p = weights[i].astype(float)
                p /= p.sum()
                for t, offset in enumerate(data["future_offsets_s"]):
                    sigma = config.sigma_base_m+config.sigma_growth_m_per_s*offset
                    # Independent outer products and full stable sort, rather
                    # than the production rank/mass-before comparisons.
                    grid = np.zeros((len(config.axis), len(config.axis)))
                    for w, mu in zip(p, paths[i, :, t].astype(float)):
                        gx = np.exp(-.5*((config.axis-mu[0])/sigma)**2)
                        gy = np.exp(-.5*((config.axis-mu[1])/sigma)**2)
                        grid += (w*gy[:, None])*gx[None, :]
                    grid /= 2*np.pi*sigma**2
                    flat = grid.ravel()
                    point = truth[i, t]
                    inside = bool(((point >= config.grid_min_m) & (point < config.grid_max_m)).all())
                    expected_hits = [False]*3
                    rank, density = config.cells+1, 0.
                    if inside:
                        col, row = np.floor((point-config.grid_min_m)/config.resolution_m).astype(int)
                        index = row*len(config.axis)+col
                        density = flat[index]
                        order = np.argsort(-flat, kind="stable")
                        if density > 0 and flat.sum() > 0:
                            rank = int(np.flatnonzero(order == index)[0])+1
                            cumulative = np.cumsum(flat[order])/flat.sum()
                            expected_hits = [rank <= np.searchsorted(cumulative, q)+1
                                             for q in config.hdr_mass_fractions]
                    nll = -np.log(max(density, config.density_floor_per_m2))
                    max_density_error = max(max_density_error, abs(nll-scores["nll"][i, t]))
                    np.testing.assert_allclose(nll, scores["nll"][i, t], rtol=0, atol=1e-11)
                    np.testing.assert_array_equal(expected_hits, scores["hdr_hit"][i, t])
                    assert rank == scores["rank"][i, t], (method, i, t, rank, scores["rank"][i, t])
                    checked += 1
    for row in per_seed:
        if row["group"] == "macro_vehicle_pedestrian":
            a = recomputed[(row["model_seed"], "vehicle", row["method"])]
            b = recomputed[(row["model_seed"], "pedestrian", row["method"])]
            recomputed[(row["model_seed"], row["group"], row["method"])] = {
                k: None if a[k] is None or b[k] is None else (a[k]+b[k])/2 for k in METRICS}
    for row in read_json(folder/"aggregate.json"):
        for key in METRICS:
            values = [recomputed[(s, row["group"], row["method"])][key] for s in manifest["model_seeds"]]
            if any(v is None for v in values):
                assert row[key] is None and row[key+"_sd"] is None
            else:
                np.testing.assert_allclose(row[key], np.mean(values), rtol=0, atol=1e-12)
                if len(values) > 1:
                    np.testing.assert_allclose(row[key+"_sd"], np.std(values, ddof=1), rtol=0, atol=1e-12)
    result = {"passed": True, "independent_sorted_maps": checked,
              "max_absolute_nll_error": max_density_error,
              "all_artifact_hashes_verified": True, "all_seed_group_summaries_recomputed": True,
              "all_time_summaries_and_seed_aggregates_recomputed": True,
              "manifest_sha256": sha256(folder/"manifest.json")}
    write_json(folder/"verification.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    verify(parser.parse_args().run)
