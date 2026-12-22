"""Check the curated selected-setting archive, without private weights or fresh inference."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAV = "DWA/output/frozen_confirmation_20261015_2359/"
P = "paper_results/"
METHODS = {"original": 280, "current": 280, "top1": 840, "multimodal": 840}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verify(archive, manifest):
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        rows = list(csv.DictReader(manifest.open(newline="")))
        rows = [{**r, "path": r.get("path", r.get("relative_path"))} for r in rows]
        assert all(r["path"] for r in rows)
        assert len(rows) == len({r["path"] for r in rows}) == len(z.namelist())
        assert set(z.namelist()) == {r["path"] for r in rows}
        for r in rows:
            p = PurePosixPath(r["path"])
            assert not p.is_absolute() and ".." not in p.parts and "\\" not in r["path"]
            b = z.read(r["path"])
            assert len(b) == int(r["bytes"]) and digest(b) == r["sha256"], r["path"]
        print("PASS archive checksums:", len(rows))
        def load(n): return json.loads(z.read(n))
        def table(n): return list(csv.DictReader(io.StringIO(z.read(n).decode())))
        if P+"table4_prediction.csv" not in z.namelist():
            assert set(z.namelist()) == {"protocol.json", "official_val_prediction.json", "official_val_density.json", "table4_official_val.csv", "table5_official_val.csv", "OFFICIAL_VALIDATION_REPORT.md"}
            protocol=json.loads(z.read("protocol.json"))
            assert protocol["scenes"] == 150 and protocol["windows"] == 31064
            print("PASS independent holdout archive integrity and scope (150 scenes, 31064 windows)")
            return
        d = load(P+"full_replay/prediction_full.json")
        assert d["windows"] == 33090 and not d["smoke"]
        groups = {}
        for r in d["trajectory"]:
            groups.setdefault(r["model"], []).append(r["metrics"]["macro"])
        metric = {"top1_ade_m":"top1_ade_m","top1_fde_m":"top1_fde_m","MR@1":"top1_endpoint_miss_rate_2",
                  "minADE@6":"minade_6_m","minFDE@6":"minfde_6_m","MR@6":"endpoint_miss_rate_2_6"}
        for r in table(P+"table4_prediction.csv"):
            for col,key in metric.items():
                if r[col]: assert statistics.mean(v[key] for v in groups[r["model"]]) == float(r[col]), (r["model"],col)
        print("PASS Table 4 archived prediction metrics")
        d = load(P+"full_replay/density_full.json")
        assert d["windows"] == 33090 and not d["smoke"]
        reference = {r["method"]:r for r in table(P+"table5_density.csv")}
        for r in d["density_aggregate"]:
            if r["group"] != "overall": continue
            for k,v in reference[r["method"]].items():
                if k != "method": assert r[k] == float(v) if v else r[k] is None, (r["method"], k)
        print("PASS Table 5 archived density metrics")
        data = load(NAV+"all_episodes.json")
        assert set(data) == {"straight","yield","left","right"}
        assert all(set(v)=={"selected"} and len(v["selected"])==560 for v in data.values())
        selected = [r for v in data.values() for r in v["selected"]]
        assert len(selected) == 2240
        config = json.loads((ROOT/"configs/paper_navigation.json").read_text())
        for row in selected:
            assert row["settings"]["weights"] == config["weights"]
            assert all(row["risk_config"].get(k)==v for k,v in config["risk"].items())
            assert all(v is None for k,v in row["risk_config"].items() if k not in config["risk"])
        assert z.read(NAV+"overall_summary.csv")==z.read(P+"full_replay/navigation_overall_summary.csv")
        for t in table(P+"table6_navigation.csv"):
            method=t["method"]
            group=[r for r in selected if r["method"]==method]
            assert len(group)==METHODS[method]==int(t["episodes"])
            for k,v in t.items():
                if k in ("method","episodes"):continue
                value=statistics.mean(float(r[k]) for r in group)
                assert math.isclose(value,float(v),rel_tol=1e-12,abs_tol=1e-12),(method,k,value,v)
        m=load(NAV+"selected_manifest.json")
        assert m["episode_count"]==2240
        assert all(digest(z.read(NAV+n))==h for n,h in m["artifact_sha256"].items())
        print("PASS Table 6 selected-only archived rows and independent archived aggregate: 2240 episodes")
        print("These checks verify archived evidence, not new inference or simulation.")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    a=p.parse_args()
    verify(a.results,a.manifest)
