"""Recompute Figure 4 subgroup success rates from the archived selected-method episodes."""
import csv
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
archive = ROOT / "DWA/output/frozen_confirmation_20261015_2359/all_episodes.json"
data = json.loads(archive.read_text())
groups = defaultdict(list)
for motion, phases in data.items():
    for episode in phases["selected"]:
        if episode["method"] not in ("top1", "multimodal"):
            continue
        groups["motion", motion, episode["method"]].append(episode["success"])
        groups["stratum", episode["stratum"], episode["method"]].append(episode["success"])
rows = []
for kind, name in sorted({(kind, name) for kind, name, method in groups}):
    a, b = (groups[kind, name, method] for method in ("top1", "multimodal"))
    assert len(a) == len(b)
    assert len(a) == (210 if kind == "motion" else 120)
    rows.append(dict(group_type=kind, group=name, episodes_per_method=len(a),
                     top1_success_count=sum(a), multimodal_success_count=sum(b),
                     top1_success_pct=100*sum(a)/len(a),
                     multimodal_success_pct=100*sum(b)/len(b),
                     difference_pp=100*(sum(b)-sum(a))/len(a)))
lookup = {(r["group_type"], r["group"]): r for r in rows}
assert round(lookup["motion", "left"]["difference_pp"], 2) == 8.10
assert round(lookup["motion", "right"]["difference_pp"], 2) == 6.19
r = lookup["stratum", "multi_vehicle"]
assert round(r["top1_success_pct"], 2) == 72.50 and round(r["multimodal_success_pct"], 2) == 93.33
output = ROOT / "paper_results/figure4_subgroups.csv"
with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print("PASS Figure 4 subgroup numerical checks:", len(rows), "groups")
