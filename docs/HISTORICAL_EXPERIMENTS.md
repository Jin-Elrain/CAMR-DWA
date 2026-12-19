# Release entry points and historical experiment records

The primary entry points use the final paper configuration explicitly. Earlier
experimental candidates are not default runtime settings and are not required
for a new independent selected-setting navigation run.

- `configs/paper_navigation.json`: final common configuration, extracted from
  the original confirmation plan without changing the numerical values.
- `scripts/run_paper_navigation.py`: independent experiment with locally
  trained or authorized checkpoints; outputs are marked as new experiments.
- `scripts/evaluate_official_holdout.py`: independent, evaluation-only access
  to the reserved nuScenes split with the exact original paper checkpoints.
- `DWA/experiments/`, older trajectory modules and `DWA/output/.../execution_sources/`
  are retained in the separate public historical source archive as historical development/replay and verification sources;
  ordinary users do not need to modify them. Some history entry points require
  excluded datasets/checkpoints or archived intermediate results.

## Parameter selection and limitations

The final common navigation parameters were chosen on the synthetic development population. Every candidate used identical parameters across the four methods, and the selected parameters were subsequently frozen and evaluated on the separate confirmation population.

The comparison is conditional on the selected controller configuration.
The archived prior predictive setting on the same confirmation population
yielded Top-1 success of 93.57% and multimodal success of 91.31%; the selected
common setting yielded 94.76% and 99.05%, respectively. These are historical
observations, not parameters that a reader must use for the final runtime.
The records demonstrate configuration dependence and should not be discarded
when assessing the conclusions.

The companion data overlay contains the original parameter search records,
final selection, confirmation outcomes (including the previous configuration),
and all 4,480 episode records. The full frozen-replay source snapshots are
retained at their original relative paths inside the separate source archive, so checksums and archived evidence
stay verifiable. Do not edit archival results to match a new experiment.

The original release inventory describes the historical source and result
inputs only. New entry points and documentation are release additions;
they do not change the original source inventory or historical model hashes.

## Minimal release runtime and required compatibility files

The release excludes the unused legacy RAP demonstration configuration and
legacy reporting module from the main source tree. Their exact original
versions, including the earlier selected-setting and search evidence,
remain in the verified historical source archive. The final common controller
and risk defaults now match `configs/paper_navigation.json`; the paper
experiment entry point already passed those values explicitly. No result,
selected parameter, or original snapshot was changed.

Five identical seed-20260801 training configuration aliases are retained
because the frozen training module resolves those filenames. The original
`Trajectory/v2/experiment.py`, `Trajectory/v2/validation.py` and shared
v1 utilities are retained unchanged: the frozen model/preprocessing
provenance records include their source hashes, and the expanded public tests
exercise these dependencies. They are not required to run a new parameter
search when executing the selected-setting paper experiments.

The position-density verification module is included because the original
density evaluator snapshots and hashes that module at startup. The complete
original source inventory and both research-data archives remain unchanged.
