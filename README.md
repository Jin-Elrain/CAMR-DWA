# CAMR-DWA
**Contour-Aware Multimodal Risk Fusion for Dynamic Robot Navigation**

Reference implementation for the manuscript. The CAMR-DWA source repository
contains the selected-setting runtime. The original development and audit source
and experiment records are preserved in separate, versioned companion archives.

## 1. Install

Use Python 3.10 and install a compatible PyTorch build separately (author
environment: 2.13.0+cu130), then:

```bash
python -m pip install -r requirements.txt
```

For nuScenes preprocessing, use a separate environment with
`requirements-preprocess.txt`. For figure rendering, use
`requirements-figures.txt`. Clean environment installation and complete
raw-data reprocessing have not yet been independently tested.

Public unit tests (no dataset or checkpoints required):

```bash
python -B scripts/run_public_tests.py
# Optional v2 / preprocessing-specific tests (with local nuScenes devkit installed):
python -B scripts/run_public_tests.py --with-preprocessing-tests
```

The original integration tests requiring private inputs are retained in the
historical source archive; the public test command does not silently present
them as passing.

## 2. Data and experiment records

CAMR-DWA uses two companion distributions: the research-data deposit and
the source-history archive attached to the GitHub release.

- `CAMR-DWA_results_overlay_v1.zip`: fixed-path original configurations,
  scene splits, aggregate results, synthetic experiments (4,480 episodes), and
  Figure 3/4 inputs.
- `CAMR-DWA_historical_source_v1.zip`: unmodified historical research source
  (with only the release .gitignore correction), including development searches,
  replay tooling and all historical source snapshots (GitHub Release asset, not a Mendeley data-licensed file).
- `archive_manifest.csv`: file hashes for the original result overlay.
- `CAMR-DWA_official_val_results_v1.zip` and
  `official_val_archive_manifest.csv`: the additional aggregate evaluation
  on the 150 disjoint official validation scenes, with its own file hashes.
  They do not replace the original results.

No raw nuScenes data, processed trajectories, real-sample predictions, or trained
weights are supplied. All results, including earlier parameter settings where
multimodal was not the best, are preserved. See
[historical experiment records](docs/HISTORICAL_EXPERIMENTS.md) and
[historical source inventory](docs/HISTORICAL_SOURCE_PATHS.json).
### Distribution links

- GitHub source repository: [CAMR-DWA](https://github.com/Jin-Elrain/CAMR-DWA).
- GitHub Release: [v1.0.0](https://github.com/Jin-Elrain/CAMR-DWA/releases/tag/v1.0.0).
- Mendeley Data (Version 1): [10.17632/v92vcgvfr4.1](https://doi.org/10.17632/v92vcgvfr4.1). The dataset has been submitted for publication and is currently under moderation; the DOI is reserved but not yet active.

Verify the exact original source and results (Python standard library only):

```bash
python -B scripts/verify_results_only.py --history /path/to/CAMR-DWA_historical_source_v1.zip \
  --results /path/to/CAMR-DWA_results_overlay_v1.zip
```

To train or regenerate plots, extract the result overlay inside a disposable
copy of this source root:

```bash
python -m zipfile -e /path/to/CAMR-DWA_results_overlay_v1.zip .
```

Obtain nuScenes v1.0-trainval and v1.0-mini independently under the provider's
terms and place the local data under `Trajectory/data/raw/nuscenes/`.
See [the current v2 data preparation guide](Trajectory/data/README.md).

```bash
python -B -m Trajectory.v2.prepare --stage full
```

## 3. Train your own models

Paper configurations for the original seeds are in each model's
`Trajectory/{CV,GRU,LSTM,transformer}/configs/` directory.

```bash
python -B -m Trajectory.v2.training --model transformer_multi \
 --config Trajectory/transformer/configs/paper_transformer_multi_seed20260801.json \
 --seed 20260801
```

Repeat for the original model and seed combinations. Neural training requires
CUDA. Fresh weights and metrics are new experimental artifacts, not the
original frozen model.

## 4. Independent navigation with the final paper configuration

The final common parameter file is `configs/paper_navigation.json`.
The main entry point uses this file for all four methods, and does not use
historical search grids or old candidate parameters. The direct
`Controller`, `CostWeights`, `NavigationPolicy` and `RiskConfig`
defaults are also aligned with this configuration, with a regression test.
These release defaults do not modify the original source snapshot or
experiment results.

```bash
python -B scripts/run_paper_navigation.py --checkpoint /path/to/best.pt \
  --smoke --output independent_runs/smoke
```

For the full selected-setting comparison, provide three checkpoint paths (one
for each original model seed) after `--checkpoint` and omit `--smoke`.
This generates 2,240 new synthetic episodes using the selected parameters and
the original confirmation scenarios; it does not claim exact original Table 6
reproduction. Original 4,480-episode replication and archival result checking
use the historical source distribution. All four methods use the same control parameters and are evaluated on independent confirmation scenarios.

## 5. Evaluation and figures

Authorized users with the exact original private checkpoints and local
processed nuScenes can run the evaluation-only official holdout script:

```bash
python -B scripts/evaluate_official_holdout.py --help
```

The training loader still disallows the official validation split. This separate
entry point checks original model and data provenance, evaluates all fixed
models, and does not train, select or tune on the holdout. Only aggregate outputs
are saved.

For an authorized replay of the original internal-validation density
evaluation (Table 5), materialize the exact original checkpoint and
prediction archive files locally at their recorded relative paths, after
extracting the result overlay into a disposable source copy. The commands are
`python -B -m RAP.evaluate_density` followed by
`python -B -m RAP.verify_density --run RAP/output/<completed-run>`.
The referenced original private inputs are not included in the public deposit.

Figures 3–4 can be regenerated with the archived synthetic data and no weights:

```bash
python -B scripts/reproduce_figures.py --figures 3 4 \
  --navigation-run DWA/output/frozen_confirmation_20261015_2359 \
  --output-dir generated_figures
```

Exact Figure 2 inference needs locally authorized data and the original frozen
weights, and keeps the six fixed original examples; see the original historical
README for the fully frozen replication commands.

## License and citation

See `NOTICE.md` for dataset attribution and license separation. The software
license in this repository does not cover third-party data, result archives or weights.
Cite the manuscript and the research-data version when available.
