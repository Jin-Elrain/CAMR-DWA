# CAMR-DWA
**Contour-Aware Multimodal Risk Fusion for Dynamic Robot Navigation**

Reference implementation for the manuscript. The CAMR-DWA source repository
contains the selected-setting runtime. The original development and audit source
are preserved in the previous version and original author archive.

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

This selected-setting release contains the final paper configuration and
accompanies the published curated research-data Version 2:
[10.17632/v92vcgvfr4.2](https://doi.org/10.17632/v92vcgvfr4.2)
([Mendeley Data](https://data.mendeley.com/datasets/v92vcgvfr4/2)).
The original published Version 1 remains at
[10.17632/v92vcgvfr4.1](https://doi.org/10.17632/v92vcgvfr4.1). For the original data archive, use the matching [v1.0.0 source tree](https://github.com/Jin-Elrain/CAMR-DWA/tree/v1.0.0) and [v1.0.0 release asset](https://github.com/Jin-Elrain/CAMR-DWA/releases/tag/v1.0.0); the new curated data format is not compatible with the original verifier.
See [release scope and parameter selection](docs/RELEASE_SCOPE.md) for the
comparison scope, selection protocol, and provenance.

- `CAMR-DWA_selected_results_v2.zip`: final model configurations, scene
  splits, archived Table 4–6 evidence, all 2,240 final-setting episodes,
  and Figure 3/4 inputs.
- `selected_archive_manifest.csv`: file sizes and checksums for the curated archive.
- `CAMR-DWA_official_val_results_v1.zip` and
  `official_val_archive_manifest.csv`: the unchanged independent
  evaluation on 150 disjoint official nuScenes validation scenes.

No raw nuScenes data, processed trajectories, real-sample predictions, or trained
weights are supplied. The original version is kept for provenance. This version
does not reproduce the exhaustive development search.

Verify the selected-setting archives (Python standard library only):

```bash
DATA_DIR=/path/to/downloaded-mendeley-files
python -B scripts/verify_results_only.py --results "$DATA_DIR/CAMR-DWA_selected_results_v2.zip" \
  --manifest "$DATA_DIR/selected_archive_manifest.csv"
python -B scripts/verify_results_only.py --results "$DATA_DIR/CAMR-DWA_official_val_results_v1.zip" \
  --manifest "$DATA_DIR/official_val_archive_manifest.csv"
```

To train or regenerate plots, extract the curated result overlay inside a
disposable copy of this source root:

```bash
python -m zipfile -e "$DATA_DIR/CAMR-DWA_selected_results_v2.zip" .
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
reproduction. See the release scope and parameter-selection statement for provenance and limitations. All four methods use the same control parameters and are evaluated on independent confirmation scenarios.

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
weights, and keeps the six fixed original examples. The original-model
provenance checker also needs the original development-search source file from
an authorized original source snapshot (see release scope).

## License and citation

See `NOTICE.md` for dataset attribution and license separation. The software
license in this repository does not cover third-party data, result archives or weights.
Cite the manuscript and the corresponding published research-data version.
For this selected-setting release, cite Jin, Shengzhe (2026), Mendeley Data,
Version 2, [doi:10.17632/v92vcgvfr4.2](https://doi.org/10.17632/v92vcgvfr4.2).
