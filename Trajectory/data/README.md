# nuScenes data preparation (paper configuration, v2)

This is the data preparation procedure for the released CAMR-DWA paper.
Run all commands from the root of the GitHub source repository, not from
this directory. The historical v1 processing code is retained for
provenance and shared metadata utilities; it is not the paper's sample
preparation entry point.

## 1. Prepare the inputs

Use a separate Python 3.10 environment for preprocessing (the nuScenes
devkit requires NumPy below 2). See the [repository README](../../README.md)
for the training and simulation environment.

```bash
python -m pip install -r requirements-preprocess.txt
```

Download `CAMR-DWA_results_overlay_v1.zip` from the companion research-data
deposit. Extract it into a disposable copy of the repository **before**
preprocessing, because it contains the frozen scene-split manifests.

```bash
python -m zipfile -e /path/to/CAMR-DWA_results_overlay_v1.zip .
```

Obtain nuScenes v1.0-trainval metadata and v1.0-mini from the
[official nuScenes site](https://www.nuscenes.org/) in accordance with the
provider's [dataset terms](https://www.nuscenes.org/terms-of-use).
Place the extracted metadata and maps under the following paths:

```text
Trajectory/data/raw/nuscenes/
  v1.0-trainval/
  v1.0-mini/
  maps/
```

If the provider's terms and local network access permit, the supplied
annotation-only downloader is an alternative. It requires `curl`, at least
25 GiB of free disk space, and checks the expected archive sizes and records
SHA-256 hashes. The downloader does not extract camera or point-cloud data.

```bash
python -B -m Trajectory.data.download --subset all
```

## 2. Run v2 preprocessing

The optional mini-stage check uses the six mini scenes that overlap the
development-training split. The full stage processes both official
trainval and mini metadata and preserves the original scene assignments.

```bash
python -B -m Trajectory.v2.prepare --stage mini
python -B -m Trajectory.v2.prepare --stage full
```

Use the full stage to prepare the data for the paper's training and
evaluation procedures. The official validation partition is materialized
separately, not exposed to model training or checkpoint selection.

| Split | Scenes | Complete windows | Purpose |
| --- | ---: | ---: | --- |
| Development training | 560 | 127,353 | Model training |
| Internal validation | 140 | 33,090 | Model selection and internal evaluation |
| Official validation holdout | 150 | 31,064 | Additional independent evaluation |

The original scene lists are fixed; preprocessing does not create a new
split. The three partitions are disjoint. The six mini scenes are a
development-training subset, not an additional independent evaluation set.

## 3. Paper sample representation

- Sampling frequency: 2 Hz (0.5 s nominal interval).
- Observation: 7 positions over the past 3 s, including the current
  position (from -3 s to 0 s).
- Prediction: 10 future positions over the next 5 s (0.5 s to 5 s).
- Coordinates are in meters, translated to the target's current position
  and rotated using its current annotated heading so that positive y is
  forward. The same transform is used for the target, neighbors and future
  labels.
- Six history features: position (x, y), consecutive displacement (dx, dy),
  and normalized motion direction (dir_x, dir_y).
- At most 8 complete-history neighbors within 50 m, ranked by current
  distance (ties by instance token); missing neighbors are padded and masked.
- Targets require complete, valid historical and future annotations.
  Missing annotations are not interpolated. Neighbor context uses
  observation-time and earlier information only.

The implementation and field definitions are in
[`Trajectory/v2/contract.py`](../v2/contract.py) and
[`Trajectory/v2/prepare.py`](../v2/prepare.py).

| NPZ field | Shape | Description |
| --- | --- | --- |
| `target_history_xy` | `[N,7,2]` | Target observed positions |
| `target_future_xy` | `[N,10,2]` | Future labels for supervised training or offline evaluation only |
| `neighbor_history_xy` | `[N,8,7,2]` | Neighbor observed positions in the target frame |
| `target_history_features` | `[N,7,6]` | Target motion features |
| `neighbor_history_features` | `[N,8,7,6]` | Neighbor motion features |
| `neighbor_mask`, `neighbor_type` | `[N,8]` | Valid neighbor slots and agent classes |
| `agent_type` | `[N]` | 0 for motor vehicles, 1 for pedestrians |
| `origin_scene_xy`, `current_yaw_rad` | `[N,2]`, `[N]` | Current target position and annotated orientation |
| `target_size_wlh`, `neighbor_size_wlh` | `[N,3]`, `[N,8,3]` | Annotated footprint dimensions (width, length, height) |
| `target_history_scene_xy`, `target_future_scene_xy` | `[N,7,2]`, `[N,10,2]` | Target coordinates in the original scene frame |
| `neighbor_history_scene_xy` | `[N,8,7,2]` | Neighbor histories in the original scene frame |

Additional fields record sample identities, class categories, timestamps
and schema version. Read NPZ files with `numpy.load(..., allow_pickle=False)`.

## 4. Generated local files

- `manifests/downloads.json`: download provenance, when using the downloader.
- `manifests/v2/preprocessing_config.json`: v2 sample construction settings
  and hashes of the original split manifests.
- `manifests/v2/development.json`, `manifests/v2/official_val_holdout.json`:
  copies of the original fixed scene lists.
- `reports/v2/mini_quality.json` (mini stage) and
  `reports/v2/quality.json` (full stage): sample counts, rejection statistics,
  per-scene file hashes and sample-identity checks.
- `processed/v2/{mini,development_train,internal_val,official_val_holdout}/<scene>.npz`:
  per-scene local samples for the respective partitions.

Do not commit or redistribute raw or processed nuScenes files. Use the
separate training environment in the repository README for training.
The evaluation-only script `scripts/evaluate_official_holdout.py` requires
the exact authorized original checkpoints and locally preprocessed data;
the public aggregate holdout results are available in the companion data
deposit. A fresh complete environment installation and raw-data reprocessing
have not yet been independently tested.
