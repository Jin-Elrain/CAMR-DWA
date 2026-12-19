"""Read-only resolver for the accepted three-seed multimodal selection."""
import json
from pathlib import Path

from Trajectory.common.artifacts import sha256
from .contract import (PROJECT_ROOT, SELECTION_PATH, MODEL_VERSION, FRAME, SEEDS,
                       FROZEN_MANIFEST, MANIFEST_ROOT)

FROZEN_INFERENCE_SOURCES = ("Trajectory/v2/models.py", "Trajectory/v2/contract.py",
                            "Trajectory/v2/training.py", "Trajectory/v2/metrics.py")


def frozen_run(selection_path=None, model_seed=None):
    path = Path(selection_path or SELECTION_PATH).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("Selection must be inside Project1")
    if not path.is_file():
        raise FileNotFoundError("冻结的 v2 选择文件缺失；不会自动加载旧权重。请恢复已验收档案。")
    selection = json.loads(path.read_text(encoding="utf-8"))
    if (selection.get("schema_version") != 2 or selection.get("model_version") != MODEL_VERSION
            or selection.get("coordinate_frame") != FRAME or selection.get("num_modes") != 6
            or selection.get("selection_seed") not in SEEDS
            or set(selection.get("confirmations", {})) != set(map(str, SEEDS))):
        raise ValueError("Frozen multimodal selection contract mismatch")
    seed = selection["selection_seed"] if model_seed is None else model_seed
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Model seed must be one of the three frozen seeds")
    if selection["confirmations"][str(selection["selection_seed"])] != selection["selected_run_dir"]:
        raise ValueError("Selection run/confirmation mismatch")
    folder = (PROJECT_ROOT / selection["confirmations"][str(seed)]).resolve()
    if folder.parent != PROJECT_ROOT / "Trajectory/transformer/runs":
        raise ValueError("Frozen run must be inside Project1 Transformer runs")
    config_path, run_path, checkpoint = folder/"config.json", folder/"run.json", folder/"best.pt"
    if any(not p.resolve().is_relative_to(PROJECT_ROOT) for p in (config_path, run_path, checkpoint)):
        raise ValueError("Frozen artifacts must stay inside Project1")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    run = json.loads(run_path.read_text(encoding="utf-8"))
    from .training import validate_config
    validate_config(config)
    hashes = {"checkpoint_sha256": sha256(checkpoint), "selection_sha256": sha256(path),
              "config_sha256": sha256(config_path), "run_sha256": sha256(run_path),
              "data_manifest_sha256": sha256(FROZEN_MANIFEST),
              "preprocessing_config_sha256": sha256(MANIFEST_ROOT/"preprocessing_config.json")}
    if (run.get("status") != "complete" or run.get("smoke") is not False
            or run.get("model") != "transformer_multi" or run.get("model_version") != MODEL_VERSION
            or run.get("schema_version") != 2 or run.get("seed") != seed or config.get("seed") != seed
            or config.get("model") != "transformer_multi" or config.get("num_modes") != 6
            or config.get("variant_id") != selection["selected_variant"]
            or run.get("train_split") != "development_train" or run.get("validation_split") != "internal_val"
            or any(run.get(k) != hashes[k] or selection.get(k) != hashes[k]
                   for k in ("data_manifest_sha256", "preprocessing_config_sha256"))
            or run.get("checkpoint_sha256") != hashes["checkpoint_sha256"]
            or (seed == selection["selection_seed"] and selection.get("checkpoint_sha256") != hashes["checkpoint_sha256"])):
        raise ValueError("Frozen model provenance mismatch")
    for name in FROZEN_INFERENCE_SOURCES:
        if sha256(PROJECT_ROOT/name) != run.get("source_sha256", {}).get(name):
            raise ValueError("Frozen inference source changed: " + name)
    return selection, folder, config, run, hashes
