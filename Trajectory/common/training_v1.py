"""Shared train/evaluate loop for matched GRU and LSTM single-trajectory baselines."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .artifacts import new_run_dir, save_predictions, sha256, source_hashes, write_json
from .dataset_v1 import MANIFEST, TrajectoryDataset, to_device
from .metrics_v1 import evaluate
from .models_v1 import RecurrentPredictor, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def predict_dataset(model: RecurrentPredictor, dataset: TrajectoryDataset,
                    device: torch.device, batch_size: int) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    chunks = []
    model.eval()
    with torch.inference_mode():
        for inputs, _ in loader:
            prediction = model(to_device(inputs, device))
            chunks.append(prediction.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def run_training(model_name: str, smoke: bool = False) -> Path:
    root = Path(__file__).resolve().parents[1]
    config_path = root / model_name / "configs" / "baseline_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["cell_type"] != model_name or model_name not in ("GRU", "LSTM"):
        raise ValueError("Model/config mismatch")
    if config["moving_displacement_m"] != 0.5:
        raise ValueError("Moving threshold differs from frozen common metrics")
    seed_everything(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = TrajectoryDataset("mini" if smoke else "development_train")
    validation = TrajectoryDataset("mini" if smoke else "internal_val")
    model = RecurrentPredictor(
        config["cell_type"], config["hidden_size"],
        config["dropout"], config["coordinate_scale_m"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                        generator=generator, num_workers=0, pin_memory=device.type == "cuda")
    run_dir = new_run_dir(model_name, config["seed"], smoke=smoke)
    write_json(run_dir / "config.json", config)
    provenance = {
        "model": model_name, "device": str(device),
        "torch_version": torch.__version__, "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "train_split": train.split, "validation_split": validation.split,
        "train_scenes": train.scene_count, "validation_scenes": validation.scene_count,
        "train_samples": len(train), "validation_samples": len(validation),
        "train_sample_ids_sha256": train.sample_ids_sha256,
        "validation_sample_ids_sha256": validation.sample_ids_sha256,
        "data_manifest_sha256": sha256(MANIFEST),
        "parameter_count": count_parameters(model),
        "single_seed_preliminary": True,
        "source_sha256": source_hashes([
            root / "common" / "dataset.py", root / "common" / "metrics.py",
            root / "common" / "models.py", root / "common" / "training.py",
            root / "common" / "artifacts.py", root / model_name / "run.py", config_path,
        ]),
    }
    write_json(run_dir / "run.json", provenance)
    best_score = float("inf")
    best_epoch = 0
    stale = 0
    maximum = 1 if smoke else config["max_epochs"]
    history_path = run_dir / "epochs.jsonl"
    for epoch in range(1, maximum + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for inputs, label in loader:
            inputs = to_device(inputs, device)
            label = label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs)
            loss = torch.linalg.vector_norm(output - label, dim=-1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {model_name} epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
            total_loss += float(loss.item()) * len(label)
            total_count += len(label)
        prediction = predict_dataset(model, validation, device, config["batch_size"])
        metrics = evaluate(prediction, validation.future,
                           validation.inputs["target_history_xy"], validation.inputs["agent_type"])
        score = metrics["selection_macro_ade_m"]
        row = {"epoch": epoch, "train_ade_loss_m": total_loss / total_count,
               "validation_macro_ade_m": score, "validation_all_ade_m": metrics["all"]["ade_m"],
               "validation_all_fde_m": metrics["all"]["fde_m"]}
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{model_name} {'mini' if smoke else 'full'} epoch {epoch}/{maximum}: "
              f"train={row['train_ade_loss_m']:.4f} m, val_macro_ADE={score:.4f} m", flush=True)
        if score < best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            temporary = run_dir / "best.pt.tmp"
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "config": config, "validation_macro_ade_m": score}, temporary)
            os.replace(temporary, run_dir / "best.pt")
        else:
            stale += 1
            if stale >= config["early_stop_patience"]:
                print(f"{model_name}: early stop after {epoch} epochs", flush=True)
                break
    try:
        checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    prediction = predict_dataset(model, validation, device, config["batch_size"])
    metrics = evaluate(prediction, validation.future,
                       validation.inputs["target_history_xy"], validation.inputs["agent_type"])
    metrics["best_epoch"] = best_epoch
    metrics["epochs_ran"] = epoch
    metrics["parameter_count"] = provenance["parameter_count"]
    metrics["single_seed_preliminary"] = True
    write_json(run_dir / "metrics.json", metrics)
    save_predictions(run_dir / "predictions.npz", validation, prediction)
    if not smoke:
        from .reporting import generate_run_output
        generate_run_output(run_dir)
    print(f"{model_name} complete: best epoch {best_epoch}, macro ADE={best_score:.4f} m; {run_dir}", flush=True)
    return run_dir
