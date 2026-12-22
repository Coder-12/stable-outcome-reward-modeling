"""Pinned frozen-encoder trainer. Execution remains subject to research gates."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.utils.artifact_loader import AutoTokenizer

from src.data.dataloader_pairwise_orm import PairwiseORMDataset
from src.models.orm_scorer import ORMScorer
from src.utils.revision_pin import hf_kwargs, require_production_opt
from src.utils.config_loader import load_config
from src.utils.checkpoint import require_production_artifact
from src.utils.checkpoint import (canonical, file_sha256, load_expected_identity,
                                  read_checkpoint, source_identity)
from src.utils.training_utils import TrainingEngine, seed_worker, set_seed


def validate_config(cfg):
    require_production_opt(cfg["model"]["base_model"], cfg["model"]["base_model_revision"],
                           cfg["model"]["tokenizer_revision"])
    t, d = cfg["train"], cfg["data"]
    if cfg["model"]["freeze_base"] is not True or d["max_length"] != 512:
        raise ValueError("Frozen encoder and 512-token input required")
    if (t["lr"] != 2e-5 or t["weight_decay"] != 0.01 or t["train_batch_size"] != 8 or
            t["warmup_steps"] != 40 or t["effective_pairs"] != 8 or
            t["microbatch_size"] not in (1, 2, 4, 8)):
        raise ValueError("Locked optimizer/effective-batch contract mismatch")
    if (type(t["max_consecutive_skips"]) is not int or
            not 1 <= t["max_consecutive_skips"] <= 128):
        raise ValueError("Consecutive skipped-update safety budget must be in [1,128]")
    if type(t["max_steps"]) is not int or not 1 <= t["max_steps"] <= 800:
        raise ValueError("Successful update horizon must be in [1, 800]; primary horizon is 800")
    if cfg["eval"] != {"validation_steps": [200, 400, 600, 800]}:
        raise ValueError("Full fixed-step validation required; no cap/early stopping")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**32:
        raise ValueError("Explicit uint32 seed required")
    if type(d["num_workers"]) is not int or d["num_workers"] < 0:
        raise ValueError("Invalid worker count")
    if type(t["eval_batch_size"]) is not int or t["eval_batch_size"] <= 0:
        raise ValueError("Positive validation batch size required")
    if cfg["device"] not in ("cpu", "cuda") or t["precision"] not in ("float32", "float16"):
        raise ValueError("Explicit device and precision required")
    if cfg["device"] == "cpu" and t["precision"] != "float32":
        raise ValueError("CPU fixtures require float32")
    # These historical controls must not silently reappear.
    if "epochs" in t or "early_stop_margin" in cfg["eval"] or "max_val_batches" in cfg["eval"]:
        raise ValueError("Epoch stopping, early stopping and partial validation are unsupported")


def run_config(cfg):
    result = copy.deepcopy(cfg)
    result["train"].pop("save_dir")
    return result


@torch.no_grad()
def evaluate_pairwise(model, loader, device, max_batches=None):
    if max_batches is not None:
        raise ValueError("Diagnostic validation must cover the entire split")
    model.eval()
    correct, total, margin_sum = 0, 0, 0.0
    for batch in loader:
        batch = {k: value.to(device) for k, value in batch.items()}
        pos = model(batch["chosen_input_ids"], batch["chosen_attention_mask"]).float()
        neg = model(batch["rejected_input_ids"], batch["rejected_attention_mask"]).float()
        margin = pos - neg
        if not torch.isfinite(margin).all():
            raise ValueError("Nonfinite full validation margin")
        correct += int((margin > 0).sum())
        total += margin.numel()
        margin_sum += float(margin.double().sum())
    if not total or total != len(loader.dataset):
        raise ValueError("Empty/incomplete full validation")
    return correct / total, margin_sum / total


def train(config_path, *, provenance=None, resume=None, checkpoint_sha256=None,
          seed=None, max_steps=None, run_dir=None, device=None, precision=None):
    cfg = load_config(config_path)
    # Keep this before all file/model/data side effects, including CLI overrides.
    require_production_opt(cfg["model"]["base_model"], cfg["model"]["base_model_revision"],
                           cfg["model"]["tokenizer_revision"])
    if seed is not None:
        cfg["seed"] = seed
    if max_steps is not None:
        cfg["train"]["max_steps"] = max_steps
    if run_dir is not None:
        cfg["train"]["save_dir"] = run_dir
    if device is not None:
        cfg["device"] = device
    if precision is not None:
        cfg["train"]["precision"] = precision
    validate_config(cfg)
    if provenance is None:
        raise ValueError("An independently retained run-identity JSON is required")
    identity = load_expected_identity(provenance)
    require_production_artifact(identity)
    if (identity["source_sha256"] != source_identity(Path(__file__).resolve().parents[2]) or
            canonical(identity["run_config"]) != canonical(run_config(cfg)) or
            identity["feature_cache_sha256"] is not None):
        raise ValueError("Source/configuration mismatch; this trainer uses direct features only")
    # Byte-check permitted train/validation sources before model construction.
    for split, key in [("train", "train_path"), ("validation", "val_path")]:
        if file_sha256(cfg["data"][key]) != identity["dataset_sha256"][split]:
            raise ValueError(f"Dataset mismatch: {split}")
    if (resume is None) != (checkpoint_sha256 is None):
        raise ValueError("Resume bundle and independently retained checkpoint SHA required together")
    if resume is not None:
        read_checkpoint(resume, expected_identity=identity, expected_manifest_sha256=checkpoint_sha256)
    output = Path(cfg["train"]["save_dir"])
    if output.exists():
        raise FileExistsError("Use a new output directory, including on resume")
    set_seed(cfg["seed"], cfg["device"])
    model_id, model_revision = cfg["model"]["base_model"], cfg["model"]["base_model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, **hf_kwargs(model_id, cfg["model"]["tokenizer_revision"]))
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    model = ORMScorer(model_id, revision=model_revision).to(cfg["device"]).float()
    model.encoder.requires_grad_(False)
    model.encoder.eval()
    train_ds = PairwiseORMDataset(cfg["data"]["train_path"], tokenizer, 512)
    val_ds = PairwiseORMDataset(cfg["data"]["val_path"], tokenizer, 512)
    workers = cfg["data"]["num_workers"]
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["eval_batch_size"], shuffle=False,
        num_workers=workers, persistent_workers=workers > 0, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(cfg["seed"]), pin_memory=cfg["device"] == "cuda")
    scaler = torch.amp.GradScaler("cuda") if cfg["train"]["precision"] == "float16" else None
    schedule = [s for s in cfg["eval"]["validation_steps"] if s <= cfg["train"]["max_steps"]]
    engine = TrainingEngine(model, train_ds, seed=cfg["seed"], horizon=cfg["train"]["max_steps"],
        warmup_steps=40, microbatch_size=cfg["train"]["microbatch_size"],
        device=cfg["device"], precision=cfg["train"]["precision"], num_workers=workers,
        validation_steps=schedule, scaler=scaler,
        max_consecutive_skips=cfg["train"]["max_consecutive_skips"])
    if resume is not None:
        engine.resume(resume, expected_identity=identity, expected_manifest_sha256=checkpoint_sha256)
    output.mkdir(parents=True, exist_ok=False)
    (output / "identity.json").write_bytes(canonical(identity))
    # Rebuild the complete attempt log for a resumed run in its new directory.
    with (output / "updates.jsonl").open("x") as stream:
        for event in engine.events:
            stream.write(json.dumps(event, allow_nan=False) + "\n")

    def append(name, row):
        with (output / name).open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def validate(step):
        acc, margin = evaluate_pairwise(model, val_loader, cfg["device"])
        append("validation.jsonl", {"successful_step": step, "pairwise_acc": acc,
                                    "mean_margin": margin, "num_pairs": len(val_ds),
                                    "scope": "H1-global-pair-diagnostic"})

    boundaries = sorted(set(schedule + [engine.horizon]))
    for boundary in boundaries:
        if boundary <= engine.global_step:
            continue
        engine.run_until(boundary, validate=validate, on_event=lambda e: append("updates.jsonl", e))
        path = output / f"step_{boundary:04d}"
        digest = engine.save(path, identity)
        append("checkpoints.jsonl", {"successful_step": boundary, "path": path.name,
                                    "manifest_sha256": digest,
                                    "encoder_bytes_verified": False})
    return engine


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", default="configs/pairwise_orm.yaml")
    result.add_argument("--provenance", required=True, help="Externally retained expected run identity JSON")
    result.add_argument("--resume")
    result.add_argument("--checkpoint_sha256")
    result.add_argument("--seed", type=int)
    result.add_argument("--max_steps", type=int, help="Successful updates; primary horizon 800")
    result.add_argument("--run_dir")
    result.add_argument("--device", choices=["cpu", "cuda"])
    result.add_argument("--precision", choices=["float32", "float16"])
    return result


if __name__ == "__main__":
    train(**{("config_path" if k == "config" else k): v for k, v in vars(parser().parse_args()).items()})
