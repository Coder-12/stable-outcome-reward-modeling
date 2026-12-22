"""Per-pair evidence CLI. Synthetic fixtures never certify real ORM inference."""
import argparse
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.utils.artifact_loader import AutoTokenizer

from src.eval.pairwise_input import parse_json, prepare_pairs, validate_split, validate_spec
from src.eval.pairwise_evidence import (aggregate_rows, infer_rows, make_context, publish_bundle,
    real_identity, synthetic_identity, synthetic_rows, verify_bundle)
from src.eval.utils_load_orm import load_orm
from src.utils.checkpoint import (canonical, load_expected_identity, read_checkpoint,
    require_production_artifact, sha256, source_identity)
from src.utils.revision_pin import hf_kwargs, require_production_opt
from src.utils.training_utils import set_seed


@torch.no_grad()
def compute_all_margins(model, loader, device):
    """Compatibility helper for prior tiny-model tests; creates no certified output.

    The production evidence path uses infer_rows with explicit source bindings.
    """
    if device not in {"cpu", "cuda"}:
        raise ValueError("Explicit device required")
    model.eval()
    margins, total = [], 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.amp.autocast("cuda", enabled=device == "cuda"):
            pos = model(batch["chosen_input_ids"], batch["chosen_attention_mask"])
            neg = model(batch["rejected_input_ids"], batch["rejected_attention_mask"])
        if (not isinstance(pos, torch.Tensor) or not isinstance(neg, torch.Tensor) or
                pos.dtype not in {torch.float16, torch.float32} or neg.dtype != pos.dtype or
                pos.shape != (batch["chosen_input_ids"].shape[0],) or pos.shape != neg.shape):
            raise ValueError("Expected aligned one-dimensional scalar scores")
        diff = pos.float() - neg.float()
        if not torch.isfinite(pos).all() or not torch.isfinite(neg).all() or not torch.isfinite(diff).all():
            raise ValueError("Nonfinite scores/margins")
        margins.append(diff.cpu())
        total += diff.numel()
    if not margins or total != len(loader.dataset):
        raise ValueError("Empty/incomplete evaluation")
    return torch.cat(margins)


def compute_metrics_from_margins(margins):
    """Uncertified compatibility summary; full evidence is recomputed from rows."""
    if (not isinstance(margins, torch.Tensor) or margins.ndim != 1 or margins.numel() == 0 or
            margins.dtype != torch.float32 or not torch.isfinite(margins).all()):
        raise ValueError("Finite nonempty float32 margins required")
    values = margins.detach().cpu().numpy()
    wins, ties, n = int((values > 0).sum()), int((values == 0).sum()), len(values)
    return {"pairwise_acc": wins / n, "margin_mean": math.fsum(values.tolist()) / n,
            "margin_p10": float(np.percentile(values, 10)), "margin_p50": float(np.percentile(values, 50)),
            "margin_p90": float(np.percentile(values, 90)), "num_pairs": n,
            "strict_wins": wins, "exact_ties": ties, "losses": n - wins - ties}


def _fresh_output(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)


def _settings(args):
    if (type(args.seed) is not int or not 0 <= args.seed < 2**32 or
            type(args.batch_size) is not int or args.batch_size <= 0 or args.max_length != 512):
        raise ValueError("Explicit seed, positive batch size and fixed max_length=512 required")
    _fresh_output(args.out_dir)


def main(args):
    # Validate before file/tokenizer/model side effects.
    require_production_opt(args.base_model, args.base_model_revision, args.tokenizer_revision)
    validate_split(args.mode, args.split)
    _settings(args)
    if args.engineering_only is not True:
        raise ValueError("Confirmatory scoring remains NO-GO; engineering_only must be explicit")
    if args.device not in {"cpu", "cuda"} or args.precision not in {"float32", "float16"} or (args.device == "cpu" and args.precision != "float32"):
        raise ValueError("Explicit compatible device/precision required")
    identity = load_expected_identity(args.provenance)
    require_production_artifact(identity)
    executing_source = source_identity(Path(__file__).resolve().parents[2])
    if identity["source_sha256"] != executing_source:
        raise ValueError("Checkpoint source differs from executing source")
    read_checkpoint(args.checkpoint, expected_identity=identity, expected_manifest_sha256=args.checkpoint_sha256)
    try:
        path_key = {"train": "train_path", "validation": "val_path"}[args.split]
        expected_path = Path(identity["run_config"]["data"][path_key]).resolve()
    except (KeyError, TypeError) as error:
        raise ValueError("Checkpoint lacks the selected split's source path") from error
    if Path(args.input).resolve() != expected_path:
        raise ValueError("Input path differs from selected checkpoint split; content was not read")
    spec = parse_json(Path(args.input_manifest).read_bytes())
    validate_spec(spec, args.mode, args.split)
    if spec["input_sha256"] != identity["dataset_sha256"][args.split]:
        raise ValueError("Input descriptor differs from checkpoint split identity")
    pairs = prepare_pairs(Path(args.input).read_bytes(), spec, mode=args.mode, split=args.split)
    set_seed(args.seed, args.device)
    context = make_context(pairs, spec, run_id=args.run_id, seed=args.seed, batch_size=args.batch_size,
        device=args.device, precision=args.precision,
        scoring_identity=real_identity(identity, args.checkpoint_sha256, executing_source))
    # Every non-model preflight above completes before any pretrained factory.
    model = load_orm(args.checkpoint, args.base_model, args.device,
        base_model_revision=args.base_model_revision, tokenizer_revision=args.tokenizer_revision,
        provenance=args.provenance, checkpoint_sha256=args.checkpoint_sha256, engineering_only=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **hf_kwargs(args.base_model, args.tokenizer_revision))
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    rows = infer_rows(model, tokenizer, pairs, context)
    digest = publish_bundle(args.out_dir, rows, context)
    return {"manifest_sha256": digest, "summary": aggregate_rows(rows)}


def synthetic_main(args):
    validate_split("synthetic", args.split)
    _settings(args)
    spec = parse_json(Path(args.input_manifest).read_bytes())
    pairs = prepare_pairs(Path(args.input).read_bytes(), spec, mode="synthetic", split=args.split)
    fixture_raw = Path(args.scores).read_bytes()
    fixture = parse_json(fixture_raw)
    if not isinstance(fixture, dict) or "fixture_id" not in fixture:
        raise ValueError("Synthetic fixture ID required")
    context = make_context(pairs, spec, run_id=args.run_id, seed=args.seed, batch_size=args.batch_size,
        device="precomputed", precision="float32",
        scoring_identity=synthetic_identity(fixture["fixture_id"], sha256(fixture_raw),
                                          source_identity(Path(__file__).resolve().parents[2])))
    rows = synthetic_rows(pairs, fixture_raw, context)
    digest = publish_bundle(args.out_dir, rows, context)
    return {"manifest_sha256": digest, "summary": aggregate_rows(rows)}


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    synthetic = commands.add_parser("synthetic", help="Precomputed synthetic fixtures only; no models/checkpoints")
    score = commands.add_parser("score", help="Engineering-only scoring contract; real model loading disabled")
    for target in [synthetic, score]:
        target.add_argument("--input", required=True)
        target.add_argument("--input_manifest", required=True)
        target.add_argument("--split", required=True)
        target.add_argument("--run_id", required=True)
        target.add_argument("--seed", type=int, required=True)
        target.add_argument("--out_dir", required=True)
        target.add_argument("--batch_size", type=int, default=16)
        target.add_argument("--max_length", type=int, default=512)
    synthetic.add_argument("--scores", required=True)
    score.add_argument("--mode", required=True, choices=["h1_diagnostic", "h2_confirmatory"])
    score.add_argument("--provenance", required=True)
    score.add_argument("--checkpoint_sha256", required=True)
    score.add_argument("--device", required=True, choices=["cpu", "cuda"])
    score.add_argument("--precision", required=True, choices=["float32", "float16"])
    score.add_argument("--engineering_only", action="store_true")
    score.add_argument("--checkpoint", required=True)
    score.add_argument("--base_model", required=True)
    score.add_argument("--base_model_revision", required=True)
    score.add_argument("--tokenizer_revision", required=True)
    verify = commands.add_parser("verify", help="Recompute summaries from hash-checked saved prediction rows")
    verify.add_argument("--bundle", required=True)
    verify.add_argument("--manifest_sha256", required=True)
    return result


if __name__ == "__main__":
    args = parser().parse_args()
    if args.command == "synthetic":
        output = synthetic_main(args)
    elif args.command == "score":
        output = main(args)
    else:
        checked = verify_bundle(args.bundle, expected_manifest_sha256=args.manifest_sha256)
        output = {"manifest_sha256": args.manifest_sha256, "summary": checked["summary"]}
    print(canonical(output).decode("utf-8"))
