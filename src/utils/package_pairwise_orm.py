"""Copy a verified head bundle without inventing/relabeling metrics or provenance."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.utils.config_loader import load_config
from src.utils.checkpoint import require_production_artifact
from src.utils.revision_pin import require_production_opt
from src.utils.checkpoint import (load_expected_identity, read_checkpoint, source_identity,
                                  rename_directory_no_replace)
from src.training.train_pairwise_orm import run_config, validate_config


def main(args):
    cfg = load_config(args.config)
    require_production_opt(cfg["model"]["base_model"], cfg["model"]["base_model_revision"],
                           cfg["model"]["tokenizer_revision"])
    validate_config(cfg)
    identity = load_expected_identity(args.provenance)
    require_production_artifact(identity)
    if (identity["source_sha256"] != source_identity(Path(__file__).resolve().parents[2]) or
            identity["run_config"] != run_config(cfg)):
        raise ValueError("Source/configuration mismatch")
    # Validate before copying, and again after copying to close modification races.
    read_checkpoint(args.checkpoint, expected_identity=identity, expected_manifest_sha256=args.checkpoint_sha256)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        bundle = temp / "bundle"
        shutil.copytree(args.checkpoint, bundle)
        read_checkpoint(bundle, expected_identity=identity, expected_manifest_sha256=args.checkpoint_sha256)
        rename_directory_no_replace(bundle, output)
    finally:
        shutil.rmtree(temp)
    return args.checkpoint_sha256


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--provenance", required=True)
    parser.add_argument("--checkpoint_sha256", required=True)
    parser.add_argument("--output", required=True)
    main(parser.parse_args())
