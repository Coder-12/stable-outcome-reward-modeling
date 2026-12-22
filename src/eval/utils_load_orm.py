"""Strict engineering loader; confirmatory provenance remains separately gated."""
from pathlib import Path

import torch
from src.utils.artifact_loader import AutoTokenizer

from src.models.orm_scorer import ORMScorer
from src.utils.checkpoint import require_production_artifact
from src.utils.checkpoint import (load_expected_identity, read_checkpoint, source_identity)
from src.utils.revision_pin import (
    hf_kwargs, require_production_model, require_production_tokenizer, require_production_opt,
)


def load_orm(checkpoint, base_model, device, *, base_model_revision=None, tokenizer_revision=None,
             provenance=None, checkpoint_sha256=None, engineering_only=False):
    require_production_model(base_model, base_model_revision)
    require_production_opt(base_model, base_model_revision, tokenizer_revision)
    if provenance is None or checkpoint_sha256 is None:
        raise ValueError("External expected run identity and checkpoint digest required")
    identity = load_expected_identity(provenance)
    require_production_artifact(identity)
    if identity["source_sha256"] != source_identity(Path(__file__).resolve().parents[2]):
        raise ValueError("Checkpoint source differs from executing source snapshot")
    state = read_checkpoint(checkpoint, expected_identity=identity, expected_manifest_sha256=checkpoint_sha256)
    if engineering_only is not True:
        # No claim that an arbitrary metadata JSON authenticates bytes consumed by HF.
        # Real loading requires verified local files bound to the actual loader.
        raise ValueError("Confirmatory loading NO-GO: independently verified encoder-byte/loader binding and gate approval required")
    if device not in ("cpu", "cuda"):
        raise ValueError("Explicit device required")
    model = ORMScorer(base_model, revision=base_model_revision).to(device).float()
    model.encoder.requires_grad_(False)
    model.score.load_state_dict(state["head"], strict=True)
    model.eval()
    return model


def load_tokenizer(base_model, *, tokenizer_revision=None):
    require_production_tokenizer(base_model, tokenizer_revision)
    tok = AutoTokenizer.from_pretrained(base_model, **hf_kwargs(base_model, tokenizer_revision))
    tok.padding_side = "left"
    tok.truncation_side = "left"
    return tok
