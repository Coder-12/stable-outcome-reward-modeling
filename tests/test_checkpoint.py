"""CPU-only adversarial head bundle fixtures; no model-byte certification."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from src.models.orm_scorer import ORMScorer
from src.utils.checkpoint import (canonical, file_sha256, load_head, read_checkpoint,
                                  save_checkpoint, sha256, verify_encoder_bytes, PUBLISHED_OPT_LFS_SHA256)
from src.utils.revision_pin import OPT_MODEL_ID, OPT_REVISION


def identity():
    return {"model_id": OPT_MODEL_ID, "model_revision": OPT_REVISION,
            "tokenizer_id": OPT_MODEL_ID, "tokenizer_revision": OPT_REVISION,
            "encoder_artifact": {"filename": "pytorch_model.bin", "published_lfs_sha256": PUBLISHED_OPT_LFS_SHA256,
                                 "local_verification": None},
            "source_sha256": "2" * 64, "dataset_sha256": {"train": "3" * 64, "validation": "4" * 64},
            "feature_cache_sha256": None, "run_config": {"seed": 42, "fixture": True}}


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2048)
        self.value = nn.Parameter(torch.ones(2048))
        self.dropout = nn.Dropout(0.5)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.dropout(input_ids.float().unsqueeze(-1) * self.value))


def model():
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=Encoder()):
        scorer = ORMScorer(OPT_MODEL_ID, revision=OPT_REVISION)
    scorer.encoder.requires_grad_(False)
    scorer.eval()
    return scorer


def rewrite(path, *, manifest_change=None, state_change=None):
    manifest = json.loads((path / "manifest.json").read_text())
    if state_change:
        state = torch.load(path / "state.pt", weights_only=True)
        state_change(state)
        torch.save(state, path / "state.pt")
        manifest["payload_sha256"] = file_sha256(path / "state.pt")
    if manifest_change:
        manifest_change(manifest)
    raw = canonical(manifest)
    (path / "manifest.json").write_bytes(raw)
    return sha256(raw)


def test_roundtrip_encoder_identity_and_exact_synthetic_scores(tmp_path):
    m = model()
    ids = torch.tensor([[0, 3, 4], [0, 0, 7]])
    mask = (ids != 0).long()
    before = m(ids, mask).detach().clone()
    encoder = {k: (id(p), p.detach().clone()) for k, p in m.encoder.named_parameters()}
    digest = save_checkpoint(tmp_path / "head", m, identity=identity())
    with torch.no_grad():
        m.score.weight.add_(10)
    load_head(m, tmp_path / "head", expected_identity=identity(), expected_manifest_sha256=digest)
    assert torch.equal(m(ids, mask), before)
    for key, param in m.encoder.named_parameters():
        assert id(param) == encoder[key][0]
        assert torch.equal(param, encoder[key][1])
    state = torch.load(tmp_path / "head/state.pt", weights_only=True)
    assert set(state["head"]) == {"weight", "bias"}
    assert sum(v.numel() for v in state["head"].values()) == 2049
    with pytest.raises(FileExistsError):
        save_checkpoint(tmp_path / "head", m, identity=identity())


@pytest.mark.parametrize("wrapped", [False, True])
def test_legacy_full_state_is_rejected(tmp_path, wrapped):
    m = model()
    torch.save({"model_state": m.state_dict()} if wrapped else m.state_dict(), tmp_path / "legacy.pt")
    with pytest.raises(ValueError, match="legacy/full-state"):
        load_head(m, tmp_path / "legacy.pt", expected_identity=identity(), expected_manifest_sha256="0" * 64)


@pytest.mark.parametrize("change", [
    lambda m: m.pop("schema"), lambda m: m.update(schema="stale-v0"),
    lambda m: m["identity"].update(model_revision="0" * 40),
    lambda m: m["identity"].update(tokenizer_revision="0" * 40),
    lambda m: m["identity"].update(model_id="other-model"),
    lambda m: m["identity"].update(source_sha256="5" * 64),
    lambda m: m["identity"]["run_config"].update(seed=43),
    lambda m: m["identity"]["dataset_sha256"].update(train="5" * 64),
    lambda m: m["identity"].update(feature_cache_sha256="5" * 64),
])
def test_incompatible_metadata_even_with_recomputed_bundle_digest(tmp_path, change):
    p = tmp_path / "head"
    save_checkpoint(p, model(), identity=identity())
    digest = rewrite(p, manifest_change=change)
    with pytest.raises(ValueError):
        read_checkpoint(p, expected_identity=identity(), expected_manifest_sha256=digest)


@pytest.mark.parametrize("change", [
    lambda s: s["head"].update({"encoder.value": torch.ones(2048)}),
    lambda s: s["head"].pop("bias"),
    lambda s: s["head"].update(weight=torch.ones(1, 3)),
    lambda s: s["head"].update(weight=torch.ones(1, 2048, dtype=torch.float64)),
    lambda s: s["head"].update(bias=torch.tensor([float("nan")])),
    lambda s: s.update(model_state={}),
])
def test_corrupt_head_fails_before_model_mutation(tmp_path, change):
    p = tmp_path / "head"
    m = model()
    before = copy.deepcopy(m.state_dict())
    save_checkpoint(p, m, identity=identity())
    digest = rewrite(p, state_change=change)
    with pytest.raises(ValueError):
        load_head(m, p, expected_identity=identity(), expected_manifest_sha256=digest)
    for key, tensor in m.state_dict().items():
        assert torch.equal(tensor, before[key])


def test_manifest_tampering_detected_by_external_digest(tmp_path):
    p = tmp_path / "head"
    digest = save_checkpoint(p, model(), identity=identity())
    rewrite(p, manifest_change=lambda m: m["identity"]["run_config"].update(seed=99))
    with pytest.raises(ValueError, match="manifest digest"):
        read_checkpoint(p, expected_identity=identity(), expected_manifest_sha256=digest)


def test_payload_corruption_and_missing_files(tmp_path):
    p = tmp_path / "head"
    digest = save_checkpoint(p, model(), identity=identity())
    (p / "state.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="payload digest"):
        read_checkpoint(p, expected_identity=identity(), expected_manifest_sha256=digest)
    (p / "state.pt").unlink()
    with pytest.raises(ValueError):
        read_checkpoint(p, expected_identity=identity(), expected_manifest_sha256=digest)


def test_byte_evidence_is_explicit_and_unverified_is_never_certified(tmp_path):
    i = identity()
    with pytest.raises(ValueError, match="not been independently verified"):
        verify_encoder_bytes(i, "not-read", "not-read")
    # Synthetic interface check only. These bytes are explicitly NOT OPT weights.
    artifact, evidence = tmp_path / "synthetic.bin", tmp_path / "evidence.json"
    artifact.write_bytes(b"synthetic byte fixture")
    evidence.write_text('{"scope":"synthetic-only"}')
    i["encoder_artifact"]["published_lfs_sha256"] = file_sha256(artifact)
    i["encoder_artifact"]["local_verification"] = {"sha256": file_sha256(artifact),
        "size_bytes": artifact.stat().st_size, "evidence_sha256": file_sha256(evidence)}
    verify_encoder_bytes(i, artifact, evidence)
    artifact.write_bytes(b"other")
    with pytest.raises(ValueError):
        verify_encoder_bytes(i, artifact, evidence)


def test_atomic_save_failure_leaves_no_partial_bundle(tmp_path):
    with patch("src.utils.checkpoint.torch.save", side_effect=OSError("simulated write failure")):
        with pytest.raises(OSError, match="simulated write failure"):
            save_checkpoint(tmp_path / "head", model(), identity=identity())
    assert list(tmp_path.iterdir()) == []


def test_corrupt_serialization_rejected_even_with_recomputed_digests(tmp_path):
    p = tmp_path / "head"
    save_checkpoint(p, model(), identity=identity())
    (p / "state.pt").write_bytes(b"not a torch serialization")
    digest = rewrite(p, manifest_change=lambda m: m.update(payload_sha256=file_sha256(p / "state.pt")))
    with pytest.raises(ValueError, match="Corrupt or unsafe"):
        read_checkpoint(p, expected_identity=identity(), expected_manifest_sha256=digest)


def test_full_encoder_cannot_be_smuggled_into_training_container(tmp_path):
    with pytest.raises(ValueError, match="no model/encoder"):
        save_checkpoint(tmp_path / "head", model(), identity=identity(), training_state={"encoder": {}})


def test_production_rejects_forged_published_artifact_metadata():
    from src.utils.checkpoint import require_production_artifact
    expected = identity()
    require_production_artifact(expected)
    assert expected["encoder_artifact"]["local_verification"] is None
    expected["encoder_artifact"]["published_lfs_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="audited published metadata"):
        require_production_artifact(expected)
