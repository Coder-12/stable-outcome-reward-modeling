"""Versioned head-only bundles. Digests ensure integrity, not author authenticity.

The expected identity and manifest SHA must come from an independently retained
run record, never from the checkpoint being checked. No legacy fallback exists.
"""
from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import torch

from src.utils.revision_pin import OPT_MODEL_ID, OPT_REVISION, require_production_opt

SCHEMA = "stable-orm-head-v1"
# Upstream metadata from the immutable release; NOT a local byte verification.
PUBLISHED_OPT_LFS_SHA256 = "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d"
PUBLISHED_OPT_SIZE = 2631639353
HEAD_SHAPES = {"weight": (1, 2048), "bias": (1,)}
IDENTITY_KEYS = {"model_id", "model_revision", "tokenizer_id", "tokenizer_revision",
                 "encoder_artifact", "source_sha256", "dataset_sha256",
                 "feature_cache_sha256", "run_config"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_sha(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA-256")


def source_identity(root):
    """Content identity includes uncommitted production Python and YAML sources."""
    root = Path(root)
    files = sorted([*root.glob("src/**/*.py"), *root.glob("configs/**/*.yaml")])
    if not files:
        raise ValueError("Empty source snapshot")
    return sha256(canonical({str(p.relative_to(root)): file_sha256(p) for p in files}))


def validate_identity(identity):
    if not isinstance(identity, dict) or set(identity) != IDENTITY_KEYS:
        raise ValueError("Missing/unexpected run identity fields")
    require_production_opt(identity["model_id"], identity["model_revision"], identity["tokenizer_revision"])
    if identity["tokenizer_id"] != OPT_MODEL_ID:
        raise ValueError("Wrong tokenizer identity")
    require_sha(identity["source_sha256"])
    datasets = identity["dataset_sha256"]
    if not isinstance(datasets, dict) or set(datasets) != {"train", "validation"}:
        raise ValueError("Both training and validation dataset identities required")
    for value in datasets.values():
        require_sha(value)
    if identity["feature_cache_sha256"] is not None:
        require_sha(identity["feature_cache_sha256"])
    artifact = identity["encoder_artifact"]
    if not isinstance(artifact, dict) or set(artifact) != {"filename", "published_lfs_sha256", "local_verification"}:
        raise ValueError("Explicit encoder artifact/evidence status required")
    if not isinstance(artifact["filename"], str) or not artifact["filename"]:
        raise ValueError("Encoder artifact filename required")
    require_sha(artifact["published_lfs_sha256"])
    evidence = artifact["local_verification"]
    if evidence is not None:
        if not isinstance(evidence, dict) or set(evidence) != {"sha256", "size_bytes", "evidence_sha256"}:
            raise ValueError("Invalid local byte-verification evidence")
        require_sha(evidence["sha256"])
        require_sha(evidence["evidence_sha256"])
        if evidence["sha256"] != artifact["published_lfs_sha256"]:
            raise ValueError("Local artifact differs from published checksum")
        if type(evidence["size_bytes"]) is not int or evidence["size_bytes"] <= 0:
            raise ValueError("Invalid artifact byte size")
    if not isinstance(identity["run_config"], dict) or not identity["run_config"]:
        raise ValueError("Run configuration required")
    canonical(identity)  # Reject non-JSON and nonfinite metadata.


def require_production_artifact(identity):
    validate_identity(identity)
    artifact = identity["encoder_artifact"]
    if (artifact["filename"] != "pytorch_model.bin" or
            artifact["published_lfs_sha256"] != PUBLISHED_OPT_LFS_SHA256):
        raise ValueError("Encoder artifact differs from audited published metadata")
    evidence = artifact["local_verification"]
    if evidence is not None and evidence["size_bytes"] != PUBLISHED_OPT_SIZE:
        raise ValueError("Encoder byte size differs from audited published metadata")


def verify_encoder_bytes(identity, artifact_path, evidence_path):
    """Future authorized preflight; reads supplied bytes, never downloads them.

    This verifies content equality only. The caller owns the independent trust
    and loader-to-artifact binding decision; an editable evidence JSON is no
    attestation of origin or of which bytes an HF loader actually consumed.
    """
    validate_identity(identity)
    artifact = identity["encoder_artifact"]
    evidence = artifact["local_verification"]
    if evidence is None:
        raise ValueError("Encoder bytes have not been independently verified")
    if (file_sha256(evidence_path) != evidence["evidence_sha256"] or
            Path(artifact_path).stat().st_size != evidence["size_bytes"] or
            file_sha256(artifact_path) != evidence["sha256"]):
        raise ValueError("Encoder artifact/evidence mismatch")


def validate_head(state):
    if not isinstance(state, dict) or set(state) != set(HEAD_SHAPES):
        raise ValueError("Only scalar-head weight and bias are permitted")
    for key, shape in HEAD_SHAPES.items():
        tensor = state[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or
                tuple(tensor.shape) != shape or tensor.dtype != torch.float32 or
                not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid head tensor: {key}")
    if sum(t.numel() for t in state.values()) != 2049:
        raise ValueError("Head must have exactly 2049 parameters")


def validate_model_head(model):
    validate_head(model.score.state_dict())
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise ValueError("Encoder must be frozen before checkpoint loading/saving")
    if set(dict(model.score.named_parameters())) != set(HEAD_SHAPES):
        raise ValueError("Unexpected head parameters")


def _validate_training_container(state):
    if state is None:
        return
    required = {"boundary", "contract", "global_step", "attempted_updates", "validated_steps", "events",
                "optimizer", "scheduler", "scaler", "sampler", "rng"}
    if not isinstance(state, dict) or set(state) != required:
        raise ValueError("Unexpected resumable-state fields; no model/encoder state permitted")
    opt = state["optimizer"]
    if not isinstance(opt, dict) or set(opt) != {"state", "param_groups"}:
        raise ValueError("Invalid head optimizer state")
    if set(opt["state"]) not in (set(), {0, 1}):
        raise ValueError("Only head optimizer state permitted")
    for index, value in opt["state"].items():
        if not isinstance(value, dict) or set(value) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("Unexpected optimizer tensor state")
        shape = HEAD_SHAPES["weight" if index == 0 else "bias"]
        for key in ("exp_avg", "exp_avg_sq"):
            tensor = value[key]
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != torch.float32:
                raise ValueError("Optimizer tensor is not scalar-head state")


def rename_directory_no_replace(source, destination):
    """Publish a completed directory atomically without ever replacing a target.

    Requires a single kernel no-replace operation. Unsupported OS/filesystem
    means fail closed, never a racy exists()+os.rename fallback.
    """
    source, destination = Path(source), Path(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        syscall = libc.renamex_np
        syscall.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        syscall.restype = ctypes.c_int
        result = syscall(os.fsencode(source), os.fsencode(destination), 0x4)  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        try:
            syscall = libc.renameat2
        except AttributeError as error:
            raise NotImplementedError("Atomic no-replace directory publishing unavailable") from error
        syscall.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_uint,
        ]
        syscall.restype = ctypes.c_int
        result = syscall(-100, os.fsencode(source), -100, os.fsencode(destination), 1)  # RENAME_NOREPLACE
    else:
        raise NotImplementedError("Atomic no-replace directory publishing unavailable")
    if result:
        failure = ctypes.get_errno()
        if failure in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError(failure, os.strerror(failure), str(destination))
        if failure in (errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP):
            raise NotImplementedError("Filesystem does not support atomic no-replace publishing")
        raise OSError(failure, os.strerror(failure), str(destination))


def save_checkpoint(path, model, *, identity, training_state=None):
    """Publish a new immutable directory by atomic rename on the same filesystem."""
    validate_identity(identity)
    validate_model_head(model)
    _validate_training_container(training_state)
    head = {key: value.detach().cpu().clone() for key, value in model.score.state_dict().items()}
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        with (temp / "state.pt").open("wb") as stream:
            torch.save({"head": head, "training_state": training_state}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        manifest = {"schema": SCHEMA, "identity": identity,
                    "payload_sha256": file_sha256(temp / "state.pt")}
        raw = canonical(manifest)
        with (temp / "manifest.json").open("wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        directory_fd = os.open(temp, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        rename_directory_no_replace(temp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return sha256(raw)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def read_checkpoint(path, *, expected_identity, expected_manifest_sha256):
    validate_identity(expected_identity)
    require_sha(expected_manifest_sha256)
    path = Path(path)
    if not path.is_dir() or {p.name for p in path.iterdir()} != {"manifest.json", "state.pt"}:
        raise ValueError("Expected a head-only bundle; legacy/full-state checkpoints are uncertified")
    raw = (path / "manifest.json").read_bytes()
    if sha256(raw) != expected_manifest_sha256:
        raise ValueError("Checkpoint manifest digest mismatch")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "identity", "payload_sha256"}:
        raise ValueError("Invalid checkpoint manifest")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported/missing checkpoint schema")
    validate_identity(manifest["identity"])
    if canonical(manifest["identity"]) != canonical(expected_identity):
        raise ValueError("Checkpoint source/configuration/provenance mismatch")
    require_sha(manifest["payload_sha256"])
    # Hash the exact bytes subsequently deserialized, avoiding a hash/load race.
    payload = (path / "state.pt").read_bytes()
    if sha256(payload) != manifest["payload_sha256"]:
        raise ValueError("Checkpoint payload digest mismatch")
    try:
        state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("Corrupt or unsafe checkpoint payload") from error
    if not isinstance(state, dict) or set(state) != {"head", "training_state"}:
        raise ValueError("Unexpected checkpoint payload fields")
    validate_head(state["head"])
    _validate_training_container(state["training_state"])
    return state


def load_head(model, path, *, expected_identity, expected_manifest_sha256):
    state = read_checkpoint(path, expected_identity=expected_identity,
                            expected_manifest_sha256=expected_manifest_sha256)
    validate_model_head(model)
    # Never call model.load_state_dict; the encoder is unreachable from this map.
    model.score.load_state_dict(state["head"], strict=True)
    return state["training_state"]


def load_expected_identity(path):
    identity = json.loads(Path(path).read_text())
    validate_identity(identity)
    return identity
