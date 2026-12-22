"""Guarded local artifact leases; no actual OPT/confirmatory activation.

Public factory facades preserve logical-ID APIs but never resolve a mutable ID
or cache themselves. Only explicitly tagged, independently expected tiny fixtures
can exercise loading in this milestone. No mock detection or verification bypass.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile

import torch
from transformers import GPT2TokenizerFast

from src.utils.checkpoint import canonical, require_sha, sha256, source_identity
from src.utils.revision_pin import OPT_MODEL_ID, OPT_REVISION, require_production_opt

TRUST_SCHEMA = "stable-orm-artifact-trust-v1"
RECEIPT_SCHEMA = "stable-orm-artifact-loader-receipt-v1"
FILES = frozenset({"config.json", "pytorch_model.bin", "tokenizer_config.json",
                   "special_tokens_map.json", "vocab.json", "merges.txt"})
FIXTURES = frozenset({"offline-test", "tiny-random-opt"})
SUPPORTED_RUNTIME = {"transformers": "4.57.3", "tokenizers": "0.22.2", "torch": "2.9.1"}
# Values retained from the immutable release audit, never learned from a supplied directory.
APPROVED_FILES = {
    "pytorch_model.bin": {"size_bytes": 2631639353, "sha256": "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d"},
    "config.json": {"size_bytes": 653, "sha256": "f1aaceefb7d34d346e9b0400d95fdb4970567bcbe1d4aba1068c5402099b644f"},
    "tokenizer_config.json": {"size_bytes": 685, "sha256": "d1e4185b43a0a06421ab7218d5c1a775350bd13024507b34fbed25dcf6c14c6b"},
    "special_tokens_map.json": {"size_bytes": 441, "sha256": "0f3cd5f307a2735cfee31ddf33be88655e8be165ee2cdc26ced966f04258adf0"},
    "vocab.json": {"size_bytes": 898822, "sha256": None, "git_blob_sha1": "0a39732b2d8be8e493cab3da68b68cc3e28221de"},
    "merges.txt": {"size_bytes": 456318, "sha256": None, "git_blob_sha1": "226b0752cac7789c48f0cb3ec53eda48b7be36cc"},
}
CATALOGUE_PROVENANCE = {"reference": "Historical immutable-release metadata audit (not distributed; SHA-256 identifies that audit, not the upstream tree)",
                        "sha256": "78bc98c236dfb6977a7e2114c96ee5ab98a316f302318fe5fe01abc23b583edc"}
MODEL_POLICY = {"model_type": "opt", "hidden_size": 2048, "pad_token_id": 1, "bos_token_id": 2, "eos_token_id": 2}
_REDIRECTS = {"auto_map", "transformers_weights", "quantization_config", "adapter_config", "base_model_name_or_path",
              "tokenizer_file", "fast_tokenizer_files", "vocab_file", "merges_file", "init_kwargs",
              "pretrained_vocab_files_map", "processor_class", "chat_template"}
_ACTIVE = ContextVar("stable_orm_verified_artifact_lease", default=None)


def _strict_json(raw):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate artifact metadata key")
            result[key] = value
        return result
    def number(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Nonfinite artifact metadata")
        return result
    def reject(value):
        raise ValueError("Nonfinite artifact metadata")
    try:
        return json.loads(raw, object_pairs_hook=object_pairs, parse_float=number, parse_constant=reject)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid artifact JSON") from error


def approved_release_catalogue():
    """Partial upstream trust metadata; absent digests are intentionally absent."""
    return {"model_id": OPT_MODEL_ID, "model_revision": OPT_REVISION,
            "tokenizer_id": OPT_MODEL_ID, "tokenizer_revision": OPT_REVISION,
            "loading_inventory": copy.deepcopy(APPROVED_FILES),
            "expected_value_provenance": copy.deepcopy(CATALOGUE_PROVENANCE),
            "actual_local_bytes_verified": False, "production_loading_authorized": False,
            "missing_independent_sha256": sorted(name for name, record in APPROVED_FILES.items() if record["sha256"] is None)}


def validate_trust(raw, *, expected_manifest_sha256):
    """The expected digest is an external trust input, not read from the snapshot."""
    require_sha(expected_manifest_sha256)
    if not isinstance(raw, bytes) or sha256(raw) != expected_manifest_sha256:
        raise ValueError("Independently retained expected artifact manifest digest mismatch")
    trust = _strict_json(raw)
    required = {"schema", "scope", "model_id", "model_revision", "tokenizer_id", "tokenizer_revision",
                "serialization", "files", "provenance", "runtime"}
    if not isinstance(trust, dict) or set(trust) != required or trust["schema"] != TRUST_SCHEMA:
        raise ValueError("Unsupported artifact trust schema")
    if trust["serialization"] != "pytorch-bin":
        raise ValueError("Only the approved unconverted PyTorch .bin loading projection is permitted")
    if trust["scope"] == "synthetic_fixture":
        if (trust["model_id"] not in FIXTURES or trust["tokenizer_id"] != trust["model_id"] or
                trust["model_revision"] is not None or trust["tokenizer_revision"] is not None):
            raise ValueError("Synthetic fixtures cannot claim real OPT release identity")
    elif trust["scope"] == "approved_opt_release":
        require_production_opt(trust["model_id"], trust["model_revision"], trust["tokenizer_revision"])
        if trust["tokenizer_id"] != OPT_MODEL_ID:
            raise ValueError("Wrong tokenizer release")
    else:
        raise ValueError("Unknown artifact trust scope")
    if not isinstance(trust["files"], dict) or set(trust["files"]) != FILES:
        raise ValueError("Exact approved model/tokenizer file inventory required")
    for name, record in trust["files"].items():
        if not isinstance(record, dict) or set(record) != {"size_bytes", "sha256"}:
            raise ValueError("Expected size and independent SHA-256 required for each file")
        require_sha(record["sha256"])
        if type(record["size_bytes"]) is not int or record["size_bytes"] <= 0:
            raise ValueError("Invalid artifact size")
        if trust["scope"] == "synthetic_fixture" and record["size_bytes"] > 1024 * 1024:
            raise ValueError("Fixture artifacts must remain unambiguously tiny")
        if trust["scope"] == "approved_opt_release":
            known = APPROVED_FILES[name]
            if record["size_bytes"] != known["size_bytes"] or (known["sha256"] is not None and record["sha256"] != known["sha256"]):
                raise ValueError("Expected file differs from audited immutable release")
    provenance = trust["provenance"]
    if (not isinstance(provenance, dict) or set(provenance) != {"reference", "sha256"} or
            not isinstance(provenance["reference"], str) or not provenance["reference"].strip()):
        raise ValueError("Explicit independent expected-value provenance required")
    require_sha(provenance["sha256"])
    if trust["runtime"] != SUPPORTED_RUNTIME or any(importlib.metadata.version(k) != v for k, v in SUPPORTED_RUNTIME.items()):
        raise ValueError("Unsupported or mismatched artifact-loader runtime")
    canonical(trust)
    return trust


def _fingerprint(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mode, value.st_nlink,
            value.st_mtime_ns, value.st_ctime_ns)


def _open_directory(path):
    # Do not resolve away a symlink or '..' supplied by a caller.
    value = os.fspath(path)
    if not isinstance(value, str) or not os.path.isabs(value) or os.path.normpath(value) != value or "\x00" in value:
        raise ValueError("Absolute canonical artifact path without traversal required")
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY") or os.open not in os.supports_dir_fd:
        raise NotImplementedError("No-follow directory-FD boundary unavailable")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for component in Path(value).parts[1:]:
            next_fd = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _inventory(fd):
    names = set(os.listdir(fd))
    if names != FILES:
        raise ValueError("Missing/unexpected artifact files; no alternate formats or cache fallback")
    for name in names:
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Artifact must be a regular, unaliased file; links/directories refused")


def _hash_fd(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    digest = hashlib.sha256()
    while block := os.read(fd, 1024 * 1024):
        digest.update(block)
    os.lseek(fd, 0, os.SEEK_SET)
    return digest.hexdigest()


def _token_content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    raise ValueError("Invalid special-token declaration")


class _Lease:
    def __init__(self, source, trust, expected_digest, model_factory, tokenizer_factory):
        self.trust, self.expected_digest = trust, expected_digest
        self.source_path = os.fspath(source)
        self.factories = {"model": model_factory, "tokenizer": tokenizer_factory}
        self.closed, self.loads, self._results = False, [], {}
        self._attempted = set()
        self._fds, self._stamps, self._source_evidence = {}, {}, {}
        self._directory_fds, self._owned_dirs, self._owned_files, self.cleanup_issues = {}, {}, {}, []
        self.container = Path(tempfile.mkdtemp(prefix="stable-orm-artifacts-")).resolve()
        self.path, self.cache = self.container / "snapshot", self.container / "offline-cache"
        info = self.container.lstat()
        self._owned_dirs[self.container] = (info.st_dev, info.st_ino)
        try:
            for directory in [self.path, self.cache]:
                directory.mkdir(mode=0o700)
                info = directory.lstat()
                self._owned_dirs[directory] = (info.st_dev, info.st_ino)
            self._copy(source)
            for name in FILES:
                os.chmod(self.path / name, 0o400)
            for path in [self.path, self.cache, self.container]:
                os.chmod(path, 0o500)
            for key, path in [("container", self.container), ("snapshot", self.path), ("cache", self.cache)]:
                fd = _open_directory(str(path)); self._directory_fds[key] = fd
                self._stamps[key] = _fingerprint(os.fstat(fd))
            for name in FILES:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self._directory_fds["snapshot"])
                self._fds[name] = fd
                self._stamps[name] = _fingerprint(os.fstat(fd))
                if _hash_fd(fd) != trust["files"][name]["sha256"]:
                    raise ValueError("Staged artifact differs from independently expected bytes")
            self._semantics()
            self.check()
        except BaseException:
            self.close(suppress_errors=True)
            raise

    def _copy(self, source):
        fd = _open_directory(source)
        try:
            _inventory(fd)
            before = _fingerprint(os.fstat(fd))
            self.source_directory_identity = {"device": before[0], "inode": before[1]}
            for name in sorted(FILES):
                opened = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    initial = os.fstat(opened)
                    expected = self.trust["files"][name]
                    if not stat.S_ISREG(initial.st_mode) or initial.st_nlink != 1 or initial.st_size != expected["size_bytes"]:
                        raise ValueError("Partial/substituted artifact size/type")
                    digest, count = hashlib.sha256(), 0
                    with (self.path / name).open("xb") as target:
                        info = os.fstat(target.fileno())
                        self._owned_files[name] = (info.st_dev, info.st_ino)
                        while block := os.read(opened, 1024 * 1024):
                            digest.update(block); count += len(block); target.write(block)
                        target.flush(); os.fsync(target.fileno())
                    if (count != expected["size_bytes"] or digest.hexdigest() != expected["sha256"] or
                            _fingerprint(os.fstat(opened)) != _fingerprint(initial) or
                            _fingerprint(os.stat(name, dir_fd=fd, follow_symlinks=False)) != _fingerprint(initial)):
                        raise ValueError("Artifact digest or source snapshot changed during staging")
                    self._source_evidence[name] = {"size_bytes": count, "sha256": digest.hexdigest()}
                finally:
                    os.close(opened)
            _inventory(fd)
            if _fingerprint(os.fstat(fd)) != before:
                raise ValueError("Source inventory changed during verification")
        finally:
            os.close(fd)

    def _bytes(self, name):
        fd = self._fds[name]
        os.lseek(fd, 0, os.SEEK_SET)
        chunks = []
        while block := os.read(fd, 1024 * 1024): chunks.append(block)
        os.lseek(fd, 0, os.SEEK_SET)
        return b"".join(chunks)

    def _semantics(self):
        config = _strict_json(self._bytes("config.json"))
        tokenizer = _strict_json(self._bytes("tokenizer_config.json"))
        special = _strict_json(self._bytes("special_tokens_map.json"))
        vocab = _strict_json(self._bytes("vocab.json"))
        if any(not isinstance(item, dict) for item in [config, tokenizer, special, vocab]):
            raise ValueError("Model/tokenizer configuration objects required")
        if any(set(item) & _REDIRECTS for item in [config, tokenizer, special]):
            raise ValueError("Unapproved loader/config/tokenizer redirection")
        for key, expected in MODEL_POLICY.items():
            if type(config.get(key)) is not type(expected) or config[key] != expected:
                raise ValueError("Incompatible OPT model configuration")
        if (config.get("architectures") != ["OPTForCausalLM"] or tokenizer.get("tokenizer_class") != "GPT2Tokenizer" or
                tokenizer.get("add_bos_token") is not True or not vocab or
                any(not isinstance(k, str) or type(v) is not int or v < 0 for k, v in vocab.items()) or
                len(set(vocab.values())) != len(vocab)):
            raise ValueError("Incompatible tokenizer/model implementation")
        if type(config.get("vocab_size")) is not int or config["vocab_size"] <= max(vocab.values()):
            raise ValueError("Model/tokenizer vocabulary mismatch")
        for name, expected_id in [("bos_token", 2), ("eos_token", 2), ("pad_token", 1)]:
            content = _token_content(special.get(name))
            if vocab.get(content) != expected_id or (name in tokenizer and _token_content(tokenizer[name]) != content):
                raise ValueError("Special token/model pairing mismatch")
        if self.trust["scope"] == "approved_opt_release":
            for key, expected in {"num_hidden_layers": 24, "num_attention_heads": 32, "max_position_embeddings": 2048, "vocab_size": 50272}.items():
                if type(config.get(key)) is not int or config[key] != expected:
                    raise ValueError("Wrong approved OPT capacity")
        self.config, self.vocab_size = config, len(vocab)

    def check(self, *, full_hash=False):
        if self.closed:
            raise ValueError("Artifact lease is closed")
        for key, path in [("container", self.container), ("snapshot", self.path), ("cache", self.cache)]:
            fd = self._directory_fds[key]
            if _fingerprint(os.fstat(fd)) != self._stamps[key] or _fingerprint(os.stat(path, follow_symlinks=False)) != self._stamps[key]:
                raise ValueError("Private snapshot directory replaced or mutated")
        if set(os.listdir(self._directory_fds["container"])) != {"snapshot", "offline-cache"} or os.listdir(self._directory_fds["cache"]):
            raise ValueError("Unexpected cache/fallback activity")
        _inventory(self._directory_fds["snapshot"])
        for name, fd in self._fds.items():
            if (_fingerprint(os.fstat(fd)) != self._stamps[name] or
                    _fingerprint(os.stat(name, dir_fd=self._directory_fds["snapshot"], follow_symlinks=False)) != self._stamps[name]):
                raise ValueError("Verified snapshot artifact replaced or mutated")
            if full_hash and _hash_fd(fd) != self.trust["files"][name]["sha256"]:
                raise ValueError("Verified snapshot content changed")

    def load(self, component, model_name, kwargs):
        if component not in self.factories or component in self._attempted:
            raise ValueError("Unexpected/duplicate loader call")
        if set(kwargs) - {"revision"}:
            raise ValueError("Loader options cannot override verified selection")
        if (model_name != self.trust["model_id"] or kwargs.get("revision") != self.trust[f'{"model" if component == "model" else "tokenizer"}_revision']):
            raise ValueError("Logical release differs from bound snapshot; no path/cache substitution")
        if self.trust["scope"] != "synthetic_fixture":
            raise ValueError("Actual OPT loading and confirmatory inference are not authorized")
        self.check()
        options = {"local_files_only": True, "trust_remote_code": False, "token": False,
                   "force_download": False, "revision": self.trust["model_revision"],
                   "subfolder": "", "cache_dir": str(self.cache)}
        if component == "model":
            options.update(use_safetensors=False, weights_only=True, from_tf=False, from_flax=False, variant=None, device_map=None)
        else:
            options.update(use_fast=True, add_bos_token=True, model_max_length=512, padding_side="left", truncation_side="left")
        self._attempted.add(component)
        value = self.factories[component](str(self.path), **options)
        self.check()
        if component == "model":
            if (not isinstance(value, torch.nn.Module) or getattr(value.config, "hidden_size", None) != 2048 or
                    getattr(value.config, "model_type", None) != "opt" or hasattr(value, "lm_head")):
                raise ValueError("Loaded object is not the frozen 2048-dimensional OPT encoder contract")
            value.requires_grad_(False); value.eval()
        else:
            if (not isinstance(value, GPT2TokenizerFast) or not value.is_fast or value.vocab_size != self.vocab_size or
                    len(value) != self.vocab_size or (value.pad_token_id, value.bos_token_id, value.eos_token_id) != (1, 2, 2) or
                    value.add_bos_token is not True or value.padding_side != "left" or value.truncation_side != "left" or value.model_max_length != 512):
                raise ValueError("Loaded tokenizer differs from approved fast/special-token/input semantics")
        self.loads.append({"component": component, "entrypoint": f"Auto{('Model' if component == 'model' else 'Tokenizer')}.from_pretrained",
                           "logical_id": model_name, "local_source": str(self.path), "options": options,
                           "factory_entrypoint": f"{getattr(self.factories[component], '__module__', type(self.factories[component]).__module__)}.{getattr(self.factories[component], '__qualname__', type(self.factories[component]).__qualname__)}"})
        self._results[component] = value
        return value

    def receipt(self, *, complete=False):
        self.check(full_hash=complete)
        if complete and set(self._results) != {"model", "tokenizer"}:
            raise ValueError("Both verified model and tokenizer must be consumed exactly once")
        return {"schema": RECEIPT_SCHEMA, "scope": self.trust["scope"],
                "expected_manifest_sha256": self.expected_digest, "expected_value_provenance": copy.deepcopy(self.trust["provenance"]),
                "logical_model_id": self.trust["model_id"], "logical_tokenizer_id": self.trust["tokenizer_id"],
                "model_revision": self.trust["model_revision"], "tokenizer_revision": self.trust["tokenizer_revision"],
                "source_directory": self.source_path, "source_directory_identity": copy.deepcopy(self.source_directory_identity),
                "snapshot_identity_sha256": sha256(canonical(self._source_evidence)),
                "observed_files": copy.deepcopy(self._source_evidence), "private_snapshot": str(self.path),
                "verified_at_utc": datetime.now(timezone.utc).isoformat(), "serialization": "pytorch-bin",
                "runtime": copy.deepcopy(self.trust["runtime"]),
                "executing_source_sha256": source_identity(Path(__file__).resolve().parents[2]),
                "loader_calls": copy.deepcopy(self.loads),
                "status": {"expected_digest_matched": True, "local_bytes_matched": True,
                           "synthetic_fixture_verified": self.trust["scope"] == "synthetic_fixture",
                           "guarded_loader_paths_bound": complete, "actual_opt_bytes_independently_verified": False,
                           "exact_hf_consumed_bytes_attested": False, "confirmatory_inference_approved": False},
                "limitations": ["No authenticity attestation; expected roots must be independently retained",
                                "No guarantee against active same-UID/privileged/process-memory or malicious-loader adversaries",
                                "Actual HF model I/O and mmap-backed storage lifetime not validated; no certified use after lease"]}

    def close(self, *, suppress_errors=False):
        if self.closed:
            return
        self.closed = True
        issues = []
        # A rejected namespace is NOT authorization to delete its replacement.
        # Preserve unknown objects/forensic state instead. Active same-UID races
        # after these checks remain outside the stated exclusive-owner model.
        owned = True
        try:
            for path, identity in self._owned_dirs.items():
                info = path.lstat()
                if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != identity:
                    owned = False
            if owned:
                expected_children = {p.name for p in self._owned_dirs if p.parent == self.container}
                if set(os.listdir(self.container)) != expected_children:
                    owned = False
                if self.path in self._owned_dirs:
                    if set(os.listdir(self.path)) != set(self._owned_files):
                        owned = False
                    for name, identity in self._owned_files.items():
                        info = (self.path / name).lstat()
                        if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != identity:
                            owned = False
                if self.cache in self._owned_dirs and os.listdir(self.cache):
                    owned = False
        except OSError as error:
            owned = False
            issues.append(f"Cannot establish cleanup ownership: {type(error).__name__}")
        if not owned:
            issues.append("Private namespace ownership lost; replacement untouched and forensic state retained")
        if owned:
            # chmod via validated descriptors only, never through substituted paths.
            for path, identity in self._owned_dirs.items():
                opened = None
                try:
                    opened = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                    info = os.fstat(opened)
                    if (info.st_dev, info.st_ino) != identity:
                        raise ValueError("Cleanup inode changed")
                    os.fchmod(opened, 0o700)
                except (OSError, ValueError) as error:
                    owned = False
                    issues.append(f"Cleanup permission/identity failure: {type(error).__name__}")
                finally:
                    if opened is not None:
                        os.close(opened)
        # Close all held descriptors even when chmod/identity checks fail.
        for fd in [*self._fds.values(), *self._directory_fds.values()]:
            try:
                os.close(fd)
            except OSError as error:
                issues.append(f"Descriptor cleanup failed: {type(error).__name__}")
        if owned:
            try:
                info = self.container.lstat()
                if (info.st_dev, info.st_ino) != self._owned_dirs[self.container] or not stat.S_ISDIR(info.st_mode):
                    raise ValueError("Cleanup container replaced")
                shutil.rmtree(self.container)
            except (OSError, ValueError) as error:
                issues.append(f"Private candidate retained: {type(error).__name__}")
        self.cleanup_issues = issues
        if issues and not suppress_errors:
            raise RuntimeError("Artifact cleanup failed closed: " + "; ".join(issues))


@contextmanager
def fixture_artifact_lease(source, expected_manifest, *, expected_manifest_sha256,
                           model_factory, tokenizer_factory):
    """Only tiny independently expected fixtures; never activates real OPT loading."""
    trust = validate_trust(expected_manifest, expected_manifest_sha256=expected_manifest_sha256)
    if trust["scope"] != "synthetic_fixture":
        raise ValueError("Actual artifact verification/loading requires separate authorization and complete independent evidence")
    if _ACTIVE.get() is not None or not callable(model_factory) or not callable(tokenizer_factory):
        raise ValueError("One explicit fixture lease and both instrumented factories required")
    # Detect unsupported no-follow primitives/invalid source before allocating a
    # private candidate whose cleanup might require those same primitives.
    probe = _open_directory(source)
    try:
        _inventory(probe)
    finally:
        os.close(probe)
    lease = _Lease(source, trust, expected_manifest_sha256, model_factory, tokenizer_factory)
    token = _ACTIVE.set(lease)
    completed = False
    try:
        yield lease
        lease.final_receipt = lease.receipt(complete=True)
        for result in lease._results.values():
            result._stable_orm_artifact_receipt = copy.deepcopy(lease.final_receipt)
        completed = True
    finally:
        _ACTIVE.reset(token)
        lease.close(suppress_errors=not completed)


def _dispatch(component, model_name, kwargs):
    lease = _ACTIVE.get()
    if model_name not in FIXTURES:
        # Local filesystem paths and near-match aliases never replace logical IDs.
        require_production_opt(model_name, kwargs.get("revision"), kwargs.get("revision"))
        raise ValueError("Verified production artifact binding unavailable; actual OPT execution is not authorized")
    if lease is None:
        raise ValueError("Verified local artifact lease required; no HF model-ID/cache/network fallback")
    return lease.load(component, model_name, kwargs)


class AutoModel:
    """Fail-closed shared dependency; old tests may replace it explicitly."""
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        return _dispatch("model", model_name, kwargs)


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model_name, **kwargs):
        return _dispatch("tokenizer", model_name, kwargs)
