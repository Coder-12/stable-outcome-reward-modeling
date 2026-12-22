"""Tiny-file binding evidence; no actual OPT weights/cache/network/GPU.

Expected records are authored from literal fixture bytes BEFORE local writes.
Factories independently read staged bytes; tests do not accept a boolean preflight
as evidence of consumption. Raw tokenizer loading uses only the tiny local fixture.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import AutoTokenizer as HFAutoTokenizer, AutoModel as HFAutoModel

from src.utils import artifact_loader as loader
from src.models.orm_scorer import ORMScorer
from src.utils.revision_pin import OPT_MODEL_ID, OPT_REVISION


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def fixture_bytes():
    # Explicit independent oracle: a -> ID4, b -> ID5, encoder multiplier 1/8.
    config = {"model_type": "opt", "hidden_size": 2048, "pad_token_id": 1, "bos_token_id": 2, "eos_token_id": 2,
              "vocab_size": 8, "num_hidden_layers": 1, "num_attention_heads": 1,
              "max_position_embeddings": 2048, "architectures": ["OPTForCausalLM"], "torch_dtype": "float32"}
    vocab = {"<unused>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "a": 4, "b": 5, "Ġ": 6, "c": 7}
    special = {"bos_token": "</s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>"}
    return {"config.json": encoded(config), "pytorch_model.bin": b'{"synthetic_fixture":true,"value":0.125}\n',
            "tokenizer_config.json": encoded({"tokenizer_class": "GPT2Tokenizer", "add_bos_token": True, **special}),
            "special_tokens_map.json": encoded(special), "vocab.json": encoded(vocab), "merges.txt": b"#version: 0.2\n"}


def expected_manifest(files):
    # Never read the untrusted directory to obtain an expected answer.
    return {"schema": "stable-orm-artifact-trust-v1", "scope": "synthetic_fixture",
        "model_id": "offline-test", "model_revision": None, "tokenizer_id": "offline-test", "tokenizer_revision": None,
        "serialization": "pytorch-bin", "runtime": {"torch": "2.9.1", "transformers": "4.57.3", "tokenizers": "0.22.2"},
        "provenance": {"reference": "independently authored tiny fixture definition in test_artifact_loader.py",
                       "sha256": digest(b"independently authored tiny fixture definition v1")},
        "files": {name: {"sha256": digest(raw), "size_bytes": len(raw)} for name, raw in files.items()}}


def setup_source(tmp_path, files=None):
    files = fixture_bytes() if files is None else files
    trust = encoded(expected_manifest(files))
    source = tmp_path / "source"; source.mkdir()
    for name, raw in files.items(): (source / name).write_bytes(raw)
    return source, trust, digest(trust), files


class FixtureEncoder(nn.Module):
    def __init__(self, config, value):
        super().__init__()
        self.config = SimpleNamespace(**config)
        self.scale_vector = nn.Parameter(torch.full((2048,), value))
        self.dropout = nn.Dropout(0.9)
    def forward(self, input_ids, attention_mask):
        assert not self.training
        return SimpleNamespace(last_hidden_state=self.dropout(input_ids.float().unsqueeze(-1) * self.scale_vector))


class ConsumingFactories:
    def __init__(self, expected):
        self.expected, self.calls, self.reads = expected, [], []
    def read(self, folder, names):
        result = {}
        for name in names:
            data = (Path(folder) / name).read_bytes()
            # Independent expected-byte/digest comparison inside the consumption witness.
            assert data == self.expected[name]
            self.reads.append((name, digest(data)))
            result[name] = data
        return result
    def model(self, folder, **options):
        self.calls.append(("model", folder, options))
        data = self.read(folder, ["config.json", "pytorch_model.bin"])
        weights = json.loads(data["pytorch_model.bin"])
        assert weights["synthetic_fixture"] is True
        return FixtureEncoder(json.loads(data["config.json"]), weights["value"])
    def tokenizer(self, folder, **options):
        self.calls.append(("tokenizer", folder, options))
        self.read(folder, ["config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"])
        return HFAutoTokenizer.from_pretrained(folder, **options)


def lease(source, trust, expected, factories):
    return loader.fixture_artifact_lease(str(source), trust, expected_manifest_sha256=expected,
        model_factory=factories.model, tokenizer_factory=factories.tokenizer)


def load_pair():
    scorer = ORMScorer("offline-test")  # Existing constructor, forward and Linear(2048,1).
    tokenizer = loader.AutoTokenizer.from_pretrained("offline-test")
    return scorer, tokenizer


def test_verified_fixture_bytes_drive_encoder_tokenizer_and_unchanged_scalar_forward(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with lease(source, trust, expected, factories) as bound:
        scorer, tokenizer = load_pair()
        assert bound.path != source and bound.path.is_dir()
        assert {name for name, _ in factories.reads} == set(files)
        assert torch.equal(scorer.encoder.scale_vector, torch.full((2048,), 0.125))
        assert all(not p.requires_grad for p in scorer.encoder.parameters()) and not scorer.encoder.training
        assert sum(p.numel() for p in scorer.score.parameters()) == 2049
        assert tokenizer("ab", add_special_tokens=True)["input_ids"] == [2, 4, 5]
        assert tokenizer("a", max_length=512, padding="max_length", truncation=True)["attention_mask"][-2:] == [1, 1]
        with torch.no_grad():
            scorer.score.weight.zero_(); scorer.score.weight[0, 0] = 1; scorer.score.bias.zero_()
            scores = scorer(torch.tensor([[1, 2, 4], [1, 2, 5]]), torch.tensor([[0, 1, 1], [0, 1, 1]]))
        assert torch.equal(scores, torch.tensor([0.5, 0.625]))
        snapshot = bound.path
    assert not snapshot.exists()
    receipt = scorer.encoder._stable_orm_artifact_receipt
    assert receipt == tokenizer._stable_orm_artifact_receipt == bound.final_receipt
    assert receipt["observed_files"] == expected_manifest(files)["files"]
    assert receipt["status"] == {"expected_digest_matched": True, "local_bytes_matched": True,
        "synthetic_fixture_verified": True, "guarded_loader_paths_bound": True,
        "actual_opt_bytes_independently_verified": False, "exact_hf_consumed_bytes_attested": False,
        "confirmatory_inference_approved": False}
    assert receipt["logical_model_id"] == "offline-test" and receipt["model_revision"] is None
    with pytest.raises(ValueError, match="closed"): bound.check()


def test_exact_private_path_and_fixed_loader_options_no_selection_override(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with lease(source, trust, expected, factories) as bound:
        load_pair()
        for component, folder, options in factories.calls:
            assert folder == str(bound.path) and Path(folder).is_dir() and Path(folder) != source
            common = {"local_files_only": True, "trust_remote_code": False, "token": False, "force_download": False,
                      "revision": None, "subfolder": "", "cache_dir": str(bound.cache)}
            if component == "model":
                assert options == {**common, "use_safetensors": False, "weights_only": True, "from_tf": False,
                                   "from_flax": False, "variant": None, "device_map": None}
            else:
                assert options == {**common, "use_fast": True, "add_bos_token": True, "model_max_length": 512,
                                   "padding_side": "left", "truncation_side": "left"}
            assert "dtype" not in options and "torch_dtype" not in options
        assert stat_mode(bound.path) == 0o500
        assert all(stat_mode(bound.path / name) == 0o400 for name in files)


def stat_mode(path):
    return path.stat().st_mode & 0o777


@pytest.mark.parametrize("kind", ["same-size-wrong-bytes", "truncated", "missing", "extra", "safetensors", "tokenizer-substitution"])
def test_wrong_partial_missing_unexpected_or_alternate_artifacts_refused(tmp_path, kind):
    source, trust, expected, files = setup_source(tmp_path)
    if kind == "same-size-wrong-bytes": (source / "pytorch_model.bin").write_bytes(files["pytorch_model.bin"].replace(b"0.125", b"0.875"))
    elif kind == "truncated": (source / "pytorch_model.bin").write_bytes(files["pytorch_model.bin"][:-1])
    elif kind == "missing": (source / "merges.txt").unlink()
    elif kind == "extra": (source / "adapter_config.json").write_text('{}')
    elif kind == "safetensors": (source / "model.safetensors").write_bytes((source / "pytorch_model.bin").read_bytes()); (source / "pytorch_model.bin").unlink()
    else: (source / "vocab.json").write_bytes(files["vocab.json"].replace(b'"a":4', b'"a":5'))
    factories = ConsumingFactories(files)
    with pytest.raises((ValueError, OSError)):
        with lease(source, trust, expected, factories): load_pair()
    assert not factories.calls


@pytest.mark.parametrize("kind", ["file-symlink", "root-symlink", "ancestor-symlink", "traversal", "relative", "hardlink"])
def test_filesystem_alias_traversal_and_cache_escape_rejected(tmp_path, kind):
    source, trust, expected, files = setup_source(tmp_path)
    chosen = str(source)
    if kind == "file-symlink":
        target = tmp_path / "external.bin"; target.write_bytes(files["pytorch_model.bin"])
        (source / "pytorch_model.bin").unlink(); (source / "pytorch_model.bin").symlink_to(target)
    elif kind == "root-symlink":
        alias = tmp_path / "cache-alias"; alias.symlink_to(source); chosen = str(alias)
    elif kind == "ancestor-symlink":
        parent = tmp_path / "ancestor"; parent.symlink_to(tmp_path); chosen = str(parent / "source")
    elif kind == "traversal": chosen = str(source / ".." / "source")
    elif kind == "relative": chosen = "source"
    else: os.link(source / "pytorch_model.bin", tmp_path / "external.bin")
    factories = ConsumingFactories(files)
    with pytest.raises((ValueError, OSError)):
        with loader.fixture_artifact_lease(chosen, trust, expected_manifest_sha256=expected, model_factory=factories.model, tokenizer_factory=factories.tokenizer): load_pair()
    assert not factories.calls


@pytest.mark.parametrize("kind", ["missing-expected-digest", "wrong-root", "self-consistent-forgery", "wrong-revision", "real-identity", "wrong-format", "wrong-runtime", "missing-file-digest", "path-in-inventory"])
def test_trust_root_and_scope_refusals(tmp_path, kind):
    source, raw, expected, files = setup_source(tmp_path)
    trust = json.loads(raw)
    if kind == "missing-expected-digest": expected = None
    elif kind == "wrong-root": expected = "0" * 64
    elif kind == "self-consistent-forgery": trust["files"]["pytorch_model.bin"]["sha256"] = "1" * 64  # retained root stays unchanged
    elif kind == "wrong-revision": trust["model_revision"] = OPT_REVISION
    elif kind == "real-identity": trust.update(model_id=OPT_MODEL_ID, tokenizer_id=OPT_MODEL_ID)
    elif kind == "wrong-format": trust["serialization"] = "safetensors"
    elif kind == "wrong-runtime": trust["runtime"]["transformers"] = "unreviewed"
    elif kind == "missing-file-digest": trust["files"]["merges.txt"]["sha256"] = None
    else: trust["files"]["../escape.bin"] = trust["files"].pop("pytorch_model.bin")
    raw = encoded(trust)
    if kind not in {"missing-expected-digest", "wrong-root", "self-consistent-forgery"}: expected = digest(raw)
    factories = ConsumingFactories(files)
    with pytest.raises(ValueError):
        with lease(source, raw, expected, factories): load_pair()
    assert not factories.calls


def test_partial_approved_catalogue_does_not_fabricate_missing_sha_or_local_verification():
    metadata = loader.approved_release_catalogue()
    assert metadata["missing_independent_sha256"] == ["merges.txt", "vocab.json"]
    assert metadata["loading_inventory"]["merges.txt"]["sha256"] is None
    assert metadata["loading_inventory"]["vocab.json"]["sha256"] is None
    assert metadata["loading_inventory"]["pytorch_model.bin"] == {
        "size_bytes": 2631639353, "sha256": "cf7d5c970d6ddbd3b03009b397c0422e147edd5c8020d47a8d2fac0b11a3b08d"}
    assert metadata["actual_local_bytes_verified"] is False and metadata["production_loading_authorized"] is False


@pytest.mark.parametrize("file,key,value", [
    ("config.json", "hidden_size", 1024), ("config.json", "model_type", "gpt2"),
    ("config.json", "transformers_weights", "elsewhere.bin"),
    ("config.json", "auto_map", {"AutoModel": "remote.Model"}),
    ("config.json", "quantization_config", {"bits": 4}),
    ("tokenizer_config.json", "tokenizer_class", "GPT2TokenizerSlow"),
    ("tokenizer_config.json", "tokenizer_file", "/unapproved/tokenizer.json"),
    ("tokenizer_config.json", "fast_tokenizer_files", ["foreign.json"]),
    ("tokenizer_config.json", "add_bos_token", False),
    ("special_tokens_map.json", "pad_token", "</s>"),
])
def test_incompatible_or_redirecting_configuration_refused_even_with_matching_fixture_hashes(tmp_path, file, key, value):
    files = fixture_bytes(); config = json.loads(files[file]); config[key] = value; files[file] = encoded(config)
    source, trust, expected, _ = setup_source(tmp_path, files)
    factories = ConsumingFactories(files)
    with pytest.raises(ValueError):
        with lease(source, trust, expected, factories): load_pair()
    assert not factories.calls


def test_original_source_replaced_after_staging_cannot_redirect_loader_bytes(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with lease(source, trust, expected, factories) as bound:
        (source / "pytorch_model.bin").write_bytes(files["pytorch_model.bin"].replace(b"0.125", b"0.875"))
        scorer, tokenizer = load_pair()
        assert torch.equal(scorer.encoder.scale_vector, torch.full((2048,), 0.125))
        assert tokenizer("a")["input_ids"] == [2, 4]
        assert all(path == str(bound.path) for _, path, _ in factories.calls)


@pytest.mark.parametrize("restore", [False, True])
def test_private_file_mutation_and_aba_restoration_during_consumption_fail_closed(tmp_path, restore):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    consumed = []
    def attack(folder, **options):
        path = Path(folder) / "pytorch_model.bin"
        path.chmod(0o600)
        path.write_bytes(files["pytorch_model.bin"].replace(b"0.125", b"0.875"))
        value = json.loads(path.read_bytes())["value"]; consumed.append(value)
        result = FixtureEncoder(json.loads(files["config.json"]), value)
        if restore: path.write_bytes(files["pytorch_model.bin"])
        path.chmod(0o400)
        return result
    with pytest.raises(ValueError, match="mutated"):
        with loader.fixture_artifact_lease(str(source), trust, expected_manifest_sha256=expected,
                                         model_factory=attack, tokenizer_factory=factories.tokenizer):
            loader.AutoModel.from_pretrained("offline-test")
    assert consumed == [0.875]  # Wrong bytes were actually read, but no accepted result/receipt escaped.


def test_private_directory_swap_then_restore_is_detected(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    def attack(folder, **options):
        path = Path(folder); parent = path.parent
        parent.chmod(0o700)
        parked = parent / "parked"
        path.chmod(0o700)
        path.rename(parked)
        path.symlink_to(source, target_is_directory=True)
        result = FixtureEncoder(json.loads((path / "config.json").read_bytes()), 0.125)
        path.unlink(); parked.rename(path); path.chmod(0o500); parent.chmod(0o500)
        return result
    with pytest.raises(ValueError, match="directory replaced or mutated"):
        with loader.fixture_artifact_lease(str(source), trust, expected_manifest_sha256=expected,
                                         model_factory=attack, tokenizer_factory=factories.tokenizer):
            loader.AutoModel.from_pretrained("offline-test")


def test_mutation_after_factory_return_is_rejected_at_lease_completion(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with pytest.raises(ValueError, match="mutated"):
        with lease(source, trust, expected, factories) as bound:
            load_pair()
            path = bound.path / "merges.txt"
            path.chmod(0o600); path.write_bytes(b"corrupt"); path.chmod(0o400)


@pytest.mark.parametrize("options", [{"local_files_only": False}, {"trust_remote_code": True}, {"cache_dir": "foreign-cache"},
                                     {"use_safetensors": True}, {"revision": OPT_REVISION}, {"subfolder": "other"}])
def test_no_unapproved_options_or_revision_can_override_bound_selection(tmp_path, options):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with pytest.raises(ValueError):
        with lease(source, trust, expected, factories): loader.AutoModel.from_pretrained("offline-test", **options)
    assert not factories.calls


def test_missing_duplicate_or_nested_loader_calls_are_refused(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with pytest.raises(ValueError, match="Both verified"):
        with lease(source, trust, expected, factories): loader.AutoModel.from_pretrained("offline-test")
    factories = ConsumingFactories(files)
    with pytest.raises(ValueError, match="duplicate"):
        with lease(source, trust, expected, factories):
            loader.AutoModel.from_pretrained("offline-test"); loader.AutoModel.from_pretrained("offline-test")
    assert len(factories.calls) == 1
    with pytest.raises(ValueError, match="One explicit"):
        with lease(source, trust, expected, factories):
            with lease(source, trust, expected, factories): pass


def test_failed_factory_attempt_cannot_silently_retry_or_fallback(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    calls = []
    def failure(*args, **kwargs): calls.append(True); raise RuntimeError("injected loader failure")
    with pytest.raises(ValueError, match="duplicate"):
        with loader.fixture_artifact_lease(str(source), trust, expected_manifest_sha256=expected,
                                         model_factory=failure, tokenizer_factory=factories.tokenizer):
            with pytest.raises(RuntimeError, match="injected"): loader.AutoModel.from_pretrained("offline-test")
            loader.AutoModel.from_pretrained("offline-test")
    assert calls == [True]


def test_unavailable_filesystem_boundary_fails_without_fallback(tmp_path):
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with patch.object(loader, "_open_directory", side_effect=NotImplementedError("no no-follow support")):
        with pytest.raises(NotImplementedError):
            with lease(source, trust, expected, factories): load_pair()
    assert not factories.calls


@pytest.mark.parametrize("model,revision", [(OPT_MODEL_ID, OPT_REVISION), ("facebook/opt-1.3b-near", OPT_REVISION),
    ("offline-test", None), ("/some/local/cache", None)])
def test_unbound_facades_never_reach_raw_hf_cache_or_network(model, revision):
    with patch.object(HFAutoModel, "from_pretrained") as model_raw, patch.object(HFAutoTokenizer, "from_pretrained") as tok_raw:
        for facade in [loader.AutoModel, loader.AutoTokenizer]:
            with pytest.raises(ValueError): facade.from_pretrained(model, **({"revision": revision} if revision is not None else {}))
        model_raw.assert_not_called(); tok_raw.assert_not_called()


def test_synthetic_lease_cannot_satisfy_real_opt_factory_or_confirmatory_loader(tmp_path):
    from src.eval.utils_load_orm import load_orm
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    with pytest.raises(ValueError, match="production artifact binding unavailable"):
        with lease(source, trust, expected, factories): loader.AutoModel.from_pretrained(OPT_MODEL_ID, revision=OPT_REVISION)
    assert not factories.calls
    with patch.object(Path, "read_bytes") as read:
        with pytest.raises(ValueError): load_orm("never-read", OPT_MODEL_ID, "cpu", base_model_revision=OPT_REVISION, tokenizer_revision=OPT_REVISION)
        read.assert_not_called()


def test_existing_valid_evaluator_fixture_now_refuses_unbound_real_encoder_before_raw_factory(tmp_path):
    from test_pairwise_evaluator import real_args
    from src.eval.eval_pairwise_orm import main
    args, _, _ = real_args(tmp_path)
    with patch.object(HFAutoModel, "from_pretrained") as raw_model, patch.object(HFAutoTokenizer, "from_pretrained") as raw_tok:
        with pytest.raises(ValueError, match="production artifact binding unavailable"): main(args)
        raw_model.assert_not_called(); raw_tok.assert_not_called()


def test_raw_hf_imports_confined_to_test_dependencies_not_production_callers():
    import ast
    root = Path(__file__).resolve().parents[1]
    for path in (root / "src").rglob("*.py"):
        tree = ast.parse(path.read_text())
        raw_names = {alias.asname or alias.name for node in ast.walk(tree)
                     if isinstance(node, ast.ImportFrom) and node.module == "transformers"
                     for alias in node.names if alias.name in {"AutoModel", "AutoTokenizer"}}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
                if isinstance(node.func.value, ast.Name):
                    assert node.func.value.id not in raw_names, path
    for name in ["src/models/orm_scorer.py", "src/training/train_pairwise_orm.py", "src/eval/eval_pairwise_orm.py", "src/eval/utils_load_orm.py"]:
        assert "from src.utils.artifact_loader import Auto" in (root / name).read_text()


def test_replaced_private_container_never_deletes_competitor(tmp_path):
    import shutil
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    parked = tmp_path / "owned-parked-snapshot"
    original = []
    def replace(folder, **options):
        container = Path(folder).parent
        original.append(container)
        container.chmod(0o700)
        Path(folder).chmod(0o700)
        (container / "offline-cache").chmod(0o700)
        container.rename(parked)
        container.mkdir(mode=0o700)
        (container / "competitor-sentinel").write_text("PRESERVE COMPETITOR")
        return FixtureEncoder(json.loads(files["config.json"]), 0.125)
    try:
        with pytest.raises(ValueError, match="replaced or mutated"):
            with loader.fixture_artifact_lease(str(source), trust, expected_manifest_sha256=expected,
                model_factory=replace, tokenizer_factory=factories.tokenizer): loader.AutoModel.from_pretrained("offline-test")
        assert (original[0] / "competitor-sentinel").read_text() == "PRESERVE COMPETITOR"
    finally:
        # These are exclusively this test's deliberately created tiny directories.
        for path in [parked, *original]:
            if path.exists():
                path.chmod(0o700)
                for child in path.iterdir():
                    if child.is_dir() and not child.is_symlink(): child.chmod(0o700)
                shutil.rmtree(path)


def test_actual_hf_factory_consumes_only_staged_tiny_generated_opt_weights(tmp_path):
    """Native HF selection canary: zero-layer, 8-position synthetic OPT, <1MB.

    This is not facebook/opt-1.3b and is never accepted as its source identity.
    No pretrained model/download/cache is used to build these fixture tensors.
    """
    import io
    from transformers import OPTConfig, OPTModel
    import transformers.modeling_utils as hf_modeling
    config = OPTConfig(vocab_size=8, hidden_size=2048, word_embed_proj_dim=2048,
        num_hidden_layers=0, num_attention_heads=1, ffn_dim=64, max_position_embeddings=8,
        pad_token_id=1, bos_token_id=2, eos_token_id=2, dropout=0.0, attention_dropout=0.0)
    config.architectures = ["OPTForCausalLM"]
    generated = OPTModel(config)
    with torch.no_grad(): generated.decoder.embed_tokens.weight.fill_(0.125)
    binary = io.BytesIO(); torch.save(generated.state_dict(), binary)
    assert len(binary.getvalue()) < 1024 * 1024
    files = fixture_bytes(); files["pytorch_model.bin"] = binary.getvalue(); files["config.json"] = encoded(config.to_dict())
    source, trust, expected, _ = setup_source(tmp_path, files)
    factories = ConsumingFactories(files)
    def actual_model(folder, **options):
        factories.calls.append(("model", folder, options))
        factories.read(folder, ["config.json", "pytorch_model.bin"])
        return HFAutoModel.from_pretrained(folder, **options)
    real_state_loader = hf_modeling.load_state_dict
    with loader.fixture_artifact_lease(str(source), trust, expected_manifest_sha256=expected,
            model_factory=actual_model, tokenizer_factory=factories.tokenizer) as bound:
        with patch.object(hf_modeling, "load_state_dict", wraps=real_state_loader) as selected:
            scorer = ORMScorer("offline-test")
        tok = loader.AutoTokenizer.from_pretrained("offline-test")
        assert selected.call_count >= 1
        assert all(Path(call.args[0]) == bound.path / "pytorch_model.bin" for call in selected.call_args_list)
        assert all(call.kwargs.get("weights_only", True) is True for call in selected.call_args_list)
        assert isinstance(scorer.encoder, OPTModel)
        assert scorer.encoder.config.num_hidden_layers == 0 and scorer.encoder.config.max_position_embeddings == 8
        assert float(scorer.encoder.decoder.embed_tokens.weight[4, 0]) == 0.125
        assert sum(p.numel() for p in scorer.score.parameters()) == 2049
        assert not any(p.requires_grad for p in scorer.encoder.parameters())
        assert tok("a" * 600, truncation=True, max_length=512)["input_ids"] == [2] + [4] * 511
        assert tok("a", truncation=True, max_length=512, padding="max_length")["input_ids"] == [1] * 510 + [2, 4]


def test_cleanup_error_preserves_original_validation_error_and_closes_descriptors(tmp_path):
    import shutil
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    active, saved, fds = [False], [], []
    real_fchmod = os.fchmod
    def deny_only_cleanup(fd, mode):
        if active[0]:
            raise PermissionError("injected cleanup denial")
        return real_fchmod(fd, mode)
    try:
        with patch.object(loader.os, "fchmod", side_effect=deny_only_cleanup):
            with pytest.raises(ValueError, match="original validation failure"):
                with lease(source, trust, expected, factories) as bound:
                    saved.append(bound)
                    fds.extend([*bound._fds.values(), *bound._directory_fds.values()])
                    active[0] = True
                    raise ValueError("original validation failure")
        assert saved[0].closed and saved[0].cleanup_issues
        assert not hasattr(saved[0], "final_receipt")
        for fd in fds:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        for bound in saved:
            if bound.container.exists():
                for directory in [bound.container, bound.path, bound.cache]:
                    if directory.exists(): directory.chmod(0o700)
                shutil.rmtree(bound.container)


@pytest.mark.parametrize("component", ["model", "tokenizer"])
def test_wrong_returned_encoder_or_slow_tokenizer_is_refused(tmp_path, component):
    from transformers import GPT2Tokenizer
    source, trust, expected, files = setup_source(tmp_path)
    factories = ConsumingFactories(files)
    def bad_model(folder, **options):
        factories.read(folder, ["config.json", "pytorch_model.bin"])
        result = FixtureEncoder(json.loads(files["config.json"]), 0.125)
        result.config.hidden_size = 1024
        return result
    def slow(folder, **options):
        factories.read(folder, ["config.json", "vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"])
        return GPT2Tokenizer.from_pretrained(folder, **options)
    with pytest.raises(ValueError, match="Loaded"):
        with loader.fixture_artifact_lease(str(source), trust, expected_manifest_sha256=expected,
            model_factory=bad_model if component == "model" else factories.model,
            tokenizer_factory=slow if component == "tokenizer" else factories.tokenizer):
            load_pair()
