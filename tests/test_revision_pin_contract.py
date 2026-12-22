"""Offline source-loading provenance contract, synthetic/mock only.

Checks exact HF revision forwarding, fail-closed mutable refs, config and
entrypoint signatures. Does not download weights or open task datasets.
"""
import argparse
import hashlib
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from src.models.orm_scorer import ORMScorer
from src.utils.revision_pin import OPT_MODEL_ID, OPT_REVISION, hf_kwargs, validated_revision
from src.utils.config_loader import load_config
from src.eval.utils_load_orm import load_tokenizer

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bad_revision", [
    None, "", "main", "refs/heads/main", "v1", "a" * 7, "A" * 40,
    "a" * 39, "a" * 41, "0" * 40, 12, True
])
def test_fail_closed_on_missing_mutable_or_unreviewed_opt_revision(bad_revision):
    with pytest.raises(ValueError):
        validated_revision(OPT_MODEL_ID, bad_revision)


def test_exact_opt_revision_acceptance_and_other_mock_names():
    assert validated_revision(OPT_MODEL_ID, OPT_REVISION) == OPT_REVISION
    assert hf_kwargs(OPT_MODEL_ID, OPT_REVISION) == {"revision": OPT_REVISION}
    assert hf_kwargs("offline-test", None) == {}
    with pytest.raises(ValueError):
        hf_kwargs("offline-test", "main")


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1)
        self.dummy = nn.Parameter(torch.tensor([0.5]))

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))


def test_encoder_receives_only_pinned_revision_and_same_scalar_contract():
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=FakeEncoder()) as f:
        m = ORMScorer(OPT_MODEL_ID, revision=OPT_REVISION)
        f.assert_called_once_with(OPT_MODEL_ID, revision=OPT_REVISION)
    ids = torch.tensor([[1, 8, 9], [1, 1, 7]])
    mask = torch.tensor([[0, 1, 1], [0, 0, 1]])
    with torch.no_grad():
        m.score.weight.fill_(1.0)
        m.score.bias.zero_()
        output = m(ids, mask)
    assert output.shape == (2,)
    torch.testing.assert_close(output, torch.tensor([9.0, 7.0]))


def test_missing_revision_rejects_before_any_encoder_network_load():
    with patch("src.models.orm_scorer.AutoModel.from_pretrained") as f:
        with pytest.raises(ValueError):
            ORMScorer(OPT_MODEL_ID)
        f.assert_not_called()


def test_tokenizer_helper_forwards_revision_and_preserves_left_padding():
    tok = SimpleNamespace(padding_side="right", truncation_side="right")
    with patch("src.eval.utils_load_orm.AutoTokenizer.from_pretrained", return_value=tok) as f:
        out = load_tokenizer(OPT_MODEL_ID, tokenizer_revision=OPT_REVISION)
        f.assert_called_once_with(OPT_MODEL_ID, revision=OPT_REVISION)
    assert out is tok
    assert tok.padding_side == "left"
    assert tok.truncation_side == "left"


def test_tokenizer_helper_refuses_missing_revision_before_load():
    with patch("src.eval.utils_load_orm.AutoTokenizer.from_pretrained") as f:
        with pytest.raises(ValueError):
            load_tokenizer(OPT_MODEL_ID)
        f.assert_not_called()


def test_locked_config_keys_and_unchanged_relevant_hyperparameters():
    cfg = load_config(str(ROOT / "configs/pairwise_orm.yaml"))
    assert cfg["model"]["base_model"] == OPT_MODEL_ID
    assert cfg["model"]["base_model_revision"] == OPT_REVISION
    assert cfg["model"]["tokenizer_revision"] == OPT_REVISION
    assert cfg["model"]["freeze_base"] is True
    assert cfg["data"]["max_length"] == 512
    assert cfg["train"]["max_steps"] == 800
    assert cfg["train"]["train_batch_size"] == 8
    assert cfg["train"]["eval_batch_size"] == 16
    assert cfg["train"]["lr"] == 2e-5


def test_all_hf_load_sites_use_explicit_revision_and_no_numerical_method_change():
    sources = [
        "src/models/orm_scorer.py",
        "src/training/train_pairwise_orm.py",
        "src/eval/eval_pairwise_orm.py",
        "src/eval/utils_load_orm.py",
    ]
    found = []
    for name in sources:
        tree = ast.parse((ROOT / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained":
                if isinstance(node.func.value, ast.Name) and node.func.value.id in {"AutoTokenizer", "AutoModel"}:
                    assert any(kw.arg is None or kw.arg == "revision" for kw in node.keywords), name
                    found.append((name, node.func.value.id))
    assert len(found) == 4
    assert {z[1] for z in found} == {"AutoTokenizer", "AutoModel"}
    # Full scorer forward body should remain exactly unchanged from staged
    # pre-pin scorer. This test verifies no arithmetic/activation changes.
    scorer_ast = ast.parse((ROOT / sources[0]).read_text())
    cls = next(n for n in scorer_ast.body if isinstance(n, ast.ClassDef) and n.name == "ORMScorer")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    assert hashlib.sha256(ast.dump(forward, include_attributes=False).encode()).hexdigest() == (
        "673522e5305899177526df0638dcbfeeea47659deff2fa8ccffe0da384f27caf"
    )  # exact frozen staged-pre-pin forward() AST digest


def test_primary_and_diagnostic_cli_revision_flags_exist():
    for name in ["src/eval/eval_pairwise_orm.py", "src/eval/test_label_swap.py",
                 "src/eval/test_near_tie.py", "src/eval/test_template_wise.py"]:
        s = (ROOT / name).read_text()
        assert '--base_model_revision", required=True' in s
        assert '--tokenizer_revision", required=True' in s
