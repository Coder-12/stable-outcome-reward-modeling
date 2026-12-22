"""Fail-closed production input gate; no weights, data, GPU or network."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from transformers import AutoModel, AutoTokenizer

from src.utils.revision_pin import (
    OPT_MODEL_ID, OPT_REVISION, hf_kwargs, require_production_opt,
    require_production_model, require_production_tokenizer, validated_revision,
)


# A revision that is syntactically immutable but is not the vetted release
OTHER_SHA = "0" * 40

INVALID = [
    ("facebook/opt-1.3b-nearmatch", OPT_REVISION, OPT_REVISION),
    ("facebook/OPT-1.3b", OPT_REVISION, OPT_REVISION),
    ("facebook/opt-1.3b/", OPT_REVISION, OPT_REVISION),
    ("offline-test", OPT_REVISION, OPT_REVISION),
    ("tiny-random-opt", OPT_REVISION, OPT_REVISION),
    ("facebook/opt-1.3b", None, OPT_REVISION),
    ("facebook/opt-1.3b", OPT_REVISION, None),
    ("facebook/opt-1.3b", "main", OPT_REVISION),
    ("facebook/opt-1.3b", OPT_REVISION, "main"),
    ("facebook/opt-1.3b", OPT_REVISION[:8], OPT_REVISION),
    ("facebook/opt-1.3b", OPT_REVISION, OPT_REVISION[:8]),
    ("facebook/opt-1.3b", OTHER_SHA, OPT_REVISION),
    ("facebook/opt-1.3b", OPT_REVISION, OTHER_SHA),
    ("facebook/opt-1.3b", OPT_REVISION + "f", OPT_REVISION),
    ("facebook/opt-1.3b", OPT_REVISION, OPT_REVISION.upper()),
]


@pytest.mark.parametrize("model,model_rev,tok_rev", INVALID)
def test_joint_production_gate_rejects_unvetted_models_and_revisions(model, model_rev, tok_rev):
    with pytest.raises(ValueError):
        require_production_opt(model, model_rev, tok_rev)


def test_joint_production_gate_accepts_exact_vetted_identity():
    assert require_production_opt(OPT_MODEL_ID, OPT_REVISION, OPT_REVISION) is None
    assert require_production_model(OPT_MODEL_ID, OPT_REVISION) is None
    assert require_production_tokenizer(OPT_MODEL_ID, OPT_REVISION) is None


@pytest.mark.parametrize("model", [
    "facebook/opt-1.3b-nearmatch", "facebook/OPT-1.3b",
    "another-org/opt-1.3b", "local/path/model", "distilgpt2",
])
def test_direct_scorer_or_tokenizer_factory_cannot_accept_unvetted_model_name(model):
    from src.models.orm_scorer import ORMScorer
    from src.eval.utils_load_orm import load_tokenizer
    with patch.object(AutoModel, "from_pretrained") as model_factory, patch.object(
        AutoTokenizer, "from_pretrained"
    ) as token_factory:
        for revision in (None, OPT_REVISION, OTHER_SHA):
            with pytest.raises(ValueError):
                ORMScorer(model, revision=revision)
            with pytest.raises(ValueError):
                load_tokenizer(model, tokenizer_revision=revision)
            with pytest.raises(ValueError):
                validated_revision(model, revision)
        model_factory.assert_not_called()
        token_factory.assert_not_called()


def test_named_offline_fixtures_are_nonproduction_only_and_never_generic():
    for name in ("offline-test", "tiny-random-opt"):
        assert hf_kwargs(name, None) == {}
        with pytest.raises(ValueError):
            require_production_opt(name, OPT_REVISION, OPT_REVISION)
        with pytest.raises(ValueError):
            hf_kwargs(name, OPT_REVISION)
    with pytest.raises(ValueError):
        hf_kwargs("some-arbitrary-HF-model", None)


@pytest.mark.parametrize("model,model_rev,tok_rev", INVALID)
@pytest.mark.parametrize("entrypoint", [
    "train", "eval", "package", "label_swap", "near_tie", "template_wise",
])
def test_every_production_entrypoint_rejects_before_pretrained_factory(
    model, model_rev, tok_rev, entrypoint
):
    # No research dataset is opened and no model weights are ever loaded.
    args = SimpleNamespace(
        base_model=model,
        base_model_revision=model_rev,
        tokenizer_revision=tok_rev,
        config="unused_synthetic_config.yaml",
    )
    config = {"model": {
        "base_model": model,
        "base_model_revision": model_rev,
        "tokenizer_revision": tok_rev,
    }}
    with patch.object(AutoModel, "from_pretrained") as model_factory, patch.object(
        AutoTokenizer, "from_pretrained"
    ) as token_factory:
        if entrypoint == "train":
            from src.training import train_pairwise_orm
            with patch.object(train_pairwise_orm, "load_config", return_value=config):
                with pytest.raises(ValueError):
                    train_pairwise_orm.train(args.config)
        elif entrypoint == "eval":
            from src.eval.eval_pairwise_orm import main
            with pytest.raises(ValueError):
                main(args)
        elif entrypoint == "package":
            from src.utils import package_pairwise_orm
            with patch.object(package_pairwise_orm, "load_config", return_value=config):
                with pytest.raises(ValueError):
                    package_pairwise_orm.main(args)
        elif entrypoint == "label_swap":
            from src.eval.test_label_swap import label_swap_test
            with pytest.raises(ValueError):
                label_swap_test(args)
        elif entrypoint == "near_tie":
            from src.eval.test_near_tie import near_tie_test
            with pytest.raises(ValueError):
                near_tie_test(args)
        elif entrypoint == "template_wise":
            from src.eval.test_template_wise import template_wise_eval
            with pytest.raises(ValueError):
                template_wise_eval(args)
        else:
            raise AssertionError(entrypoint)
        model_factory.assert_not_called()
        token_factory.assert_not_called()


@pytest.mark.parametrize("model,model_rev", [
    ("facebook/opt-1.3b-unvetted", OPT_REVISION),
    (OPT_MODEL_ID, "main"),
    (OPT_MODEL_ID, None),
    (OPT_MODEL_ID, OTHER_SHA),
])
def test_auxiliary_model_loader_rejects_before_weights_or_checkpoint_load(model, model_rev):
    from src.eval import utils_load_orm
    with patch.object(AutoModel, "from_pretrained") as model_factory, patch.object(
        utils_load_orm.torch, "load"
    ) as checkpoint_load:
        with pytest.raises(ValueError):
            utils_load_orm.load_orm(
                "never-load-this-checkpoint.pt", model, "cpu",
                base_model_revision=model_rev,
            )
        model_factory.assert_not_called()
        checkpoint_load.assert_not_called()
