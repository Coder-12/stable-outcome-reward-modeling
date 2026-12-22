"""Immutable Hugging Face revision boundary for the audited OPT experiment.

This is a source-provenance check, not a model-weight integrity or rights grant.
"""
import re

OPT_MODEL_ID = "facebook/opt-1.3b"
OPT_REVISION = "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62"

# Only the exact fixture names already used by synthetic scorer tests may
# bypass the production source restriction; never permit arbitrary HF IDs.
_OFFLINE_TEST_FIXTURES = frozenset({"offline-test", "tiny-random-opt"})


def validated_revision(model_name, revision):
    """Reject floating OPT refs and any unreviewed OPT release.

    Non-OPT mock/local test names preserve the original no-revision behavior.
    """
    if model_name == OPT_MODEL_ID:
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("OPT-1.3b requires an explicit immutable 40-hex commit revision")
        if revision != OPT_REVISION:
            raise ValueError("OPT-1.3b revision differs from the audited immutable release")
    elif model_name in _OFFLINE_TEST_FIXTURES and revision is None:
        # Existing explicitly mocked/tiny offline fixtures, never production.
        return None
    else:
        raise ValueError("Unreviewed model identifier; only vetted OPT-1.3B is permitted")
    return revision


def require_production_model(model_name, revision):
    """Check the exact approved backbone before any model factory is invoked."""
    if model_name != OPT_MODEL_ID:
        raise ValueError("Production ORM backbone must be exactly facebook/opt-1.3b")
    validated_revision(model_name, revision)


def require_production_tokenizer(model_name, tokenizer_revision):
    """Check the matching immutable tokenizer before any tokenizer factory."""
    if model_name != OPT_MODEL_ID:
        raise ValueError("Production ORM tokenizer must use exactly facebook/opt-1.3b")
    validated_revision(model_name, tokenizer_revision)


def require_production_opt(model_name, model_revision, tokenizer_revision):
    """Joint fail-closed gate for production training/evaluation/packaging."""
    require_production_model(model_name, model_revision)
    require_production_tokenizer(model_name, tokenizer_revision)


def hf_kwargs(model_name, revision):
    """Return exact HF loader kwargs without altering forward/inference settings."""
    revision = validated_revision(model_name, revision)
    return {"revision": revision} if revision is not None else {}
