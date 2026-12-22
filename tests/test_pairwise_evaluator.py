"""Synthetic evaluator contracts. FP32 fixture tolerance atol=1e-7, rtol=1e-6;
precomputed arithmetic, source alignment, serialization and recomputation exact.
No research rows, downloaded weights, CUDA inspection or optimization.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from src.eval import pairwise_evidence as ev
from src.eval.pairwise_input import (INPUT_SCHEMA, order_sha256, parse_json, prepare_pairs, text_hash)
from src.utils.checkpoint import canonical, sha256, source_identity, save_checkpoint
from src.utils.revision_pin import OPT_MODEL_ID, OPT_REVISION
from test_checkpoint import identity as checkpoint_identity, model as checkpoint_model, Encoder


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def records():
    return [
        {"chosen": "chosen α 0\n x", "rejected": "rejected β 0", "meta": {"pair_id": "p0", "chosen_chain_id": "c0", "rejected_chain_id": "r0", "chosen_label": 1, "rejected_label": 0}},
        {"chosen": "chosen1", "rejected": "rejected1", "meta": {"chosen_chain_id": "c1", "rejected_chain_id": "r1"}},
        {"chosen": "chosen2", "rejected": "rejected2", "pair_id": "p2"},
    ]


def input_data(rows=None, mode="synthetic", split="synthetic/fixture", source="fixture-source"):
    rows = records() if rows is None else rows
    raw = b"".join(canonical(row) + b"\n" for row in rows)
    spec = {"schema": INPUT_SCHEMA, "mode": mode, "split_id": split,
            "input_sha256": sha256(raw), "pair_count": len(rows), "source": source}
    pairs = prepare_pairs(raw, spec, mode=mode, split=split)
    return raw, spec, pairs


def fixture_bytes(pairs, spec):
    pos, neg = [3.0, 2.0, 0.0], [1.0, 5.0, 0.0]
    return canonical({"schema": ev.SYNTHETIC_SCHEMA, "fixture_id": "fixture-v1", "input_sha256": spec["input_sha256"],
        "rows": [{"pair_index": p["pair_index"], "pair_id": p["pair_id"],
                  "chosen_text_sha256": p["chosen_text_sha256"], "rejected_text_sha256": p["rejected_text_sha256"],
                  "chosen_score": pos[i % 3], "rejected_score": neg[i % 3],
                  "chosen_token_length": [2, 512, 4][i % 3], "rejected_token_length": [5, 3, 512][i % 3]}
                 for i, p in enumerate(pairs)]})


def prepared(batch_size=2, run_id="evaluation-v1"):
    raw, spec, pairs = input_data()
    fixture = fixture_bytes(pairs, spec)
    context = ev.make_context(pairs, spec, run_id=run_id, seed=42, batch_size=batch_size,
        device="precomputed", precision="float32",
        scoring_identity=ev.synthetic_identity("fixture-v1", sha256(fixture), "f" * 64))
    rows = ev.synthetic_rows(pairs, fixture, context)
    return raw, spec, pairs, fixture, context, rows


def conversion(pairs, context, pos, neg, **overrides):
    options = {"chosen_scores": pos, "rejected_scores": neg,
        "chosen_bindings": ev.side_bindings(pairs, "chosen"), "rejected_bindings": ev.side_bindings(pairs, "rejected"),
        "chosen_lengths": torch.ones(len(pairs), dtype=torch.int64),
        "rejected_lengths": torch.ones(len(pairs), dtype=torch.int64), "context": context}
    options.update(overrides)
    return ev.score_rows(pairs, **options)


def test_source_grounded_ids_nullability_and_exact_serialization():
    raw, spec, pairs = input_data()
    assert pairs[0]["pair_id"] == "p0" and pairs[0]["pair_id_kind"] == "source_pair_id"
    assert pairs[0]["chosen_trace_id"] == "c0" and pairs[0]["task_id"] is None
    assert pairs[1]["pair_id"] == f"sha256:{sha256(raw)}:row:1"
    assert pairs[1]["source_pair_id"] is None and pairs[1]["pair_id_kind"] == "file_row_locator"
    assert pairs[0]["chosen"] == "chosen α 0\n x"
    assert pairs[0]["chosen_text_sha256"] == sha256("chosen α 0\n x".encode())
    assert pairs[1]["chosen_label"] is None and pairs[1]["rejected_label"] is None
    assert pairs[1]["metadata_status"] == "synthetic"
    assert prepare_pairs(raw, spec, mode="synthetic", split="synthetic/fixture") == pairs


@pytest.mark.parametrize("modify", [
    lambda rows: rows[2].update(pair_id="p0"),
    lambda rows: rows[0].update(chosen=""),
    lambda rows: rows[0].update(rejected="  \n"),
    lambda rows: rows[0].update(chosen=["text"]),
    lambda rows: rows[0].update(rejected=rows[0]["chosen"]),
    lambda rows: rows[0]["meta"].update(chosen_chain_id="r0"),
    lambda rows: rows[0].update(chosen_trace_id="contradiction"),
    lambda rows: rows[0]["meta"].update(chosen_label=True),
    lambda rows: rows[0]["meta"].update(rejected_label=1),
    lambda rows: rows[0]["meta"].update(rejected_label=None),
    lambda rows: rows[0]["meta"].update(source="other-source"),
    lambda rows: rows[0]["meta"].update(split_id="validation"),
    lambda rows: rows[0]["meta"].update(verified=True),
    lambda rows: rows[0].update(question_id="invented-alias"),
    lambda rows: rows[1]["meta"].update(chosen_chain_id="c0"),
    lambda rows: rows[0]["meta"].update(pair_id=" bad-id "),
    lambda rows: rows[0].update(task_id="task-a", chosen_task_id="task-b"),
])
def test_invalid_input_and_contradictory_metadata_rejected(modify):
    rows = records()
    modify(rows)
    with pytest.raises(ValueError):
        input_data(rows)


def test_reused_text_labels_cannot_contradict_and_duplicate_content_is_not_dropped():
    rows = records()
    rows[1]["chosen"] = rows[0]["rejected"]
    rows[1]["meta"].update(chosen_label=1, rejected_label=0)
    with pytest.raises(ValueError, match="Contradictory source labels"):
        input_data(rows)
    duplicate = copy.deepcopy(records()[0])
    duplicate["meta"].pop("pair_id")
    first = copy.deepcopy(duplicate)
    _, _, pairs = input_data([first, duplicate])
    assert len(pairs) == 2 and pairs[0]["pair_id"] != pairs[1]["pair_id"]
    assert pairs[0]["chosen_trace_id"] == pairs[1]["chosen_trace_id"] == "c0"


@pytest.mark.parametrize("raw", [b"", b"\n", b'{"chosen":"a","chosen":"b","rejected":"c"}\n',
    b'[]\n', b'{bad}\n', b'\xff\n', b'{"chosen":"a","rejected":"b","meta":{"chosen_label":NaN}}\n'])
def test_empty_malformed_or_duplicate_json_fields_rejected(raw):
    spec = {"schema": INPUT_SCHEMA, "mode": "synthetic", "split_id": "synthetic/fixture", "source": None,
            "input_sha256": sha256(raw), "pair_count": 1}
    with pytest.raises(ValueError):
        prepare_pairs(raw, spec, mode="synthetic", split="synthetic/fixture")


def test_descriptor_digest_count_mode_and_split_are_enforced():
    raw, spec, _ = input_data()
    for modified in [dict(spec, input_sha256="0" * 64), dict(spec, pair_count=2),
                     dict(spec, mode="h1_diagnostic"), dict(spec, split_id="synthetic/other")]:
        with pytest.raises(ValueError):
            prepare_pairs(raw, modified, mode="synthetic", split="synthetic/fixture")
    with pytest.raises(ValueError):
        prepare_pairs(raw + b"\n", dict(spec, input_sha256=sha256(raw + b"\n")), mode="synthetic", split="synthetic/fixture")


def test_h1_is_declared_unverified_and_missing_question_ids_remain_null():
    _, _, pairs = input_data(mode="h1_diagnostic", split="validation")
    assert all(p["metadata_status"] == "declared_unverified" and p["task_id"] is None for p in pairs)


def test_h2_structural_requirements_never_certify_arbitrary_common_strings():
    with pytest.raises(ValueError, match="Same-question input"):
        input_data(mode="h2_compatible", split="future-dev")
    rows = [records()[0]]
    rows[0]["meta"].update(task_id="arbitrary-common-string", chosen_task_id="arbitrary-common-string",
        rejected_task_id="arbitrary-common-string", source="fixture-source", provenance_group="declared-group",
        same_question_evidence_sha256="a" * 64, adjudication_evidence_sha256="b" * 64)
    _, spec, pairs = input_data(rows, mode="h2_compatible", split="future-dev")
    assert pairs[0]["metadata_status"] == "declared_unverified"
    with pytest.raises(ValueError, match="Confirmatory execution"):
        ev.make_context(pairs, spec, run_id="never-certified", seed=42, batch_size=1, device="cpu", precision="float32",
                        scoring_identity={})
    rows[0]["meta"]["rejected_task_id"] = "different-question"
    with pytest.raises(ValueError, match="Contradictory task"):
        input_data(rows, mode="h2_compatible", split="future-dev")


def test_independent_expected_decisions_denominators_and_means():
    *_, rows = prepared()
    assert [r["margin_float32"] for r in rows] == [2.0, -3.0, 0.0]
    assert [r["strict_win"] for r in rows] == [True, False, False]
    assert [r["exact_tie"] for r in rows] == [False, False, True]
    result = ev.aggregate_rows(rows)
    assert result["strict_wins"] == result["losses"] == result["exact_ties"] == 1
    assert result["total_evaluated_pairs"] == result["valid_evaluated_pairs"] == result["strict_accuracy_denominator"] == 3
    assert result["strict_accuracy_numerator"] == 1
    assert result["strict_pairwise_accuracy"] == result["tie_rate"] == 1 / 3
    assert result["half_credit_tie_accuracy"] == 0.5
    assert result["mean_margin"] == -1 / 3
    assert result["chosen_scores"] == {"min": 0.0, "max": 3.0, "mean": 5 / 3}
    assert result["rejected_scores"] == {"min": 0.0, "max": 5.0, "mean": 2.0}
    assert result["h2_task_accuracy"] is None and result["confidence_intervals"] is None
    assert rows[1]["chosen_token_length"] == rows[2]["rejected_token_length"] == 512


def test_single_pair_and_float32_subtraction_convention():
    _, _, pairs, _, context, _ = prepared()
    pos = torch.tensor([65504.0], dtype=torch.float32)
    neg = torch.tensor([-65504.0], dtype=torch.float32)
    rows = conversion(pairs[:1], context, pos, neg)
    assert rows[0]["margin_float32"] == 131008.0  # FP16 subtraction would overflow.
    rows = conversion(pairs[:1], context, torch.tensor([16777216.0]), torch.tensor([16777215.0]))
    assert rows[0]["margin_float32"] == 1.0 and rows[0]["strict_win"] is True
    # Signed zero is an exact tie; source values remain exactly serialized FP32.
    row = conversion(pairs[:1], context, torch.tensor([-0.0]), torch.tensor([0.0]))[0]
    assert row["exact_tie"] is True and row["strict_win"] is False


@pytest.mark.parametrize("kind", ["matrix", "scalar", "too-short", "float64", "float16", "nan", "inf", "margin-overflow"])
def test_rank_dtype_shape_and_nonfinite_scores_fail(kind):
    _, _, pairs, _, context, _ = prepared()
    pos, neg = torch.ones(3), torch.zeros(3)
    if kind == "matrix": pos = torch.ones(3, 3)
    elif kind == "scalar": pos = torch.tensor(1.0)
    elif kind == "too-short": pos = torch.ones(2)
    elif kind == "float64": pos = pos.double()
    elif kind == "float16": pos = pos.half()
    elif kind == "nan": pos[0] = float("nan")
    elif kind == "inf": neg[0] = float("inf")
    else:
        pos[0], neg[0] = torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max
    with pytest.raises(ValueError):
        conversion(pairs, context, pos, neg)


@pytest.mark.parametrize("kind", ["chosen-reorder", "rejected-reorder", "swapped-sides", "wrong-id", "wrong-hash", "bool-index"])
def test_score_side_bindings_catch_pairing_and_order_errors(kind):
    _, _, pairs, _, context, _ = prepared()
    c, r = ev.side_bindings(pairs, "chosen"), ev.side_bindings(pairs, "rejected")
    if kind == "chosen-reorder": c.reverse()
    elif kind == "rejected-reorder": r.reverse()
    elif kind == "swapped-sides": c, r = r, c
    elif kind == "wrong-id": c[0]["pair_id"] = "not-p0"
    elif kind == "wrong-hash": r[0]["text_sha256"] = "a" * 64
    else: c[1]["pair_index"] = True
    with pytest.raises(ValueError, match="binding"):
        conversion(pairs, context, torch.ones(3), torch.zeros(3), chosen_bindings=c, rejected_bindings=r)


@pytest.mark.parametrize("lengths", [torch.tensor([0, 1, 2]), torch.tensor([1, 513, 2]), torch.ones(3), torch.ones(3, 1, dtype=torch.int64)])
def test_invalid_valid_token_lengths_rejected(lengths):
    _, _, pairs, _, context, _ = prepared()
    with pytest.raises(ValueError, match="lengths"):
        conversion(pairs, context, torch.ones(3), torch.zeros(3), chosen_lengths=lengths)


def test_precomputed_batch_size_invariance_and_missing_rows_fail_closed():
    _, _, _, _, _, reference = prepared(batch_size=1)
    for size in [2, 3, 8]:
        *_, rows = prepared(batch_size=size)
        for a, b in zip(reference, rows):
            assert {k: a[k] for k in a if k != "evaluation_config_sha256"} == {k: b[k] for k in b if k != "evaluation_config_sha256"}
    with pytest.raises(ValueError): ev.aggregate_rows([])
    with pytest.raises(ValueError, match="count/source order"):
        ev.aggregate_rows(reference[:-1])
    with pytest.raises(ValueError, match="reordered"):
        ev.aggregate_rows(reference[::-1])


@pytest.mark.parametrize("change", [
    lambda rows: rows[0].update(strict_win=False),
    lambda rows: rows[0].update(margin_float32=0.0),
    lambda rows: rows[0].update(chosen_score=float("nan")),
    lambda rows: rows[0].update(chosen_score=0.1),
    lambda rows: rows[0].update(chosen_label=0),
    lambda rows: rows[0].update(metadata_status="verified"),
    lambda rows: rows[0].update(task_id="a", chosen_task_id="b"),
    lambda rows: rows[1].update(pair_id="p0", source_pair_id="p0", pair_id_kind="source_pair_id"),
    lambda rows: rows[1].update(seed=43),
    lambda rows: rows[0].update(extra="untracked-data"),
])
def test_malformed_prediction_rows_fail(change):
    *_, rows = prepared()
    change(rows)
    with pytest.raises(ValueError): ev.aggregate_rows(rows)


def test_synthetic_identity_cannot_be_relabelled_real_or_confirmatory():
    _, _, _, _, context, rows = prepared()
    forged = copy.deepcopy(context)
    forged["scoring_identity"].update(model_revision=OPT_REVISION)
    with pytest.raises(ValueError, match="cannot carry real"):
        ev.validate_context(forged)
    rows[0]["evaluation_mode"] = "h2_confirmatory"
    with pytest.raises(ValueError, match="Confirmatory scoring"):
        ev.aggregate_rows(rows)


def test_saved_rows_exclusively_reproduce_summary_and_repeatable_bundle_bytes(tmp_path):
    raw, _, pairs, _, context, rows = prepared()
    first, second = tmp_path / "first", tmp_path / "second"
    a = ev.publish_bundle(first, rows, context)
    b = ev.publish_bundle(second, copy.deepcopy(rows), copy.deepcopy(context))
    assert a == b
    for name in ["manifest.json", "predictions.jsonl", "summary.json"]:
        assert (first / name).read_bytes() == (second / name).read_bytes()
    loaded = [json.loads(line) for line in (first / "predictions.jsonl").read_text().splitlines()]
    assert canonical(ev.aggregate_rows(loaded)) == (first / "summary.json").read_bytes()
    assert ev.verify_bundle(first, expected_manifest_sha256=a)["summary"]["strict_wins"] == 1
    for pair in pairs:
        assert pair["chosen"].encode() not in (first / "predictions.jsonl").read_bytes()
        assert pair["rejected"].encode() not in (first / "predictions.jsonl").read_bytes()
    assert "chosen" not in loaded[0] and "rejected" not in loaded[0]


def rehash_bundle(path):
    manifest = json.loads((path / "manifest.json").read_text())
    for name in ["predictions.jsonl", "summary.json"]:
        raw = (path / name).read_bytes()
        manifest["files"][name] = {"sha256": sha256(raw), "size_bytes": len(raw)}
    raw = canonical(manifest)
    (path / "manifest.json").write_bytes(raw)
    return sha256(raw)


@pytest.mark.parametrize("kind", ["changed-row", "changed-summary", "missing-manifest", "corrupt-manifest", "wrong-expected-digest"])
def test_bundle_tampering_missing_manifest_or_expected_hash_refused(tmp_path, kind):
    *_, context, rows = prepared()
    p = tmp_path / "bundle"
    digest = ev.publish_bundle(p, rows, context)
    if kind == "changed-row": (p / "predictions.jsonl").write_bytes(b'{}\n')
    elif kind == "changed-summary": (p / "summary.json").write_bytes(b'{}')
    elif kind == "missing-manifest": (p / "manifest.json").unlink()
    elif kind == "corrupt-manifest": (p / "manifest.json").write_bytes(b'not json')
    else: digest = "0" * 64
    with pytest.raises(ValueError): ev.verify_bundle(p, expected_manifest_sha256=digest)


@pytest.mark.parametrize("kind", ["drop-row", "summary-count", "noncanonical", "row-count", "context-seed", "wrong-schema"])
def test_semantic_verification_even_after_internal_hashes_are_recomputed(tmp_path, kind):
    *_, context, rows = prepared()
    p = tmp_path / "bundle"
    ev.publish_bundle(p, rows, context)
    if kind == "drop-row": (p / "predictions.jsonl").write_bytes(b"".join(canonical(r) + b"\n" for r in rows[:-1]))
    elif kind == "summary-count":
        summary = json.loads((p / "summary.json").read_text()); summary["strict_wins"] = 2
        (p / "summary.json").write_bytes(canonical(summary))
    elif kind == "noncanonical": (p / "predictions.jsonl").write_bytes(b"\n".join(json.dumps(r).encode() for r in rows) + b"\n")
    if kind in {"row-count", "context-seed", "wrong-schema"}:
        manifest = json.loads((p / "manifest.json").read_text())
        if kind == "row-count": manifest["row_count"] = 9
        elif kind == "context-seed": manifest["config"]["seed"] = 7
        else: manifest["schema"] = "foreign"
        (p / "manifest.json").write_bytes(canonical(manifest))
    digest = rehash_bundle(p)
    with pytest.raises(ValueError): ev.verify_bundle(p, expected_manifest_sha256=digest)


@pytest.mark.parametrize("kind", ["empty-dir", "occupied-dir", "file", "symlink", "dangling-symlink"])
def test_existing_destinations_refused_without_changes(tmp_path, kind):
    *_, context, rows = prepared()
    p = tmp_path / "occupied"
    if kind.endswith("symlink"):
        target = tmp_path / "target"
        if kind == "symlink": target.mkdir()
        p.symlink_to(target)
    elif kind == "file": p.write_text("sentinel")
    else:
        p.mkdir()
        if kind == "occupied-dir": (p / "sentinel").write_text("preserve")
    with pytest.raises(FileExistsError): ev.publish_bundle(p, rows, context)
    if kind == "occupied-dir": assert (p / "sentinel").read_text() == "preserve"
    elif kind == "file": assert p.read_text() == "sentinel"
    elif kind.endswith("symlink"): assert p.is_symlink()
    else: assert p.is_dir() and not list(p.iterdir())
    assert not list(tmp_path.glob(".occupied-*"))


def test_concurrent_empty_destination_at_atomic_publication_is_never_replaced(tmp_path):
    *_, context, rows = prepared()
    p = tmp_path / "race"
    real = ev.rename_directory_no_replace
    def collision(source, destination):
        p.mkdir()
        return real(source, destination)
    with patch.object(ev, "rename_directory_no_replace", side_effect=collision):
        with pytest.raises(FileExistsError): ev.publish_bundle(p, rows, context)
    assert p.is_dir() and not list(p.iterdir()) and not list(tmp_path.glob(".race-*"))


def test_two_simultaneous_publishers_have_one_winner(tmp_path):
    *_, context, rows = prepared()
    p = tmp_path / "race"
    barrier, outcomes = threading.Barrier(2), []
    real = ev.rename_directory_no_replace
    def publish(source, target):
        barrier.wait(timeout=10)
        return real(source, target)
    def run():
        try: outcomes.append(("saved", ev.publish_bundle(p, copy.deepcopy(rows), copy.deepcopy(context))))
        except FileExistsError: outcomes.append(("refused", None))
    with patch.object(ev, "rename_directory_no_replace", side_effect=publish):
        threads = [threading.Thread(target=run) for _ in range(2)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=20)
        assert not any(thread.is_alive() for thread in threads)
    assert sorted(item[0] for item in outcomes) == ["refused", "saved"]
    digest = next(digest for status, digest in outcomes if status == "saved")
    ev.verify_bundle(p, expected_manifest_sha256=digest)
    assert not list(tmp_path.glob(".race-*"))


@pytest.mark.parametrize("failure", ["write", "verification", "unsupported-platform"])
def test_partial_write_or_publication_failure_has_no_success_directory(tmp_path, failure):
    *_, context, rows = prepared()
    if failure == "write": target, error = "_write_synced", OSError("injected disk write failure")
    elif failure == "verification": target, error = "verify_bundle", ValueError("injected saved-row failure")
    else: target, error = "rename_directory_no_replace", NotImplementedError("no atomic support")
    with patch.object(ev, target, side_effect=error):
        with pytest.raises(type(error)): ev.publish_bundle(tmp_path / "failed", rows, context)
    assert list(tmp_path.iterdir()) == []


class Tokenizer:
    padding_side = "left"
    truncation_side = "left"
    def __init__(self):
        self.mapping = {records()[0]["chosen"]: 3, records()[0]["rejected"]: 1,
                        "chosen1": 2, "rejected1": 5, "chosen2": 0, "rejected2": 0}
        self.seen = []
    def __call__(self, text, **kwargs):
        assert kwargs == {"truncation": True, "max_length": 512, "padding": "max_length", "return_tensors": "pt"}
        self.seen.append(text)
        return {"input_ids": torch.tensor([[0] * 510 + [2, self.mapping[text]]]),
                "attention_mask": torch.tensor([[0] * 510 + [1, 1]])}


class SimpleScorer(nn.Module):
    def __init__(self, matrix=False):
        super().__init__()
        self.encoder = nn.Linear(1, 1).requires_grad_(False)
        self.calls = 0
        self.matrix = matrix
    def forward(self, ids, mask):
        assert not self.training and not self.encoder.training
        self.calls += 1
        values = ids[:, -1].float()
        return values[:, None].expand(-1, ids.shape[0]) if self.matrix else values


def test_inference_alignment_no_duplicate_forwards_and_batch_size_invariance():
    reference = None
    for size in [1, 2, 3, 8]:
        _, _, pairs, _, context, _ = prepared(batch_size=size)
        scorer, tokenizer = SimpleScorer(), Tokenizer()
        rows = ev.infer_rows(scorer, tokenizer, pairs, context)
        assert scorer.calls == 2 * ((3 + size - 1) // size)
        assert [r["chosen_score"] for r in rows] == [3.0, 2.0, 0.0]
        assert [r["rejected_score"] for r in rows] == [1.0, 5.0, 0.0]
        assert [r["margin_float32"] for r in rows] == [2.0, -3.0, 0.0]
        assert set(tokenizer.seen) == {p[side] for p in pairs for side in ["chosen", "rejected"]}
        selected = [{key: row[key] for key in row if key != "evaluation_config_sha256"} for row in rows]
        if reference is None: reference = selected
        else: assert selected == reference


def test_original_matrix_bug_and_encoder_training_are_refused():
    _, _, pairs, _, context, _ = prepared()
    with pytest.raises(ValueError, match="rank-one"):
        ev.infer_rows(SimpleScorer(matrix=True), Tokenizer(), pairs, context)
    scorer = SimpleScorer()
    scorer.encoder.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        ev.infer_rows(scorer, Tokenizer(), pairs, context)


@pytest.mark.parametrize("kind", ["all-padding", "right-padding", "nonbinary", "wrong-width"])
def test_invalid_tokenized_traces_refused_before_scoring(kind):
    _, _, pairs, _, context, _ = prepared()
    tokenizer = Tokenizer()
    original = tokenizer.__call__
    class Invalid(Tokenizer):
        def __call__(self, text, **kwargs):
            result = original(text, **kwargs)
            if kind == "all-padding": result["attention_mask"].zero_()
            elif kind == "right-padding": result["attention_mask"] = torch.tensor([[1] * 2 + [0] * 510])
            elif kind == "nonbinary": result["attention_mask"][0, -1] = 2
            else: result = {key: val[:, :4] for key, val in result.items()}
            return result
    scorer = SimpleScorer()
    with pytest.raises(ValueError): ev.infer_rows(scorer, Invalid(), pairs, context)
    assert scorer.calls == 0


def real_args(tmp_path):
    from src.eval.eval_pairwise_orm import main
    raw, spec, pairs = input_data(mode="h1_diagnostic", split="validation")
    data = tmp_path / "validation.jsonl"; data.write_bytes(raw)
    descriptor = tmp_path / "input.json"; descriptor.write_bytes(canonical(spec))
    identity = checkpoint_identity()
    identity["source_sha256"] = source_identity(Path(__file__).resolve().parents[1])
    identity["dataset_sha256"] = {"train": "a" * 64, "validation": sha256(raw)}
    identity["run_config"]["data"] = {"train_path": str(tmp_path / "unused-train.jsonl"), "val_path": str(data)}
    identity["run_config"]["do_not_export"] = "confidential configuration string"
    provenance = tmp_path / "identity.json"; provenance.write_bytes(canonical(identity))
    model = checkpoint_model()
    with torch.no_grad():
        model.score.weight.zero_(); model.score.weight[0, 0] = 1; model.score.bias.zero_()
    digest = save_checkpoint(tmp_path / "checkpoint", model, identity=identity)
    args = SimpleNamespace(mode="h1_diagnostic", split="validation", seed=42, batch_size=2, max_length=512,
        run_id="h1-mocked-fixture", out_dir=str(tmp_path / "output"), input=str(data), input_manifest=str(descriptor),
        base_model=OPT_MODEL_ID, base_model_revision=OPT_REVISION, tokenizer_revision=OPT_REVISION,
        provenance=str(provenance), checkpoint=str(tmp_path / "checkpoint"), checkpoint_sha256=digest,
        engineering_only=True, device="cpu", precision="float32")
    return args, identity, pairs


def test_real_entrypoint_uses_actual_strict_checkpoint_loader_with_mocked_encoder_only(tmp_path):
    from src.eval.eval_pairwise_orm import main
    args, expected, _ = real_args(tmp_path)
    with patch("src.models.orm_scorer.AutoModel.from_pretrained", return_value=Encoder()) as factory, patch(
            "src.eval.eval_pairwise_orm.AutoTokenizer.from_pretrained", return_value=Tokenizer()) as tok:
        output = main(args)
    factory.assert_called_once_with(OPT_MODEL_ID, revision=OPT_REVISION)
    tok.assert_called_once_with(OPT_MODEL_ID, revision=OPT_REVISION)
    checked = ev.verify_bundle(args.out_dir, expected_manifest_sha256=output["manifest_sha256"])
    assert [r["margin_float32"] for r in checked["rows"]] == [2.0, -3.0, 0.0]
    scoring = checked["rows"][0]["scoring_identity"]
    assert scoring["checkpoint_manifest_sha256"] == args.checkpoint_sha256
    assert scoring["checkpoint_identity"]["identity_sha256"] == sha256(canonical(expected))
    assert scoring["checkpoint_identity"]["run_config_sha256"] == sha256(canonical(expected["run_config"]))
    assert scoring["encoder_loader_byte_binding_verified"] is False and scoring["confirmatory_authorized"] is False
    assert b"confidential configuration string" not in (Path(args.out_dir) / "predictions.jsonl").read_bytes()


@pytest.mark.parametrize("mode,split", [("h1_diagnostic", "test"), ("h1_diagnostic", "legacy_test"),
                                       ("h2_confirmatory", "h2_test")])
def test_reserved_and_confirmatory_modes_refused_before_any_input_access(mode, split):
    from src.eval.eval_pairwise_orm import main
    args = SimpleNamespace(mode=mode, split=split, base_model=OPT_MODEL_ID,
                           base_model_revision=OPT_REVISION, tokenizer_revision=OPT_REVISION)
    with patch.object(Path, "read_bytes") as read, patch("src.eval.eval_pairwise_orm.load_orm") as load:
        with pytest.raises(ValueError): main(args)
        read.assert_not_called(); load.assert_not_called()


def test_real_checkpoint_path_cannot_be_bypassed_with_legacy_full_state(tmp_path):
    from src.eval.eval_pairwise_orm import main
    args, _, _ = real_args(tmp_path)
    legacy = tmp_path / "legacy.pt"; torch.save(checkpoint_model().state_dict(), legacy)
    args.checkpoint = str(legacy)
    with patch("src.models.orm_scorer.AutoModel.from_pretrained") as factory:
        with pytest.raises(ValueError, match="legacy/full-state"): main(args)
        factory.assert_not_called()


def test_declared_split_path_mismatch_never_opens_reserved_file(tmp_path):
    from src.eval.eval_pairwise_orm import main
    args, _, _ = real_args(tmp_path)
    reserved = tmp_path / "reserved-test-do-not-read.jsonl"
    args.input = str(reserved)
    original = Path.read_bytes
    def read(path):
        assert path != reserved, "Reserved file content accessed"
        return original(path)
    with patch.object(Path, "read_bytes", read), patch("src.models.orm_scorer.AutoModel.from_pretrained") as factory:
        with pytest.raises(ValueError, match="content was not read"): main(args)
        factory.assert_not_called()
    assert not reserved.exists()


def test_real_seed_mismatch_or_no_explicit_engineering_flag_refused(tmp_path):
    from src.eval.eval_pairwise_orm import main
    args, _, _ = real_args(tmp_path)
    args.seed = 123
    with patch("src.models.orm_scorer.AutoModel.from_pretrained") as factory:
        with pytest.raises(ValueError, match="seed"): main(args)
        factory.assert_not_called()
    args.seed, args.engineering_only = 42, False
    with patch.object(Path, "read_bytes") as read:
        with pytest.raises(ValueError, match="NO-GO"): main(args)
        read.assert_not_called()


def test_actual_synthetic_cli_verify_and_structural_separation(tmp_path):
    raw, spec, _, fixture, _, _ = prepared()
    data, descriptor, scores = tmp_path / "pairs.jsonl", tmp_path / "input.json", tmp_path / "scores.json"
    data.write_bytes(raw); descriptor.write_bytes(canonical(spec)); scores.write_bytes(fixture)
    root = Path(__file__).resolve().parents[1]
    base = [sys.executable, "src/eval/eval_pairwise_orm.py"]
    command = base + ["synthetic", "--input", str(data), "--input_manifest", str(descriptor), "--scores", str(scores),
        "--split", "synthetic/fixture", "--seed", "42", "--run_id", "cli-fixture", "--out_dir", str(tmp_path / "output")]
    environment = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["summary"]["strict_wins"] == 1
    verify = subprocess.run(base + ["verify", "--bundle", str(tmp_path / "output"), "--manifest_sha256", result["manifest_sha256"]],
                            cwd=root, env=environment, capture_output=True, text=True, timeout=60)
    assert verify.returncode == 0 and json.loads(verify.stdout) == result
    from src.eval.eval_pairwise_orm import parser
    with pytest.raises(SystemExit): parser().parse_args(command[2:] + ["--checkpoint", "forbidden.pt"])
    with pytest.raises(SystemExit): parser().parse_args(["score", "--scores", str(scores)])


def test_synthetic_main_does_not_call_real_factories_or_checkpoint_loader(tmp_path):
    from src.eval.eval_pairwise_orm import synthetic_main
    raw, spec, _, fixture, _, _ = prepared()
    for name, data in [("input.jsonl", raw), ("descriptor.json", canonical(spec)), ("scores.json", fixture)]:
        (tmp_path / name).write_bytes(data)
    args = SimpleNamespace(split="synthetic/fixture", seed=42, batch_size=2, max_length=512, run_id="fixture-run",
        out_dir=str(tmp_path / "output"), input=str(tmp_path / "input.jsonl"), input_manifest=str(tmp_path / "descriptor.json"), scores=str(tmp_path / "scores.json"))
    with patch("src.eval.eval_pairwise_orm.load_orm") as load, patch("src.eval.eval_pairwise_orm.AutoTokenizer.from_pretrained") as tokenizer:
        synthetic_main(args)
        load.assert_not_called(); tokenizer.assert_not_called()


@pytest.mark.parametrize("change", [lambda f: f["rows"].reverse(), lambda f: f["rows"][0].update(chosen_score=0.1),
    lambda f: f["rows"][0].update(chosen_token_length=0), lambda f: f.update(input_sha256="0" * 64)])
def test_malformed_synthetic_score_fixture_refused(change):
    _, spec, pairs, raw, context, _ = prepared()
    fixture = json.loads(raw); change(fixture); raw = canonical(fixture)
    context["scoring_identity"]["fixture_sha256"] = sha256(raw)
    with pytest.raises(ValueError): ev.synthetic_rows(pairs, raw, context)


def test_reused_trace_cannot_silently_change_declared_question_identity():
    rows = records()
    duplicate = copy.deepcopy(rows[0]); duplicate["meta"]["pair_id"] = "p-duplicate"
    rows[0]["meta"].update(task_id="task-a")
    duplicate["meta"].update(task_id="task-b")
    with pytest.raises(ValueError, match="question identity"):
        input_data([rows[0], duplicate])


def test_entire_single_pair_bundle_has_exact_denominator_one(tmp_path):
    _, spec, pairs = input_data([records()[0]])
    fixture = fixture_bytes(pairs, spec)
    context = ev.make_context(pairs, spec, run_id="single", seed=42, batch_size=8, device="precomputed", precision="float32",
        scoring_identity=ev.synthetic_identity("fixture-v1", sha256(fixture), "f" * 64))
    rows = ev.synthetic_rows(pairs, fixture, context)
    digest = ev.publish_bundle(tmp_path / "single", rows, context)
    result = ev.verify_bundle(tmp_path / "single", expected_manifest_sha256=digest)["summary"]
    assert result["strict_accuracy_denominator"] == result["strict_accuracy_numerator"] == 1
    assert result["strict_pairwise_accuracy"] == 1.0 and result["mean_margin"] == 2.0


def test_fp16_scores_are_exactly_promoted_before_finite_float32_margin():
    _, spec, pairs = input_data(mode="h1_diagnostic", split="validation")
    provenance = checkpoint_identity()
    provenance["source_sha256"] = "f" * 64
    provenance["dataset_sha256"]["validation"] = spec["input_sha256"]
    context = ev.make_context(pairs, spec, run_id="half-fixture", seed=42, batch_size=2, device="cuda", precision="float16",
        scoring_identity=ev.real_identity(provenance, "a" * 64, "f" * 64))
    pos = torch.tensor([65504, 2, 0], dtype=torch.float16).float()
    neg = torch.tensor([-65504, 5, 0], dtype=torch.float16).float()
    rows = conversion(pairs, context, pos, neg, source_score_dtype="float16")
    assert rows[0]["margin_float32"] == 131008.0
    assert rows[0]["source_score_dtype"] == "float16"
    assert ev.aggregate_rows(rows)["strict_wins"] == 1
    pos[0] = 0.1
    with pytest.raises(ValueError, match="FP16"):
        conversion(pairs, context, pos, neg, source_score_dtype="float16")


def test_failure_after_complete_and_partial_file_writes_cleans_everything(tmp_path):
    *_, context, rows = prepared()
    original = ev._write_synced
    def failing_write(path, data):
        if path.name == "summary.json":
            path.write_bytes(data[:11])
            raise OSError("disk full after predictions and partial summary")
        original(path, data)
    with patch.object(ev, "_write_synced", side_effect=failing_write):
        with pytest.raises(OSError, match="partial summary"):
            ev.publish_bundle(tmp_path / "failed", rows, context)
    assert list(tmp_path.iterdir()) == []


def test_binary64_aggregation_preserves_small_margin_under_cancellation():
    _, _, pairs, _, context, _ = prepared()
    rows = conversion(pairs, context, torch.tensor([1e20, 1.0, -1e20]), torch.zeros(3))
    result = ev.aggregate_rows(rows)
    assert result["mean_margin"] == 1 / 3  # FP32 summation would erase the middle term.
    assert result["strict_wins"] == 2 and result["losses"] == 1


def test_float64_near_tie_is_refused_instead_of_silently_becoming_float32_tie():
    _, _, pairs, _, context, _ = prepared()
    with pytest.raises(ValueError, match="float32"):
        conversion(pairs[:1], context, torch.tensor([1 + 1e-9], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64))



def test_raw_utf8_unicode_separator_is_trace_content_not_jsonl_row_delimiter():
    chosen = "synthetic\u2028trace\u0085content"
    raw = (json.dumps({"chosen": chosen, "rejected": "other synthetic trace"}, ensure_ascii=False) + "\n").encode("utf-8")
    spec = {"schema": INPUT_SCHEMA, "mode": "synthetic", "split_id": "synthetic/unicode",
            "input_sha256": sha256(raw), "pair_count": 1, "source": None}
    pairs = prepare_pairs(raw, spec, mode="synthetic", split="synthetic/unicode")
    assert len(pairs) == 1 and pairs[0]["chosen"] == chosen
    assert pairs[0]["chosen_text_sha256"] == sha256(chosen.encode("utf-8"))
