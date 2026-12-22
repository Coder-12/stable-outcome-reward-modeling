"""Auditable FP32 decisions and atomic evaluation evidence. No inference approval.

Scores carry side-specific source bindings. Digests prove equality to a retained
trust root, not authorship, genuine task lineage or mathematical adjudication.
"""
from __future__ import annotations

import copy
import math
import platform
import importlib.metadata
import os
from pathlib import Path
import shutil
import struct
import tempfile
from contextlib import nullcontext

import torch

from src.eval.pairwise_input import (BINDING_FIELDS, NULLABLE_FIELDS, identifier, order_sha256,
    pair_binding, parse_json, text_hash, validate_spec, validate_split)
from src.utils.checkpoint import (SCHEMA as CHECKPOINT_SCHEMA, IDENTITY_KEYS, canonical, rename_directory_no_replace,
    require_production_artifact, require_sha, sha256)

ROW_SCHEMA = "stable-orm-prediction-v1"
CONFIG_SCHEMA = "stable-orm-eval-config-v1"
BUNDLE_SCHEMA = "stable-orm-evaluation-bundle-v1"
SYNTHETIC_SCHEMA = "stable-orm-synthetic-scores-v1"
MARGIN_CONVENTION = "independent-FP32-scores;FP32-subtraction-on-CPU;strict-margin>0;exact-tie==0"
AGGREGATION = "binary64-math.fsum-of-serialized-FP32-values-divided-by-N"
COMMON_KEYS = {"schema", "evaluation_run_id", "evaluation_mode", "split_id", "seed", "input_sha256",
               "expected_pair_count", "expected_order_sha256", "evaluation_config_sha256", "scoring_identity"}
SCORE_KEYS = {"chosen_token_length", "rejected_token_length", "chosen_score", "rejected_score",
              "margin_float32", "strict_win", "exact_tie", "source_score_dtype"}
ROW_KEYS = COMMON_KEYS | BINDING_FIELDS | SCORE_KEYS
CONFIG_KEYS = {"schema", "run_id", "mode", "split_id", "seed", "batch_size", "device", "precision",
               "max_length", "padding_side", "truncation_side", "input_serialization", "input_spec",
               "expected_order_sha256", "scoring_identity", "margin_convention", "aggregation_convention", "runtime"}


def synthetic_identity(fixture_id, fixture_sha256, evaluator_source_sha256):
    identity = {"kind": "synthetic_scores", "fixture_id": fixture_id,
                "fixture_sha256": fixture_sha256, "evaluator_source_sha256": evaluator_source_sha256}
    validate_scoring_identity(identity, "synthetic")
    return identity


def real_identity(provenance, checkpoint_manifest_sha256, evaluator_source_sha256):
    require_production_artifact(provenance)
    # Bind the complete supplied identity by hash, but do not copy arbitrary
    # configuration strings/paths/secrets into every prediction row.
    projected = {key: copy.deepcopy(provenance[key]) for key in IDENTITY_KEYS - {"run_config"}}
    projected.update(run_config_sha256=sha256(canonical(provenance["run_config"])),
                     training_seed=provenance["run_config"].get("seed"),
                     identity_sha256=sha256(canonical(provenance)))
    identity = {"kind": "orm_engineering", "checkpoint_identity": projected,
                "checkpoint_schema": CHECKPOINT_SCHEMA, "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
                "evaluator_source_sha256": evaluator_source_sha256,
                "encoder_loader_byte_binding_verified": False, "confirmatory_authorized": False}
    validate_scoring_identity(identity, "h1_diagnostic")
    return identity


def validate_scoring_identity(identity, mode):
    if not isinstance(identity, dict):
        raise ValueError("Scoring identity required")
    if mode == "synthetic":
        if set(identity) != {"kind", "fixture_id", "fixture_sha256", "evaluator_source_sha256"} or identity["kind"] != "synthetic_scores":
            raise ValueError("Synthetic artifacts cannot carry real model/checkpoint certification")
        identifier(identity["fixture_id"])
        require_sha(identity["fixture_sha256"])
    elif mode == "h1_diagnostic":
        if set(identity) != {"kind", "checkpoint_identity", "checkpoint_schema", "checkpoint_manifest_sha256",
                              "evaluator_source_sha256", "encoder_loader_byte_binding_verified", "confirmatory_authorized"}:
            raise ValueError("Explicit real checkpoint/provenance fields required")
        if (identity["kind"] != "orm_engineering" or identity["checkpoint_schema"] != CHECKPOINT_SCHEMA or
                identity["encoder_loader_byte_binding_verified"] is not False or identity["confirmatory_authorized"] is not False):
            raise ValueError("Unverified inference cannot be certified")
        projected = identity["checkpoint_identity"]
        if (not isinstance(projected, dict) or
                set(projected) != (IDENTITY_KEYS - {"run_config"}) | {"run_config_sha256", "training_seed", "identity_sha256"}):
            raise ValueError("Invalid checkpoint identity projection")
        for key in ("run_config_sha256", "identity_sha256"):
            require_sha(projected[key])
        if type(projected["training_seed"]) is not int or not 0 <= projected["training_seed"] < 2**32:
            raise ValueError("Checkpoint training seed required")
        declared = {key: projected[key] for key in IDENTITY_KEYS - {"run_config"}}
        declared["run_config"] = {"seed": projected["training_seed"], "config_sha256": projected["run_config_sha256"]}
        require_production_artifact(declared)
        require_sha(identity["checkpoint_manifest_sha256"])
        if identity["checkpoint_identity"]["source_sha256"] != identity["evaluator_source_sha256"]:
            raise ValueError("Executing/evaluated checkpoint source identity mismatch")
    else:
        raise ValueError("Confirmatory output is unavailable")
    require_sha(identity["evaluator_source_sha256"])
    canonical(identity)


def validate_context(context):
    if not isinstance(context, dict) or set(context) != CONFIG_KEYS or context["schema"] != CONFIG_SCHEMA:
        raise ValueError("Invalid evaluation configuration schema")
    mode, split = context["mode"], context["split_id"]
    if mode not in {"synthetic", "h1_diagnostic"}:
        raise ValueError("Confirmatory execution is disabled")
    validate_spec(context["input_spec"], mode, split)
    identifier(context["run_id"])
    if type(context["seed"]) is not int or not 0 <= context["seed"] < 2**32:
        raise ValueError("Explicit uint32 evaluation seed required")
    if type(context["batch_size"]) is not int or context["batch_size"] <= 0:
        raise ValueError("Positive batch size required")
    if (context["max_length"] != 512 or type(context["max_length"]) is not int or
            context["padding_side"] != "left" or context["truncation_side"] != "left" or
            context["input_serialization"] != "trace-text-utf8-exact-v1" or
            context["margin_convention"] != MARGIN_CONVENTION or context["aggregation_convention"] != AGGREGATION):
        raise ValueError("Locked input/numerical conventions changed")
    if mode == "synthetic":
        if context["device"] != "precomputed" or context["precision"] != "float32":
            raise ValueError("Synthetic evidence uses explicitly precomputed FP32 scores")
    elif (context["device"] not in {"cpu", "cuda"} or context["precision"] not in {"float32", "float16"} or
          (context["device"] == "cpu" and context["precision"] != "float32")):
        raise ValueError("Invalid explicit inference device/precision")
    runtime = context["runtime"]
    if (not isinstance(runtime, dict) or set(runtime) != {"python", "torch", "numpy", "transformers", "tokenizers", "cpu_threads", "deterministic_algorithms"} or
            type(runtime["cpu_threads"]) is not int or runtime["cpu_threads"] <= 0 or type(runtime["deterministic_algorithms"]) is not bool or
            any(not isinstance(runtime[key], str) or not runtime[key] for key in ["python", "torch", "numpy", "transformers", "tokenizers"])):
        raise ValueError("Explicit evaluation runtime identity required")
    require_sha(context["expected_order_sha256"])
    validate_scoring_identity(context["scoring_identity"], mode)
    if mode == "h1_diagnostic":
        expected = context["scoring_identity"]["checkpoint_identity"]["dataset_sha256"][split]
        if context["seed"] != context["scoring_identity"]["checkpoint_identity"]["training_seed"]:
            raise ValueError("Declared model seed differs from checkpoint training seed")
        if context["input_spec"]["input_sha256"] != expected:
            raise ValueError("Evaluation split differs from checkpoint dataset identity")
    canonical(context)


def make_context(pairs, spec, *, run_id, seed, batch_size, device, precision, scoring_identity):
    context = {"schema": CONFIG_SCHEMA, "run_id": run_id, "mode": spec["mode"], "split_id": spec["split_id"],
        "seed": seed, "batch_size": batch_size, "device": device, "precision": precision,
        "max_length": 512, "padding_side": "left", "truncation_side": "left",
        "input_serialization": "trace-text-utf8-exact-v1", "input_spec": copy.deepcopy(spec),
        "expected_order_sha256": order_sha256(pairs), "scoring_identity": copy.deepcopy(scoring_identity),
        "margin_convention": MARGIN_CONVENTION, "aggregation_convention": AGGREGATION,
        "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                    **{key: importlib.metadata.version(key) for key in ["numpy", "transformers", "tokenizers"]},
                    "cpu_threads": torch.get_num_threads(),
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}}
    validate_context(context)
    if len(pairs) != spec["pair_count"] or [p["pair_index"] for p in pairs] != list(range(len(pairs))):
        raise ValueError("Input pair count/order mismatch")
    return context


def common_fields(context):
    return {"schema": ROW_SCHEMA, "evaluation_run_id": context["run_id"], "evaluation_mode": context["mode"],
            "split_id": context["split_id"], "seed": context["seed"],
            "input_sha256": context["input_spec"]["input_sha256"],
            "expected_pair_count": context["input_spec"]["pair_count"],
            "expected_order_sha256": context["expected_order_sha256"],
            "evaluation_config_sha256": sha256(canonical(context)),
            "scoring_identity": copy.deepcopy(context["scoring_identity"])}


def side_bindings(pairs, side):
    if side not in {"chosen", "rejected"}:
        raise ValueError("Explicit chosen/rejected side required")
    return [{"pair_index": p["pair_index"], "pair_id": p["pair_id"],
             "text_sha256": p[f"{side}_text_sha256"]} for p in pairs]


def _score_vector(values, count):
    if (not isinstance(values, torch.Tensor) or values.layout != torch.strided or
            values.dtype != torch.float32 or values.shape != (count,) or not torch.isfinite(values).all()):
        raise ValueError("Finite aligned rank-one float32 score vectors required")
    return values.detach().cpu()


def _length_vector(values, count):
    if (not isinstance(values, torch.Tensor) or values.dtype != torch.int64 or values.shape != (count,) or
            not ((values >= 1) & (values <= 512)).all()):
        raise ValueError("Valid-token lengths must be int64 vectors in [1,512]")
    return values.cpu().tolist()


def score_rows(pairs, *, chosen_scores, rejected_scores, chosen_bindings, rejected_bindings,
               chosen_lengths, rejected_lengths, context, source_score_dtype="float32"):
    validate_context(context)
    count = len(pairs)
    if not count or canonical(chosen_bindings) != canonical(side_bindings(pairs, "chosen")) or canonical(rejected_bindings) != canonical(side_bindings(pairs, "rejected")):
        raise ValueError("Chosen/rejected score-to-pair source binding mismatch")
    if source_score_dtype not in {"float32", "float16"} or (source_score_dtype == "float16" and context["precision"] != "float16"):
        raise ValueError("Unexpected source score dtype")
    pos, neg = _score_vector(chosen_scores, count), _score_vector(rejected_scores, count)
    if source_score_dtype == "float16" and (not torch.equal(pos.half().float(), pos) or not torch.equal(neg.half().float(), neg)):
        raise ValueError("Declared FP16 source scores are not exactly representable in FP16")
    c_lengths, r_lengths = _length_vector(chosen_lengths, count), _length_vector(rejected_lengths, count)
    margin = pos - neg  # Both operands AND subtraction are float32 on CPU.
    if not torch.isfinite(margin).all() or not torch.equal(margin > 0, pos > neg) or not torch.equal(margin == 0, pos == neg):
        raise ValueError("Nonfinite margin or numerical comparison changed ordering")
    common, result = common_fields(context), []
    for pair, c, r, m, c_len, r_len in zip(pairs, pos.tolist(), neg.tolist(), margin.tolist(), c_lengths, r_lengths):
        result.append({**copy.deepcopy(common), **pair_binding(pair), "chosen_score": c, "rejected_score": r,
                       "margin_float32": m, "chosen_token_length": c_len, "rejected_token_length": r_len,
                       "strict_win": m > 0, "exact_tie": m == 0, "source_score_dtype": source_score_dtype})
    return result


def _float32(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Finite float32-representable number required")
    try:
        result = struct.unpack("!f", struct.pack("!f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError("Float32 overflow") from error
    if not math.isfinite(result):
        raise ValueError("Nonfinite float32 result")
    return result


def _validate_row(row):
    if not isinstance(row, dict) or set(row) != ROW_KEYS or row["schema"] != ROW_SCHEMA:
        raise ValueError("Invalid prediction row schema")
    validate_split(row["evaluation_mode"], row["split_id"])
    if row["evaluation_mode"] not in {"synthetic", "h1_diagnostic"}:
        raise ValueError("No confirmatory prediction rows")
    identifier(row["evaluation_run_id"])
    identifier(row["pair_id"])
    identifier(row["source_pair_id"], nullable=True)
    for key in NULLABLE_FIELDS:
        identifier(row[key], nullable=True)
    for key in ["input_sha256", "expected_order_sha256", "evaluation_config_sha256", "chosen_text_sha256", "rejected_text_sha256"]:
        require_sha(row[key])
    for key in ["same_question_evidence_sha256", "adjudication_evidence_sha256"]:
        if row[key] is not None:
            require_sha(row[key])
    for key in ["pair_index", "expected_pair_count", "seed", "chosen_token_length", "rejected_token_length"]:
        if type(row[key]) is not int:
            raise ValueError("Prediction index/count/length/seed must be integer")
    if not (0 <= row["pair_index"] < row["expected_pair_count"] and 0 <= row["seed"] < 2**32 and
            1 <= row["chosen_token_length"] <= 512 and 1 <= row["rejected_token_length"] <= 512):
        raise ValueError("Invalid prediction index/count/token length")
    if row["task_id"] is not None and any(row[key] is not None and row[key] != row["task_id"] for key in ["chosen_task_id", "rejected_task_id"]):
        raise ValueError("Contradictory task/endpoint identity")
    source_id = row["source_pair_id"]
    if source_id is None:
        expected = f"sha256:{row['input_sha256']}:row:{row['pair_index']}"
        if row["pair_id_kind"] != "file_row_locator" or row["pair_id"] != expected:
            raise ValueError("Fabricated source pair identity")
    elif row["pair_id_kind"] != "source_pair_id" or row["pair_id"] != source_id:
        raise ValueError("Source pair identity mismatch")
    if (row["chosen_trace_id"] is not None and row["chosen_trace_id"] == row["rejected_trace_id"]) or row["chosen_text_sha256"] == row["rejected_text_sha256"]:
        raise ValueError("Contradictory pair endpoints")
    labels = (row["chosen_label"], row["rejected_label"])
    if labels == (None, None):
        convention = "chosen_rejected_order_labels_unavailable"
    elif all(type(value) is int for value in labels) and labels == (1, 0):
        convention = "source_chosen_1_rejected_0_unverified"
    else:
        raise ValueError("Inconsistent source labels")
    if row["label_convention"] != convention or row["metadata_status"] != ("synthetic" if row["evaluation_mode"] == "synthetic" else "declared_unverified"):
        raise ValueError("Unsupported label/metadata certification")
    for key in ["chosen_score", "rejected_score", "margin_float32"]:
        if type(row[key]) is not float or _float32(row[key]) != row[key]:
            raise ValueError("Serialized score/margin is not exact finite float32")
    margin = _float32(row["chosen_score"] - row["rejected_score"])
    if (row["margin_float32"] != margin or type(row["strict_win"]) is not bool or type(row["exact_tie"]) is not bool or
            row["strict_win"] != (margin > 0) or row["exact_tie"] != (margin == 0) or
            (margin > 0) != (row["chosen_score"] > row["rejected_score"]) or
            (margin == 0) != (row["chosen_score"] == row["rejected_score"])):
        raise ValueError("Prediction decision/margin inconsistency")
    if row["source_score_dtype"] not in {"float16", "float32"} or (row["evaluation_mode"] == "synthetic" and row["source_score_dtype"] != "float32"):
        raise ValueError("Inconsistent source score dtype")
    if row["source_score_dtype"] == "float16":
        for key in ("chosen_score", "rejected_score"):
            try:
                rounded = struct.unpack("!e", struct.pack("!e", row[key]))[0]
            except (OverflowError, struct.error) as error:
                raise ValueError("Declared FP16 source score overflows FP16") from error
            if rounded != row[key]:
                raise ValueError("Declared FP16 source score is not FP16 representable")
    validate_scoring_identity(row["scoring_identity"], row["evaluation_mode"])
    if row["evaluation_mode"] == "h1_diagnostic" and row["seed"] != row["scoring_identity"]["checkpoint_identity"]["training_seed"]:
        raise ValueError("Prediction seed differs from checkpoint training seed")


def aggregate_rows(rows):
    """Recompute solely from saved row values, including complete row/order checks."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Cannot aggregate an empty evaluation")
    first, seen, trace_map, text_labels = rows[0], set(), {}, {}
    for index, row in enumerate(rows):
        _validate_row(row)
        if row["pair_index"] != index or row["pair_id"] in seen:
            raise ValueError("Missing/reordered/duplicate prediction row")
        seen.add(row["pair_id"])
        if any(row[key] != first[key] for key in COMMON_KEYS):
            raise ValueError("Inconsistent evaluation metadata")
        for side in ["chosen", "rejected"]:
            trace_id, digest, label = row[f"{side}_trace_id"], row[f"{side}_text_sha256"], row[f"{side}_label"]
            task = row[f"{side}_task_id"] or row["task_id"]
            if trace_id is not None:
                if trace_id in trace_map:
                    old_hash, old_label, old_task = trace_map[trace_id]
                    if (old_hash != digest or (label is not None and old_label is not None and old_label != label) or
                            (task is not None and old_task is not None and task != old_task)):
                        raise ValueError("Contradictory trace identity in predictions")
                    label = old_label if label is None else label
                    task = old_task if task is None else task
                trace_map[trace_id] = (digest, label, task)
            if label is not None:
                if digest in text_labels and text_labels[digest] != label:
                    raise ValueError("Contradictory source label in predictions")
                text_labels[digest] = label
    n = len(rows)
    if n != first["expected_pair_count"] or order_sha256(rows) != first["expected_order_sha256"]:
        raise ValueError("Prediction row count/source order commitment mismatch")
    wins = sum(row["strict_win"] for row in rows)
    ties = sum(row["exact_tie"] for row in rows)
    def score_summary(key):
        values = [row[key] for row in rows]
        return {"mean": math.fsum(values) / n, "min": min(values), "max": max(values)}
    return {"schema": "stable-orm-evaluation-summary-v1", "evaluation_run_id": first["evaluation_run_id"],
        "evaluation_mode": first["evaluation_mode"], "split_id": first["split_id"],
        "evaluation_config_sha256": first["evaluation_config_sha256"],
        "total_evaluated_pairs": n, "valid_evaluated_pairs": n, "strict_wins": wins,
        "losses": n - wins - ties, "exact_ties": ties,
        "strict_accuracy_numerator": wins, "strict_accuracy_denominator": n,
        "strict_pairwise_accuracy": wins / n, "tie_rate": ties / n,
        "half_credit_tie_accuracy": (wins + 0.5 * ties) / n,
        "mean_margin": math.fsum(row["margin_float32"] for row in rows) / n,
        "aggregation_convention": AGGREGATION,
        "chosen_scores": score_summary("chosen_score"), "rejected_scores": score_summary("rejected_score"),
        "h2_task_accuracy": None,
        "h2_unavailable_reason": "No independently verified same-question grouping/adjudication, byte-bound model or confirmatory authorization",
        "confidence_intervals": None, "interpretation": "Source-order ranking only; no mathematical-correctness, calibration or task-population claim"}


def _write_synced(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_bundle(path, *, expected_manifest_sha256):
    require_sha(expected_manifest_sha256)
    path = Path(path)
    names = {"manifest.json", "predictions.jsonl", "summary.json"}
    if path.is_symlink() or not path.is_dir() or {p.name for p in path.iterdir()} != names:
        raise ValueError("Missing/extra evaluation bundle files")
    if any((path / name).is_symlink() or not (path / name).is_file() for name in names):
        raise ValueError("Bundle files must be regular local files")
    manifest_raw = (path / "manifest.json").read_bytes()
    if sha256(manifest_raw) != expected_manifest_sha256:
        raise ValueError("Evaluation manifest digest mismatch")
    manifest = parse_json(manifest_raw)
    if (not isinstance(manifest, dict) or set(manifest) != {"schema", "config", "files", "row_count"} or
            manifest["schema"] != BUNDLE_SCHEMA or canonical(manifest) != manifest_raw):
        raise ValueError("Invalid/noncanonical evaluation manifest")
    context = manifest["config"]
    validate_context(context)
    if not isinstance(manifest["files"], dict) or set(manifest["files"]) != {"predictions.jsonl", "summary.json"}:
        raise ValueError("Invalid bundle file manifest")
    content = {}
    for name, record in manifest["files"].items():
        if not isinstance(record, dict) or set(record) != {"sha256", "size_bytes"}:
            raise ValueError("Invalid file integrity record")
        require_sha(record["sha256"])
        raw = (path / name).read_bytes()
        if type(record["size_bytes"]) is not int or len(raw) != record["size_bytes"] or sha256(raw) != record["sha256"]:
            raise ValueError(f"Evaluation file digest/size mismatch: {name}")
        content[name] = raw
    rows = []
    for line in content["predictions.jsonl"].splitlines(keepends=True):
        row = parse_json(line)
        if canonical(row) + b"\n" != line:
            raise ValueError("Noncanonical prediction JSONL")
        rows.append(row)
    regenerated = aggregate_rows(rows)
    if type(manifest["row_count"]) is not int or manifest["row_count"] != len(rows):
        raise ValueError("Manifest row count mismatch")
    common = common_fields(context)
    for row in rows:
        if any(row[key] != common[key] for key in COMMON_KEYS):
            raise ValueError("Row/configuration binding mismatch")
        if row["source_score_dtype"] == "float16" and context["precision"] != "float16":
            raise ValueError("Row/configuration precision mismatch")
        declared_source = context["input_spec"]["source"]
        if declared_source is not None and row["source"] != declared_source:
            raise ValueError("Row/input source mismatch")
    summary = parse_json(content["summary.json"])
    if canonical(summary) != content["summary.json"] or canonical(regenerated) != content["summary.json"]:
        raise ValueError("Summary does not reproduce exactly from saved rows")
    return {"manifest": manifest, "rows": rows, "summary": regenerated}


def publish_bundle(destination, rows, context):
    validate_context(context)
    summary = aggregate_rows(rows)
    common = common_fields(context)
    if any(any(row[key] != common[key] for key in COMMON_KEYS) for row in rows):
        raise ValueError("Output row/configuration mismatch")
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        data = {"predictions.jsonl": b"".join(canonical(row) + b"\n" for row in rows),
                "summary.json": canonical(summary)}
        for name, raw in data.items():
            _write_synced(temp / name, raw)
        manifest = {"schema": BUNDLE_SCHEMA, "config": context, "row_count": len(rows),
                    "files": {name: {"sha256": sha256(raw), "size_bytes": len(raw)} for name, raw in data.items()}}
        raw_manifest = canonical(manifest)
        digest = sha256(raw_manifest)
        _write_synced(temp / "manifest.json", raw_manifest)
        verify_bundle(temp, expected_manifest_sha256=digest)  # Re-read persisted rows before publication.
        _sync_dir(temp)
        rename_directory_no_replace(temp, destination)
        _sync_dir(destination.parent)
        return digest
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def synthetic_rows(pairs, fixture_raw, context):
    validate_context(context)
    identity = context["scoring_identity"]
    if context["mode"] != "synthetic" or sha256(fixture_raw) != identity["fixture_sha256"]:
        raise ValueError("Synthetic fixture identity mismatch")
    fixture = parse_json(fixture_raw)
    if (not isinstance(fixture, dict) or set(fixture) != {"schema", "fixture_id", "input_sha256", "rows"} or
            fixture["schema"] != SYNTHETIC_SCHEMA or fixture["fixture_id"] != identity["fixture_id"] or
            fixture["input_sha256"] != context["input_spec"]["input_sha256"] or
            not isinstance(fixture["rows"], list) or len(fixture["rows"]) != len(pairs)):
        raise ValueError("Invalid synthetic fixture schema/input identity/count")
    expected_fields = {"pair_index", "pair_id", "chosen_text_sha256", "rejected_text_sha256",
                       "chosen_score", "rejected_score", "chosen_token_length", "rejected_token_length"}
    for pair, row in zip(pairs, fixture["rows"]):
        if not isinstance(row, dict) or set(row) != expected_fields:
            raise ValueError("Invalid synthetic score row")
        for key in ["pair_index", "pair_id", "chosen_text_sha256", "rejected_text_sha256"]:
            if type(row[key]) is not type(pair[key]) or row[key] != pair[key]:
                raise ValueError("Synthetic score binding/order mismatch")
        for side in ["chosen", "rejected"]:
            value = row[f"{side}_score"]
            if _float32(value) != value:
                raise ValueError("Synthetic score JSON must contain exact float32 values")
            length = row[f"{side}_token_length"]
            if type(length) is not int or not 1 <= length <= 512:
                raise ValueError("Invalid synthetic token length")
    result = []
    for start in range(0, len(pairs), context["batch_size"]):
        batch = pairs[start:start + context["batch_size"]]
        values = fixture["rows"][start:start + len(batch)]
        result.extend(score_rows(batch,
            chosen_scores=torch.tensor([row["chosen_score"] for row in values], dtype=torch.float32),
            rejected_scores=torch.tensor([row["rejected_score"] for row in values], dtype=torch.float32),
            chosen_bindings=side_bindings(batch, "chosen"), rejected_bindings=side_bindings(batch, "rejected"),
            chosen_lengths=torch.tensor([row["chosen_token_length"] for row in values], dtype=torch.int64),
            rejected_lengths=torch.tensor([row["rejected_token_length"] for row in values], dtype=torch.int64), context=context))
    return result


def _encode(tokenizer, texts):
    encoded = [tokenizer(text, truncation=True, max_length=512, padding="max_length", return_tensors="pt") for text in texts]
    ids, masks = [], []
    for item in encoded:
        if not isinstance(item, dict) and not hasattr(item, "keys"):
            raise ValueError("Tokenizer must return input IDs and mask")
        if not {"input_ids", "attention_mask"} <= set(item):
            raise ValueError("Tokenizer IDs/mask missing")
        token, mask = item["input_ids"], item["attention_mask"]
        if (not isinstance(token, torch.Tensor) or not isinstance(mask, torch.Tensor) or
                token.shape != (1, 512) or mask.shape != token.shape or token.dtype != torch.int64 or
                mask.dtype not in {torch.int64, torch.bool} or token.device.type != "cpu" or mask.device.type != "cpu"):
            raise ValueError("Tokenizer must retain the established CPU (1,512) ID/mask contract")
        if not ((mask == 0) | (mask == 1)).all() or not mask.any() or (mask[:, 1:].long() < mask[:, :-1].long()).any():
            raise ValueError("Empty/nonbinary/non-left-padded valid-token trace")
        ids.append(token)
        masks.append(mask)
    return torch.cat(ids), torch.cat(masks)


@torch.no_grad()
def infer_rows(model, tokenizer, pairs, context):
    """Shared production-compatible batching; fixtures may test it without weights.

    Acquisition/strict checkpoint approval belongs to the caller, never here.
    """
    validate_context(context)
    if order_sha256(pairs) != context["expected_order_sha256"] or len(pairs) != context["input_spec"]["pair_count"]:
        raise ValueError("Input pair order/count changed before scoring")
    if tokenizer.padding_side != "left" or tokenizer.truncation_side != "left":
        raise ValueError("Left padding and truncation required")
    if any(p.requires_grad for p in model.encoder.parameters()):
        raise ValueError("Encoder must be frozen")
    model.eval()
    # Synthetic context selects a CPU fixture here; synthetic CLI never calls models.
    device = "cpu" if context["mode"] == "synthetic" else context["device"]
    result = []
    for start in range(0, len(pairs), context["batch_size"]):
        batch = pairs[start:start + context["batch_size"]]
        for pair in batch:
            if any(text_hash(pair[side]) != pair[f"{side}_text_sha256"] for side in ["chosen", "rejected"]):
                raise ValueError("Serialized trace changed before scoring")
        c_ids, c_mask = _encode(tokenizer, [p["chosen"] for p in batch])
        r_ids, r_mask = _encode(tokenizer, [p["rejected"] for p in batch])
        c_lengths, r_lengths = c_mask.sum(1).long(), r_mask.sum(1).long()
        amp = torch.autocast("cuda", dtype=torch.float16) if context["precision"] == "float16" else nullcontext()
        with amp:
            pos = model(c_ids.to(device), c_mask.to(device))
            neg = model(r_ids.to(device), r_mask.to(device))
        if not isinstance(pos, torch.Tensor) or not isinstance(neg, torch.Tensor) or pos.dtype != neg.dtype or pos.dtype not in {torch.float16, torch.float32}:
            raise ValueError("Unsupported inference score dtype")
        original_dtype = "float16" if pos.dtype == torch.float16 else "float32"
        result.extend(score_rows(batch, chosen_scores=pos.float(), rejected_scores=neg.float(),
            chosen_bindings=side_bindings(batch, "chosen"), rejected_bindings=side_bindings(batch, "rejected"),
            chosen_lengths=c_lengths, rejected_lengths=r_lengths, context=context, source_score_dtype=original_dtype))
    aggregate_rows(result)
    return result
