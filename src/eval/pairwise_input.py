"""Strict source-record identity, without granting mathematical/source certification."""
from __future__ import annotations

import json
import math

from src.utils.checkpoint import canonical, require_sha, sha256

INPUT_SCHEMA = "stable-orm-eval-input-v1"
META_FIELDS = {"pair_id", "task_id", "chosen_task_id", "rejected_task_id", "chosen_trace_id",
               "rejected_trace_id", "source", "provenance_group", "split_id", "chosen_label",
               "rejected_label", "template", "same_question_evidence_sha256", "adjudication_evidence_sha256"}
ALIASES = {"chosen_chain_id": "chosen_trace_id", "rejected_chain_id": "rejected_trace_id"}
NULLABLE_FIELDS = {"task_id", "chosen_task_id", "rejected_task_id", "chosen_trace_id", "rejected_trace_id",
                   "source", "provenance_group", "source_template", "same_question_evidence_sha256",
                   "adjudication_evidence_sha256"}
BINDING_FIELDS = {"pair_index", "pair_id", "pair_id_kind", "source_pair_id", "chosen_text_sha256",
                  "rejected_text_sha256", "chosen_label", "rejected_label", "label_convention",
                  "metadata_status"} | NULLABLE_FIELDS


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(raw):
    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")
    try:
        def finite_float(value):
            parsed = float(value)
            if not math.isfinite(parsed):
                raise ValueError("Nonfinite JSON number")
            return parsed
        return json.loads(raw, object_pairs_hook=_object, parse_constant=reject_constant, parse_float=finite_float)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid UTF-8/JSON") from error


def identifier(value, *, nullable=False):
    if value is None and nullable:
        return
    if (not isinstance(value, str) or not value or value.strip() != value or
            any(ord(c) < 32 for c in value)):
        raise ValueError("Expected a nonblank identifier without control/edge whitespace")
    try:
        value.encode("utf-8")
    except UnicodeError as error:
        raise ValueError("Invalid Unicode identifier") from error


def text_hash(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Chosen/rejected text must be a nonblank string")
    try:
        return sha256(text.encode("utf-8"))
    except UnicodeError as error:
        raise ValueError("Invalid Unicode trace serialization") from error


def validate_split(mode, split):
    identifier(split)
    if mode == "synthetic":
        if not split.startswith("synthetic/") or not split[len("synthetic/"):]:
            raise ValueError("Synthetic runs require a synthetic/ split namespace")
    elif mode == "h1_diagnostic":
        if split not in {"train", "validation"}:
            raise ValueError("Reserved/held-out splits are not permitted; select train or validation")
    elif mode == "h2_compatible":
        pass  # Structural schema checks only; never an executable scoring mode.
    else:
        raise ValueError("Confirmatory scoring is disabled; no input access permitted")


def validate_spec(spec, mode, split):
    validate_split(mode, split)
    if not isinstance(spec, dict) or set(spec) != {"schema", "mode", "split_id", "input_sha256", "pair_count", "source"}:
        raise ValueError("Invalid input descriptor fields")
    if spec["schema"] != INPUT_SCHEMA or spec["mode"] != mode or spec["split_id"] != split:
        raise ValueError("Input schema/mode/split mismatch")
    require_sha(spec["input_sha256"])
    if type(spec["pair_count"]) is not int or spec["pair_count"] <= 0:
        raise ValueError("Nonempty input pair count required")
    identifier(spec["source"], nullable=True)


def pair_binding(pair):
    return {key: pair[key] for key in sorted(BINDING_FIELDS)}


def order_sha256(pairs):
    return sha256(canonical([pair_binding(pair) for pair in pairs]))


def prepare_pairs(raw, spec, *, mode, split):
    """Hash and parse supplied bytes, never acquire/read a dataset implicitly."""
    validate_spec(spec, mode, split)
    if not isinstance(raw, bytes) or sha256(raw) != spec["input_sha256"]:
        raise ValueError("Exact input-byte digest mismatch")
    try:
        lines = raw.decode("utf-8").split("\n")
        if lines[-1] == "":
            lines.pop()  # Optional final LF; internal blank records still fail.
    except UnicodeError as error:
        raise ValueError("Invalid UTF-8 input") from error
    if not lines or any(not line.strip() for line in lines) or len(lines) != spec["pair_count"]:
        raise ValueError("Empty/blank input rows or descriptor count mismatch")
    result, seen, trace_map, text_labels = [], set(), {}, {}
    for index, line in enumerate(lines):
        row = parse_json(line)
        if not isinstance(row, dict) or not {"chosen", "rejected"} <= set(row) or set(row) - ({"chosen", "rejected", "meta"} | META_FIELDS):
            raise ValueError("Invalid pair fields")
        meta = row.get("meta", {})
        if not isinstance(meta, dict) or set(meta) - (META_FIELDS | set(ALIASES)):
            raise ValueError("Ambiguous/unsupported pair metadata")
        values = {}
        for source in [{k: v for k, v in row.items() if k in META_FIELDS}, meta]:
            for key, value in source.items():
                key = ALIASES.get(key, key)
                if key in values and (type(values[key]) is not type(value) or values[key] != value):
                    raise ValueError(f"Contradictory metadata alias: {key}")
                values[key] = value
        for key in META_FIELDS - {"chosen_label", "rejected_label"}:
            identifier(values.get(key), nullable=True)
        if values.get("task_id") is not None and any(values.get(key) is not None and values[key] != values["task_id"] for key in ["chosen_task_id", "rejected_task_id"]):
            raise ValueError("Contradictory task/endpoint identity")
        for key in ["same_question_evidence_sha256", "adjudication_evidence_sha256"]:
            if values.get(key) is not None:
                require_sha(values[key])
        if values.get("split_id") is not None and values["split_id"] != split:
            raise ValueError("Per-pair split mismatch")
        if spec["source"] is not None and values.get("source") is not None and values["source"] != spec["source"]:
            raise ValueError("Source declaration mismatch")
        chosen_label, rejected_label = values.get("chosen_label"), values.get("rejected_label")
        labelled = chosen_label is not None or rejected_label is not None
        if labelled and (type(chosen_label) is not int or type(rejected_label) is not int or
                         (chosen_label, rejected_label) != (1, 0)):
            raise ValueError("Only explicit source labels (1,0), or both unavailable, are supported")
        c_hash, r_hash = text_hash(row["chosen"]), text_hash(row["rejected"])
        if c_hash == r_hash:
            raise ValueError("Identical chosen/rejected serialization is ambiguous")
        source_pair = values.get("pair_id")
        pair_id = source_pair if source_pair is not None else f"sha256:{spec['input_sha256']}:row:{index}"
        if pair_id in seen:
            raise ValueError("Duplicate pair ID")
        seen.add(pair_id)
        c_id, r_id = values.get("chosen_trace_id"), values.get("rejected_trace_id")
        if c_id is not None and c_id == r_id:
            raise ValueError("Chosen/rejected trace IDs must be distinct")
        for side, trace_id, digest, label in [("chosen", c_id, c_hash, chosen_label), ("rejected", r_id, r_hash, rejected_label)]:
            task = values.get(f"{side}_task_id") or values.get("task_id")
            if trace_id is not None:
                if trace_id in trace_map:
                    previous_hash, previous_label, previous_task = trace_map[trace_id]
                    if (previous_hash != digest or (previous_label is not None and label is not None and previous_label != label) or
                            (previous_task is not None and task is not None and previous_task != task)):
                        raise ValueError("Reused trace ID has contradictory text/label/question identity")
                    label = previous_label if label is None else label
                    task = previous_task if task is None else task
                trace_map[trace_id] = (digest, label, task)
            if label is not None:
                if digest in text_labels and text_labels[digest] != label:
                    raise ValueError("Contradictory source labels for identical trace text")
                text_labels[digest] = label
        pair = {"chosen": row["chosen"], "rejected": row["rejected"], "pair_index": index,
                "pair_id": pair_id, "source_pair_id": source_pair,
                "pair_id_kind": "source_pair_id" if source_pair is not None else "file_row_locator",
                "chosen_text_sha256": c_hash, "rejected_text_sha256": r_hash,
                "chosen_label": chosen_label, "rejected_label": rejected_label,
                "label_convention": "source_chosen_1_rejected_0_unverified" if labelled else "chosen_rejected_order_labels_unavailable",
                "metadata_status": "synthetic" if mode == "synthetic" else "declared_unverified",
                **{key: values.get(key) for key in NULLABLE_FIELDS - {"source_template", "source"}},
                "source_template": values.get("template"), "source": values.get("source") or spec["source"]}
        if mode == "h2_compatible":
            needed = ["source_pair_id", "task_id", "chosen_task_id", "rejected_task_id", "chosen_trace_id",
                      "rejected_trace_id", "source", "provenance_group", "same_question_evidence_sha256",
                      "adjudication_evidence_sha256"]
            if any(pair[k] is None for k in needed) or not labelled:
                raise ValueError("Same-question input requires question-group, trace and provenance evidence declarations")
            if not pair["task_id"] == pair["chosen_task_id"] == pair["rejected_task_id"]:
                raise ValueError("Paired endpoints do not declare the same original question")
        result.append(pair)
    return result
