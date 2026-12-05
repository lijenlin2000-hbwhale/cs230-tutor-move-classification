"""Canonical parsing of the pinned MathDial source; no import-time I/O."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

LABELS = ("focus", "probing", "telling", "generic")
SCHEMA_VERSION = "mathdial-canonical-v1"
POLICY_VERSION = "mathdial-preprocessing-v1"
TAG = re.compile(r"\((focus|probing|telling|generic)\)")
SPEAKER = re.compile(r"^\s*(Teacher|Student|[A-Za-z]+):\s*(.*)$", re.S)
KEYS = {"qid", "scenario", "question", "ground_truth", "student_incorrect_solution",
        "student_profile", "teacher_described_confusion", "self-correctness",
        "self-typical-confusion", "self-typical-interactions", "conversation"}
Record = dict[str, Any]


def digest(data: bytes) -> str:
    """Return SHA-256 of exact bytes."""
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    """Canonical JSON encoding used for IDs, hashes, and JSONL records."""
    return (json.dumps(value, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def normalize(text: str) -> str:
    """NFKC/casefold/whitespace normalization, preserving numbers and punctuation."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parse_teacher(body: str) -> tuple[str | None, str, str | None]:
    """Remove exactly one known prefix; preserve empty-turn labels for accounting."""
    body = body.strip()
    if not body:
        return None, "", "empty_teacher"
    tags = TAG.findall(body)
    if len(tags) != 1 or TAG.match(body) is None:
        raise ValueError("Unknown, missing, multiple, or misplaced teacher annotation")
    match = TAG.match(body)
    assert match is not None
    clean = body[match.end():].strip()
    return tags[0], clean, None if clean else "empty_clean_text"


def parse_record(row: Record, original_split: str, source_line: int,
                 revision: str, source_sha256: str,
                 malformed_indices: tuple[int, ...] = ()) -> tuple[Record, list[Record], list[Record]]:
    """Parse all original positions, permitting only explicitly quarantined anomalies."""
    if original_split not in ("train", "test") or type(source_line) is not int or source_line < 1:
        raise ValueError("Invalid original source location")
    if set(row) != KEYS:
        raise ValueError(f"{original_split}:{source_line}: unexpected source fields")
    if type(row["qid"]) is not int or type(row["scenario"]) is not int:
        raise ValueError("Missing/invalid qid or scenario")
    for key in ("question", "conversation", "student_profile", "ground_truth",
                "student_incorrect_solution"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise ValueError(f"Missing/invalid {key}")
    did = f"mathdial@{revision}:{original_split}:{source_line:06d}"
    dialogue = {
        "schema_version": SCHEMA_VERSION, "dialogue_id": did,
        "problem_id": f"mathdial:qid:{row['qid']}", "qid": row["qid"],
        "normalized_question": normalize(row["question"]), "turns": [],
        "quarantined": bool(malformed_indices),
        "provenance": {
            "source_revision": revision, "source_path": f"data/{original_split}.jsonl",
            "source_sha256": source_sha256, "original_split": original_split,
            "source_line": source_line,
            "conversation_sha256": digest(row["conversation"].encode("utf-8")),
            "parser_version": POLICY_VERSION,
        },
    }
    learner_name = row["student_profile"].split()[0]
    annotations, issues, seen_malformed = [], [], []
    for index, segment in enumerate(row["conversation"].split("|EOM|")):
        tid = f"{did}:t{index:04d}"
        location = {"dialogue_id": did, "turn_id": tid, "turn_index": index,
                    "original_split": original_split, "source_line": source_line,
                    "policy_version": POLICY_VERSION}
        match = SPEAKER.fullmatch(segment)
        if match is None or match[1] not in ("Teacher", "Student", learner_name):
            if index not in malformed_indices:
                raise ValueError(f"{tid}: unapproved malformed/unknown speaker")
            seen_malformed.append(index)
            issues.append(dict(location, unit="segment", reason="malformed_or_unknown_speaker"))
            continue
        speaker, body = match.groups()
        role = "teacher" if speaker == "Teacher" else "learner"
        if role == "teacher":
            try:
                label, clean, issue = parse_teacher(body)
            except ValueError as error:
                raise ValueError(f"{tid}: {error}") from error
            annotations.append(dict(location, label=label, issue=issue))
            if issue:
                issues.append(dict(location, unit="tutor_target", reason=issue))
        else:
            clean = body.strip()
            if not clean or TAG.search(clean):
                raise ValueError(f"{tid}: empty learner or annotation in learner text")
        dialogue["turns"].append({"turn_id": tid, "turn_index": index, "role": role,
                                   "clean_text": clean, "content_available": bool(clean)})
    if sorted(seen_malformed) != sorted(malformed_indices):
        raise ValueError(f"{did}: expected malformed segment missing")
    return dialogue, annotations, issues


def load_source(source: Path, manifest: Record, config: Record,
                audit_summary: Record) -> tuple[list[Record], list[Record], list[Record]]:
    """Read only pinned JSONLs, verify checksums and match previously audited anomalies."""
    if manifest["source_revision"] != config["source_revision"]:
        raise ValueError("Source revision differs from approved configuration")
    if audit_summary["source_revision"] != config["source_revision"]:
        raise ValueError("Audit/source revision mismatch")
    files = {entry["path"]: entry for entry in manifest["files"]}
    quarantine = {(r["original_split"], r["source_line"]): tuple(r["malformed_indices"])
                  for r in config["quarantine"]}
    dialogues, annotations, issues = [], [], []
    for split in ("train", "test"):
        raw = (source / "data" / f"{split}.jsonl").read_bytes()
        entry = files[f"data/{split}.jsonl"]
        if digest(raw) != entry["sha256"] or len(raw) != entry["bytes"]:
            raise ValueError(f"{split}: raw source checksum/size mismatch")
        for line, text in enumerate(raw.decode("utf-8").splitlines(), 1):
            if not text.strip():
                raise ValueError(f"{split}:{line}: empty JSONL row")
            dialogue, turns, errors = parse_record(
                json.loads(text), split, line, config["source_revision"], entry["sha256"],
                quarantine.get((split, line), ()))
            dialogues.append(dialogue)
            annotations.extend(turns)
            issues.extend(errors)
    expected = {(a["dialogue_id"].split(":")[1], int(a["dialogue_id"].split(":")[2]),
                 a["turn_index"], a["issue"]) for a in audit_summary["anomalies"]}
    observed = {(a["original_split"], a["source_line"], a["turn_index"], a["reason"])
                for a in issues}
    if expected != observed:
        raise ValueError("Parsed anomaly locations differ from approved audit summary")
    return sorted(dialogues, key=lambda d: d["dialogue_id"]), annotations, issues


def eligible_targets(dialogues: list[Record], annotations: list[Record],
                     issues: list[Record]) -> tuple[list[Record], list[Record]]:
    """Derive the shared target population and complete exclusion ledger."""
    by_id = {d["dialogue_id"]: d for d in dialogues}
    targets, exclusions = [], list(issues)
    for dialogue in dialogues:
        if dialogue["quarantined"]:
            exclusions.append({"unit": "dialogue", "dialogue_id": dialogue["dialogue_id"],
                               "reason": "quarantined_malformed_dialogue",
                               "policy_version": POLICY_VERSION})
    for annotation in annotations:
        dialogue = by_id[annotation["dialogue_id"]]
        if annotation["issue"]:
            continue
        if dialogue["quarantined"]:
            exclusions.append(dict(annotation, unit="tutor_target",
                                   reason="quarantined_dialogue_target"))
            continue
        index = annotation["turn_index"]
        targets.append({"schema_version": SCHEMA_VERSION,
                        "example_id": annotation["turn_id"], "turn_id": annotation["turn_id"],
                        "turn_index": index, "dialogue_id": dialogue["dialogue_id"],
                        "problem_id": dialogue["problem_id"], "group_id": dialogue["group_id"],
                        "label": annotation["label"], "provenance": dialogue["provenance"]})
    exclusions.sort(key=lambda e: (e["dialogue_id"], e.get("turn_index", -1), e["reason"]))
    return sorted(targets, key=lambda t: t["example_id"]), exclusions
