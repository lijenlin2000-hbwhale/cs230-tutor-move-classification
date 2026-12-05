"""Verified access to frozen MathDial data; no candidate fallback or model code."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
import json
from pathlib import Path

from tutoring_context.canonical import LABELS, POLICY_VERSION, SCHEMA_VERSION, Record, digest, json_bytes
from tutoring_context.contexts import experiment_view
from tutoring_context.validation import require

DATA_FILES = ("dialogues.jsonl", "targets.jsonl", "annotations.jsonl", "groups.jsonl",
              "exclusions.jsonl", "contexts.jsonl", "e2r_donors.jsonl", "e2r_pools.json")


def checked_bytes(path: Path, expected: str | None = None) -> bytes:
    """Fail clearly on a missing file or unexpected SHA-256."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ValueError(f"Required dataset artifact unavailable: {path}") from error
    require(expected is None or digest(raw) == expected, f"Dataset checksum mismatch: {path}")
    return raw


def project_path(root: Path, name: str) -> Path:
    """Resolve versioned relative paths without permitting escape from the project."""
    path = (root / name).resolve()
    require(not Path(name).is_absolute() and path.is_relative_to(root.resolve()),
            f"Dataset path must remain inside project: {name}")
    return path


def assignment_bytes(targets: list[Record]) -> bytes:
    """Canonical sorted JSONL of example_id, label, assigned_split; identical to review."""
    rows = [{k: t[k] for k in ("example_id", "label", "assigned_split")} for t in targets]
    ids = [r["example_id"] for r in rows]
    require(all(isinstance(tid, str) and tid for tid in ids) and len(ids) == len(set(ids)),
            "Duplicate or missing frozen target IDs")
    require(all(r["label"] in LABELS and r["assigned_split"] in ("train", "dev", "test") for r in rows),
            "Unexpected frozen label or partition")
    return b"".join(json_bytes(r) for r in sorted(rows, key=lambda r: r["example_id"]))


@dataclass
class FrozenDataset:
    """Validated dataset plus the authoritative manifest, separate from model inputs."""

    manifest: Record
    dialogues: list[Record]
    targets: list[Record]
    contexts: list[Record]
    donors: list[Record]

    def view(self, experiment: str, history_turn_limit: int | None = None) -> Iterator[Record]:
        """Project inputs while preserving the complete frozen target population."""
        return experiment_view(experiment, self.dialogues, self.targets, self.contexts,
                               self.donors, history_turn_limit)


def load_dataset(config_path: Path = Path("configs/dataset_v1.json"), *,
                 project_root: Path | None = None) -> FrozenDataset:
    """Require frozen authority, canonical assignment hash, source and artifact checksums."""
    root = project_root or Path(__file__).resolve().parents[2]
    config = json.loads(checked_bytes(config_path if config_path.is_absolute() else root / config_path))
    require(config.get("frozen") is True and config.get("status") == "frozen", "Dataset config is not frozen")
    manifest = json.loads(checked_bytes(project_path(root, config["manifest"]), config["manifest_sha256"]))
    require(manifest.get("frozen") is True and manifest.get("status") == "frozen", "Manifest is not frozen")
    for key in ("dataset_version", "schema_version", "policy_version", "source_revision", "seed",
                "frozen_split_sha256", "eligible_ids_sha256"):
        require(config[key] == manifest[key], f"Frozen config/manifest mismatch: {key}")
    require(manifest["schema_version"] == SCHEMA_VERSION and manifest["policy_version"] == POLICY_VERSION
            and manifest["labels"] == list(LABELS), "Unsupported frozen schema, policy or labels")
    request = json.loads(checked_bytes(project_path(root, manifest["freeze_request"]), manifest["freeze_request_sha256"]))
    reviewed = json.loads(checked_bytes(project_path(root, request["reviewed_provenance"]), request["reviewed_provenance_sha256"]))
    original = reviewed["candidate_manifest"]
    require(digest(json_bytes(original)) == request["reviewed_candidate_manifest_sha256"]
            == manifest["reviewed_candidate_manifest_sha256"], "Reviewed candidate manifest pin mismatch")
    require(manifest["frozen_split_sha256"] == request["reviewed_split_sha256"] == original["candidate_split_sha256"],
            "Frozen assignments differ from reviewed candidate")
    require(manifest["eligible_ids_sha256"] == request["reviewed_eligible_ids_sha256"] == original["eligible_ids_sha256"],
            "Frozen eligibility differs from reviewed candidate")
    require(manifest["source_revision"] == original["source_revision"] and manifest["seed"] == original["seed"],
            "Frozen source/seed differs from reviewed candidate")
    resolved_config = manifest["preprocessing_config"]
    require(digest(json_bytes(resolved_config)) == original["config_sha256"], "Preprocessing configuration changed")
    require(json.loads(checked_bytes(project_path(root, request["preprocessing_config"]))) == resolved_config,
            "On-disk preprocessing policy differs from freeze")
    source_manifest = json.loads(checked_bytes(project_path(root, resolved_config["source_manifest"]),
                                             resolved_config["source_manifest_sha256"]))
    checked_bytes(project_path(root, resolved_config["audit_summary"]), resolved_config["audit_summary_sha256"])
    require(source_manifest["source_revision"] == manifest["source_revision"], "Source revision mismatch")
    require(manifest["source_checksums"] == original["source_checksums"], "Frozen source checksums changed")
    for name, sha in manifest["source_checksums"].items():
        checked_bytes(project_path(root, "data/raw/mathdial-upstream/" + name), sha)
    raw_assignments = checked_bytes(project_path(root, manifest["assignments"]), manifest["frozen_split_sha256"])
    assignments = [json.loads(line) for line in raw_assignments.splitlines()]
    require(assignment_bytes(assignments) == raw_assignments, "Noncanonical frozen assignment serialization")
    require(digest(json_bytes([r["example_id"] for r in assignments])) == manifest["eligible_ids_sha256"],
            "Frozen eligible-ID hash mismatch")
    require(set(manifest["artifact_sha256"]) == set(DATA_FILES), "Incomplete frozen artifact inventory")
    tables = {}
    for name in DATA_FILES:
        sha = manifest["artifact_sha256"][name]
        require(sha == original["artifact_sha256"][name], f"Artifact differs from review: {name}")
        raw = checked_bytes(project_path(root, config["artifact_directory"] + "/" + name), sha)
        tables[name] = json.loads(raw) if name.endswith(".json") else [json.loads(line) for line in raw.splitlines()]
    require(assignment_bytes(tables["targets.jsonl"]) == raw_assignments, "Dataset targets differ from frozen assignments")
    require(len(assignments) == manifest["counts"]["eligible_targets"] == 18532, "Frozen target count mismatch")
    ds, ts, groups = tables["dialogues.jsonl"], tables["targets.jsonl"], tables["groups.jsonl"]
    require(len(ds) == manifest["counts"]["retained_dialogues"] == 2859, "Frozen dialogue count mismatch")
    require(len({g["group_id"] for g in groups}) == manifest["counts"]["problem_groups"] == 1111,
            "Frozen group count mismatch")
    by_dialogue = {g["dialogue_id"]: g for g in groups}
    for key in ("group_id", "problem_id", "normalized_question_sha256"):
        partitions = defaultdict(set)
        for g in groups:
            if g["assigned_split"] is not None:
                partitions[g[key]].add(g["assigned_split"])
        require(all(len(s) == 1 for s in partitions.values()), f"Frozen split overlap: {key}")
    for t in ts:
        g = by_dialogue[t["dialogue_id"]]
        require(not g["quarantined"] and all(t[k] == g[k] for k in ("group_id", "problem_id", "assigned_split")),
                "Target/group identity mismatch")
    require(dict(Counter(t["assigned_split"] for t in ts)) == manifest["counts"]["split_targets"], "Frozen split count mismatch")
    require(dict(Counter(e["reason"] for e in tables["exclusions.jsonl"])) == manifest["counts"]["exclusions"],
            "Frozen exclusion accounting mismatch")
    return FrozenDataset(manifest, ds, ts, tables["contexts.jsonl"], tables["e2r_donors.jsonl"])


def load_e0_dataset(config_path: Path = Path("configs/e0.json"), *,
                    project_root: Path | None = None) -> FrozenDataset:
    """E0's data entry point; requires the same pinned authority as every experiment."""
    root = project_root or Path(__file__).resolve().parents[2]
    e0 = json.loads(checked_bytes(config_path if config_path.is_absolute() else root / config_path))
    require(e0["split"].get("frozen") is True, "E0 requires a frozen dataset manifest")
    dataset = load_dataset(project_path(root, e0["dataset"]["canonical_config"]), project_root=root)
    binding = json.loads(checked_bytes(project_path(root, e0["dataset"]["canonical_config"])))
    for key in ("manifest", "manifest_sha256", "frozen_split_sha256", "eligible_ids_sha256"):
        require(e0["split"][key] == binding[key], f"E0 frozen dataset binding mismatch: {key}")
    require(e0["dataset"]["revision"] == dataset.manifest["source_revision"], "E0 dataset revision mismatch")
    return dataset
