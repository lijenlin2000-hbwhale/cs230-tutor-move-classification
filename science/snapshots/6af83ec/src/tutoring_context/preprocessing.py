"""Build and validate candidate preprocessing artifacts; never freeze or train."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from tutoring_context.canonical import (LABELS, POLICY_VERSION, SCHEMA_VERSION, Record,
                                        digest, eligible_targets, json_bytes, load_source)
from tutoring_context.contexts import sample_donors, select_contexts, turn_lookup
from tutoring_context.splitting import SPLITS, allocate_candidate, assign_groups, attach_candidate
from tutoring_context.validation import require, validate


def read_config(path: Path) -> Record:
    """Reject unsupported scientific policy changes and all requests to freeze."""
    config = json.loads(path.read_text(encoding="utf-8"))
    require(config["schema_version"] == SCHEMA_VERSION and config["policy_version"] == POLICY_VERSION,
            "Unsupported schema/policy version")
    require(config["labels"] == list(LABELS), "Unexpected label inventory/order")
    require(type(config["seed"]) is int, "Seed must be an integer")
    require(config["split"]["status"] == "candidate" and config["split"]["frozen"] is False,
            "This pipeline only generates unfrozen candidates")
    require(config["split"]["algorithm"] == "descending-weight-greedy-relative-squared-error-v1"
            and config["split"]["grouping"] == "qid+normalized-question+exact-conversation+approved-problem-edges-v1",
            "Unsupported split/grouping algorithm")
    require(config["context"] == {
        "e2": "most-recent-nonempty-prior-learner-v1", "missing_text": "",
        "e2r": "uniform-eligible-learner-turn-id-sha256-rejection-v1",
        "donor_pool": "distinct-learner-turn-ids-selected-by-e2-in-split",
        "exclude_normalized_real_context": True, "preserve_missingness": True,
        "history": "all-nonempty-strictly-prior-turns-untruncated-v1"}, "Unsupported context policy")
    return config


def read_pinned_json(path: Path, sha256: str) -> Record:
    """Verify an existing provenance document without rerunning the audit."""
    raw = path.read_bytes()
    require(digest(raw) == sha256, f"Provenance checksum mismatch: {path}")
    return json.loads(raw)


def length_summary(lengths: list[int]) -> Record:
    """Unicode character lengths; nearest-rank percentiles, no tokenization."""
    if not lengths:
        return {"n": 0, "min": None, "p25": None, "median": None, "p75": None,
                "p90": None, "p95": None, "max": None, "mean": None}
    from math import ceil
    values = sorted(lengths)
    result = {"n": len(values), "min": values[0], "max": values[-1],
              "mean": round(sum(values) / len(values), 6)}
    result.update({key: values[max(0, ceil(p * len(values)) - 1)] for key, p in
                   (("p25", .25), ("median", .5), ("p75", .75), ("p90", .9), ("p95", .95))})
    return result


def summarize(dialogues: list[Record], targets: list[Record], exclusions: list[Record],
              contexts: list[Record], donors: list[Record], config: Record) -> Record:
    """Describe candidate coverage and control distributions without performance metrics."""
    turns = turn_lookup(dialogues)
    cmap = {c["example_id"]: c for c in contexts}
    rmap = {r["example_id"]: r for r in donors}
    report: Record = {
        "schema_version": SCHEMA_VERSION, "policy_version": POLICY_VERSION,
        "status": "candidate", "frozen": False, "seed": config["seed"],
        "source_dialogues": len(dialogues),
        "retained_dialogues": sum(not d["quarantined"] for d in dialogues),
        "eligible_targets": len(targets),
        "exclusion_counts": dict(sorted(Counter(e["reason"] for e in exclusions).items())),
        "length_unit": "Unicode code points, no tokenization",
        "length_percentiles": "nearest rank; present-context distributions exclude missing contexts",
        "splits": {}, "scientific_concerns": [],
    }
    for split in SPLITS:
        rows = [t for t in targets if t["assigned_split"] == split]
        ds = [d for d in dialogues if not d["quarantined"] and d["assigned_split"] == split]
        n = len(rows)
        require(n > 0, f"Empty candidate partition: {split}")
        labels = Counter(t["label"] for t in rows)
        available = sum(cmap[t["example_id"]]["context_available"] for t in rows)
        adjacent = sum(cmap[t["example_id"]]["adjacent"] for t in rows)
        lengths = {"E2": [], "E2R": []}
        for t in rows:
            c, r = cmap[t["example_id"]], rmap[t["example_id"]]
            if c["context_available"]:
                lengths["E2"].append(len(turns[c["learner_turn_id"]]["clean_text"]))
                lengths["E2R"].append(len(turns[r["donor_turn_id"]]["clean_text"]))
        fraction = 100 * n / len(targets)
        report["splits"][split] = {
            "targets": n, "target_percentage": round(fraction, 6), "dialogues": len(ds),
            "distinct_problems": len({d["problem_id"] for d in ds}),
            "components": len({d["group_id"] for d in ds}),
            "labels": {label: {"count": labels[label], "percentage": round(100 * labels[label] / n, 6)}
                       for label in LABELS},
            "context_available": available, "context_available_percentage": round(100 * available / n, 6),
            "context_missing": n - available, "context_missing_percentage": round(100 * (n - available) / n, 6),
            "adjacent_context": adjacent, "adjacent_context_percentage": round(100 * adjacent / n, 6),
            "nonadjacent_available_context": available - adjacent,
            "history_available_percentage": round(100 * sum(bool(cmap[t["example_id"]]["history_turn_ids"]) for t in rows) / n, 6),
            "original_split_dialogues": dict(sorted(Counter(d["provenance"]["original_split"] for d in ds).items())),
            "original_split_targets": dict(sorted(Counter(t["provenance"]["original_split"] for t in rows).items())),
            "context_character_lengths_present": {e: length_summary(v) for e, v in lengths.items()},
            "context_character_lengths_all_targets": {e: length_summary(v + [0] * (n - available))
                                                       for e, v in lengths.items()},
            "e2r_unique_donors_used": len({rmap[t["example_id"]]["donor_turn_id"] for t in rows
                                           if cmap[t["example_id"]]["context_available"]}),
        }
        if abs(fraction - 100 * config["split"]["ratios"][split]) > config["split"]["review_ratio_tolerance_percentage_points"]:
            report["scientific_concerns"].append(f"{split}: ratio differs by more than configured review tolerance")
        missing_classes = [label for label in LABELS if labels[label] == 0]
        if missing_classes:
            report["scientific_concerns"].append(f"{split}: missing classes {missing_classes}; do not reroll silently")
    report["scientific_concerns"].extend([
        "Candidate only: final split approval is required; no training is authorized by these artifacts.",
        "New pooled research split, not the official MathDial benchmark.",
        "Existing near-duplicate screen found no candidates but cannot establish semantic independence; teacher/session identities are unavailable.",
        "E2 can use nonadjacent learner turns; missing context is retained in every experiment.",
        "E2R samples learner-turn IDs with reuse and without length matching; inspect the reported length distributions.",
        "E3/E4 views expose full prior history; experiment history and truncation budgets remain unfrozen.",
        "GitHub/Hugging Face license statements remain inconsistent; no data redistribution or relicensing is performed.",
        "Annotation prediction does not establish learning outcomes or preservation of learner cognitive work.",
    ])
    return report


def build(source: Path, config_path: Path, project_root: Path) -> tuple[dict[str, bytes], Record]:
    """Build deterministic artifact bytes entirely in memory, then validate."""
    config = read_config(config_path)
    manifest = read_pinned_json(project_root / config["source_manifest"], config["source_manifest_sha256"])
    audit = read_pinned_json(project_root / config["audit_summary"], config["audit_summary_sha256"])
    require(audit["near_duplicate_screen"]["candidate_pair_count"] == 0,
            "Nonempty audited near-duplicate candidates require an explicit reviewed edge policy")
    dialogues, annotations, issues = load_source(source, manifest, config, audit)
    assign_groups(dialogues, config["split"]["approved_duplicate_problem_pairs"])
    targets, exclusions = eligible_targets(dialogues, annotations, issues)
    assignments = allocate_candidate(targets, config["split"]["ratios"], config["seed"])
    groups = attach_candidate(dialogues, targets, assignments)
    contexts = select_contexts(dialogues, targets)
    donors, pools = sample_donors(dialogues, targets, contexts, config["seed"])
    validate(dialogues, annotations, targets, exclusions, contexts, donors, config)
    summary = summarize(dialogues, targets, exclusions, contexts, donors, config)
    # Grouping metadata is kept out of the canonical cleaned dialogue export.
    cleaned = [{k: v for k, v in d.items() if k not in ("normalized_question", "qid", "quarantined")}
               for d in dialogues if not d["quarantined"]]
    tables = {"dialogues.jsonl": cleaned, "targets.jsonl": targets,
              "annotations.jsonl": sorted(annotations, key=lambda r: r["turn_id"]),
              "groups.jsonl": groups, "exclusions.jsonl": exclusions,
              "contexts.jsonl": contexts, "e2r_donors.jsonl": donors}
    artifacts = {name: b"".join(json_bytes(row) for row in rows) for name, rows in tables.items()}
    artifacts.update({"config.json": json_bytes(config), "summary.json": json_bytes(summary),
                      "e2r_pools.json": json_bytes(pools)})
    split_rows = [{k: t[k] for k in ("example_id", "label", "assigned_split")} for t in targets]
    candidate = {
        "schema_version": SCHEMA_VERSION, "policy_version": POLICY_VERSION,
        "status": "candidate", "frozen": False, "seed": config["seed"],
        "source_revision": config["source_revision"],
        "source_checksums": {e["path"]: e["sha256"] for e in manifest["files"]
                             if e["path"] in ("data/train.jsonl", "data/test.jsonl")},
        "config_sha256": digest(artifacts["config.json"]),
        "eligible_ids_sha256": digest(json_bytes([t["example_id"] for t in targets])),
        "candidate_split_sha256": digest(b"".join(json_bytes(r) for r in split_rows)),
        "frozen_split_sha256": None,
        "artifact_sha256": {name: digest(raw) for name, raw in sorted(artifacts.items())},
    }
    artifacts["candidate_manifest.json"] = json_bytes(candidate)
    return artifacts, summary


def runtime_provenance(project_root: Path, config_path: Path, source: Path,
                       artifacts: dict[str, bytes]) -> Record:
    """Record execution metadata separately from deterministic data artifacts."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=project_root, check=True,
                              capture_output=True, text=True).stdout.strip()
    paths = [config_path, project_root / "scripts/preprocess_mathdial.py",
             project_root / "docs/data_contract.md", project_root / "docs/experiment_spec.md",
             project_root / "docs/preprocessing_candidate_review.md"]
    paths.extend(sorted((project_root / "src/tutoring_context").glob("*.py")))
    paths.extend(sorted((project_root / "tests").glob("test_preprocessing*.py")))
    return {
        "status": "candidate", "frozen": False, "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_revision": git("rev-parse", "HEAD"), "git_status_porcelain": git("status", "--porcelain=v1"),
        "git_diff_sha256": digest(subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=project_root,
                                                  check=True, capture_output=True).stdout),
        "source_path": str(source.resolve()), "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(),
        "installed_distributions": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())),
        "implementation_sha256": {str(p.relative_to(project_root)): digest(p.read_bytes()) for p in paths},
        "candidate_manifest_sha256": digest(artifacts["candidate_manifest.json"]),
        "candidate_manifest": json.loads(artifacts["candidate_manifest.json"]),
        "summary": json.loads(artifacts["summary.json"]),
        "argv": [sys.executable, *sys.argv], "working_directory": str(Path.cwd()),
        "config_path": str(config_path),
    }


def write_artifacts(output: Path, source: Path, artifacts: dict[str, bytes], provenance: Record) -> None:
    """Write validated artifacts atomically per file, manifest last; protect raw data."""
    out, raw = output.resolve(), source.resolve()
    require(out != raw and raw not in out.parents and out not in raw.parents, "Output must be separate from raw source")
    require(not output.exists() or output.is_dir(), "Output path must be a directory")
    names = set(artifacts) | {"runtime_provenance.json"}
    if output.exists():
        require(all(p.name in names and p.is_file() for p in output.iterdir()), "Output contains unrelated files")
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(artifacts, **{"runtime_provenance.json": json_bytes(provenance)})
    order = sorted(set(payload) - {"candidate_manifest.json"}) + ["candidate_manifest.json"]
    for name in order:
        with tempfile.NamedTemporaryFile(dir=output, delete=False) as stream:
            stream.write(payload[name])
            temporary = Path(stream.name)
        temporary.replace(output / name)


def main() -> None:
    """Generate one unfrozen candidate, with no download, audit rerun, or model code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/mathdial-upstream"))
    parser.add_argument("--config", type=Path, default=Path("configs/preprocessing_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/mathdial_v1_candidate"))
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]
    config_path = args.config.resolve()
    artifacts, summary = build(args.source, config_path, project_root)
    provenance = runtime_provenance(project_root, config_path, args.source, artifacts)
    write_artifacts(args.output, args.source, artifacts, provenance)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
