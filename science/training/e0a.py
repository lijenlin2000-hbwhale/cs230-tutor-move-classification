"""Training-only majority baseline; complete frozen development evaluation only.

Run from the repository root with PYTHONPATH=src .venv/bin/python -B -m
tutoring_context.e0a. Outputs go to a new, ignored runs/<run-id> directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

from tutoring_context.canonical import LABELS, Record, digest, json_bytes
from tutoring_context.dataset import checked_bytes, load_e0_dataset, project_path
from tutoring_context.evaluation import evaluate_dev
from tutoring_context.validation import require


def select_majority(train: list[Record]) -> tuple[str, dict[str, int]]:
    """Count training labels only; break ties by canonical task-label order."""
    require(bool(train), "Empty training population")
    ids: set[str] = set()
    counts = Counter({label: 0 for label in LABELS})
    for row in train:
        require(row.get("assigned_split") == "train", "Majority selection requires train records")
        tid = row.get("example_id")
        require(isinstance(tid, str) and bool(tid.strip()), "Missing/invalid training target ID")
        require(tid not in ids, "Duplicate training target ID")
        ids.add(tid)
        label = row.get("label")
        require(isinstance(label, str) and label in LABELS, "Unknown training label")
        counts[label] += 1
    return max(LABELS, key=lambda label: counts[label]), dict(counts)


def evaluate_e0a(train: list[Record], dev: list[Record], assignments: list[Record],
                 expected_counts: Mapping[str, int]) -> Record:
    """Require complete, unchanged train/dev populations before selecting or scoring.

    assignments must come from the checksum-verified frozen assignment table.
    Test entries are used only for ID/split integrity, never label statistics,
    predictions or evaluation. No text/context features are needed for E0a.
    """
    frozen: dict[str, Record] = {}
    for row in assignments:
        tid = row.get("example_id")
        require(isinstance(tid, str) and bool(tid.strip()), "Missing/invalid frozen target ID")
        require(tid not in frozen, "Duplicate frozen target ID")
        require(row.get("assigned_split") in ("train", "dev", "test"), "Invalid frozen split")
        frozen[tid] = row
    for split, rows in (("train", train), ("dev", dev)):
        expected_ids = {tid for tid, row in frozen.items() if row["assigned_split"] == split}
        require(len(expected_ids) == expected_counts[split], f"Frozen {split} count differs from manifest")
        seen: set[str] = set()
        for row in rows:
            require(row.get("assigned_split") == split, f"Incorrect {split} split assignment")
            tid = row.get("example_id")
            require(isinstance(tid, str) and bool(tid.strip()), f"Missing/invalid {split} target ID")
            require(tid not in seen, f"Duplicate {split} target ID")
            seen.add(tid)
            require(tid in expected_ids, f"Unmatched {split} target ID or changed assignment")
            label = row.get("label")
            require(isinstance(label, str) and label in LABELS, f"Unknown {split} label")
            require(label == frozen[tid]["label"], f"Changed frozen {split} label")
        require(seen == expected_ids, f"Incomplete frozen {split} target-ID population")
    majority, counts = select_majority(train)
    predictions = [{"target_id": row["example_id"], "predicted_label": majority,
                    "assigned_split": "dev"} for row in dev]
    result = evaluate_dev(dev, predictions)
    result.update(experiment="E0a", majority_class=majority, train_class_counts=counts,
                  missing_training_classes=[label for label in LABELS if counts[label] == 0])
    return result


def write_results(output: Path, result: Record, metadata: Record,
                  train_ids: list[str]) -> None:
    """Write a fresh run; never overwrite existing artifacts. No test predictions."""
    payloads = {
        "run.json": json_bytes(metadata),
        "metrics.json": json_bytes(result["metrics"]),
        "dev_predictions.jsonl": b"".join(json_bytes(row) for row in result["predictions"]),
        "train_ids.json": json_bytes(sorted(train_ids)),
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in payloads.items():
        (output / name).write_bytes(raw)


def main() -> None:
    """Run the approved E0a configuration once; fail on integrity/completeness drift."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="e0a-mathdial-v1-seed42-dev")
    args = parser.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id) is not None,
            "run-id must be a simple directory name")
    root = Path(__file__).resolve().parents[2]
    output = project_path(root, f"runs/{args.run_id}")
    require(not output.exists(), "Run directory already exists; refusing overwrite")
    config_raw = checked_bytes(root / "configs/e0.json")
    config = json.loads(config_raw)
    require(config["e0a"] == {"fit_partition": "train", "strategy": "most_frequent",
                              "tie_break": "first_in_task_label_order"}, "Unsupported E0a policy")
    require(config["task"]["labels"] == config["evaluation"]["label_order"] == list(LABELS)
            and config["evaluation"]["zero_division"] == 0
            and config["evaluation"]["primary_metric"] == "macro_f1", "Evaluation policy mismatch")
    dataset = load_e0_dataset(project_root=root)
    require(checked_bytes(root / "configs/e0.json") == config_raw, "E0 configuration changed during load")
    manifest = dataset.manifest
    expected = manifest["counts"]["split_targets"]
    require(expected["train"] == 12971 and expected["dev"] == 2780, "Unexpected mathdial_v1 train/dev counts")
    raw_assignments = checked_bytes(project_path(root, manifest["assignments"]), manifest["frozen_split_sha256"])
    assignments = [json.loads(line) for line in raw_assignments.splitlines()]
    train = [t for t in dataset.targets if t["assigned_split"] == "train"]
    dev = [t for t in dataset.targets if t["assigned_split"] == "dev"]
    result = evaluate_e0a(train, dev, assignments, expected)

    def git(*arguments: str) -> str:
        return subprocess.run(["git", "--no-optional-locks", *arguments], cwd=root,
                              check=True, capture_output=True, text=True).stdout.strip()

    paths = sorted((root / "src/tutoring_context").glob("*.py")) + [root / "tests/test_e0a.py"]
    status = git("status", "--porcelain=v1")
    metadata = {
        "experiment_id": args.run_id, "experiment": "E0a", "evaluated_split": "dev",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "config_sha256": digest(config_raw), "seed": config["seed"],
        "majority_class": result["majority_class"], "train_class_counts": result["train_class_counts"],
        "missing_training_classes": result["missing_training_classes"],
        "train_targets": len(train), "dev_targets": len(dev),
        "dataset": {key: manifest[key] for key in ("dataset_version", "source_revision",
                   "source_checksums", "frozen_split_sha256", "eligible_ids_sha256", "seed")},
        "manifest_sha256": config["split"]["manifest_sha256"],
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
                "dirty": bool(status), "status_porcelain": status,
                "tracked_diff_sha256": digest(subprocess.run(
                    ["git", "--no-optional-locks", "diff", "HEAD", "--binary"], cwd=root,
                    check=True, capture_output=True).stdout)},
        "implementation_sha256": {str(path.relative_to(root)): digest(path.read_bytes()) for path in paths},
        "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                        "distributions": dict(sorted((d.metadata["Name"], d.version)
                                               for d in importlib.metadata.distributions()))},
        "evaluation_schema_version": result["schema_version"],
        "artifacts": {"metrics": "metrics.json", "predictions": "dev_predictions.jsonl",
                      "train_ids": "train_ids.json"},
        "protocol": "Custom problem-disjoint research split; not directly comparable to official-split benchmarks",
        "test_policy": "Research test is sealed; only train labels select the class and dev is evaluated",
    }
    write_results(output, result, metadata, [t["example_id"] for t in train])
    print(json.dumps({"experiment_id": args.run_id, "output": str(output),
                      "majority_class": result["majority_class"],
                      "train_class_counts": result["train_class_counts"], "metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
