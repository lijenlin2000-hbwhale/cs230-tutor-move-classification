"""Frozen tutor-only TF-IDF/LR baseline; train fitting and development scoring only."""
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
import warnings

import joblib
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tutoring_context.canonical import LABELS, TAG, Record, digest
from tutoring_context.dataset import checked_bytes, load_e0_dataset, project_path
from tutoring_context.e0a import write_results as write_e0_artifacts
from tutoring_context.evaluation import evaluate_dev
from tutoring_context.validation import require


def validate_inputs(train: list[Record], dev: list[Record], assignments: list[Record],
                    expected_counts: Mapping[str, int]) -> None:
    """Require exact frozen IDs/splits/labels and the clean tutor-only input allowlist.

    Use checksum-validated assignment records. Test entries supply only structural
    ID/split checks; their labels are never consulted here. No text is reconstructed.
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
        require(len(expected_ids) == expected_counts[split] > 0, f"Frozen {split} count differs from manifest")
        seen: set[str] = set()
        for row in rows:
            require(row.get("assigned_split") == split, f"Incorrect {split} split assignment; test is sealed")
            tid = row.get("example_id")
            require(isinstance(tid, str) and bool(tid.strip()), f"Missing/invalid {split} target ID")
            require(tid not in seen, f"Duplicate {split} target ID")
            seen.add(tid)
            require(tid in expected_ids, f"Unmatched {split} target ID or changed assignment")
            label = row.get("label")
            require(isinstance(label, str) and label in LABELS, f"Unknown {split} label")
            require(label == frozen[tid]["label"], f"Changed frozen {split} label")
            features = row.get("model_input")
            require(isinstance(features, Mapping) and set(features) == {"tutor_text"},
                    "E0b requires only model_input.tutor_text; forbidden feature metadata")
            text = features["tutor_text"]
            require(isinstance(text, str) and bool(text.strip()), "Empty/invalid tutor text")
            require(TAG.search(text) is None, "Pedagogical annotation markup in tutor text")
        require(seen == expected_ids, f"Incomplete frozen {split} target-ID population")


def build_pipeline(config: Record) -> Pipeline:
    """Use configured parameters; retain sklearn defaults and record them at runtime."""
    cfg = config["e0b"]
    require(cfg["vectorizer"] == "TfidfVectorizer" and cfg["classifier"] == "LogisticRegression"
            and cfg["fit_partition"] == "train" and cfg["selection_partition"] == "dev"
            and cfg["hyperparameter_search"] is None, "Unsupported E0b protocol")
    vectorizer_parameters = dict(cfg["vectorizer_parameters"])
    vectorizer_parameters["ngram_range"] = tuple(vectorizer_parameters["ngram_range"])
    return Pipeline([
        ("tfidf", TfidfVectorizer(**vectorizer_parameters)),
        ("classifier", LogisticRegression(**cfg["classifier_parameters"])),
    ])


def fit_evaluate(train: list[Record], dev: list[Record], assignments: list[Record],
                 expected_counts: Mapping[str, int], config: Record) -> tuple[Pipeline, Record, Record]:
    """Fit exactly once on train, predict dev, then call the unchanged shared evaluator.

    Sorting makes row order deterministic. Gold dev labels are used only for
    integrity checks and final evaluation. sklearn.predict returns class strings;
    no numeric class-index assumptions or probability serialization are made.
    """
    validate_inputs(train, dev, assignments, expected_counts)
    train = sorted(train, key=lambda r: r["example_id"])
    dev = sorted(dev, key=lambda r: r["example_id"])
    train_counts = Counter(row["label"] for row in train)
    require(len(train_counts) >= 2, "Logistic Regression requires at least two training classes")
    model = build_pipeline(config)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit([row["model_input"]["tutor_text"] for row in train], [row["label"] for row in train])
        predicted = model.predict([row["model_input"]["tutor_text"] for row in dev])
    require(len(predicted) == len(dev), "Incomplete development predictions")
    predictions = [{"target_id": row["example_id"], "predicted_label": str(label), "assigned_split": "dev"}
                   for row, label in zip(dev, predicted)]
    result = evaluate_dev(dev, predictions)
    vectorizer, classifier = model.named_steps["tfidf"], model.named_steps["classifier"]
    resolved_vectorizer = vectorizer.get_params(deep=False)
    dtype = resolved_vectorizer["dtype"]
    resolved_vectorizer["dtype"] = f"{dtype.__module__}.{dtype.__name__}"
    recorded_warnings = [{"category": w.category.__name__, "message": str(w.message)} for w in caught]
    convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    details = {
        "fit_partition": "train", "evaluated_partition": "dev", "fit_calls": 1,
        "train_targets": len(train), "dev_targets": len(dev),
        "train_class_counts": {label: train_counts[label] for label in LABELS},
        "missing_training_classes": [label for label in LABELS if train_counts[label] == 0],
        "vocabulary_size": len(vectorizer.vocabulary_), "n_iter": classifier.n_iter_.tolist(),
        "sklearn_class_order": classifier.classes_.tolist(), "canonical_label_order": list(LABELS),
        "convergence_status": "convergence_warning" if convergence_warnings else "no_convergence_warning",
        "convergence_warnings": convergence_warnings, "warnings": recorded_warnings,
        "resolved_parameters": {"tfidf": resolved_vectorizer, "classifier": classifier.get_params(deep=False)},
        "probabilities_saved": False,
    }
    return model, result, details


def write_results(output: Path, model: Pipeline, result: Record,
                  metadata: Record, train_ids: list[str]) -> None:
    """Reuse E0 JSON output conventions; joblib models must only be loaded if trusted."""
    write_e0_artifacts(output, result, metadata, train_ids)
    joblib.dump(model, output / "model.joblib")


def main() -> None:
    """Execute one frozen E0b run; refuse to overwrite any existing run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="e0b-mathdial-v1-seed42-dev")
    args = parser.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.run_id) is not None, "Invalid run-id")
    root = Path(__file__).resolve().parents[2]
    output = project_path(root, f"runs/{args.run_id}")
    require(not output.exists(), "Run directory already exists; refusing overwrite")
    config_raw = checked_bytes(root / "configs/e0.json")
    config = json.loads(config_raw)
    require(config["task"]["labels"] == config["evaluation"]["label_order"] == list(LABELS)
            and config["evaluation"]["zero_division"] == 0
            and config["evaluation"]["primary_metric"] == "macro_f1", "Evaluation policy mismatch")
    require(config["input"]["e0b"] == "target_tutor_utterance_only"
            and config["input"]["remove_annotation_markup"] is True
            and config["input"]["allow_future_turns"] is False
            and config["input"]["allow_label_metadata"] is False, "Input policy mismatch")
    dataset = load_e0_dataset(project_root=root)
    require(checked_bytes(root / "configs/e0.json") == config_raw, "E0 configuration changed during load")
    manifest = dataset.manifest
    expected = manifest["counts"]["split_targets"]
    require(expected["train"] == 12971 and expected["dev"] == 2780, "Unexpected mathdial_v1 train/dev counts")
    require(config["seed"] == manifest["seed"] == config["e0b"]["classifier_parameters"]["random_state"],
            "Seed mismatch")
    raw_assignments = checked_bytes(project_path(root, manifest["assignments"]), manifest["frozen_split_sha256"])
    assignments = [json.loads(line) for line in raw_assignments.splitlines()]
    train, dev = [], []
    for row in dataset.view("E0b"):
        if row["assigned_split"] == "train":
            train.append(row)
        elif row["assigned_split"] == "dev":
            dev.append(row)
    model, result, details = fit_evaluate(train, dev, assignments, expected, config)

    def git(*arguments: str) -> str:
        return subprocess.run(["git", "--no-optional-locks", *arguments], cwd=root,
                              check=True, capture_output=True, text=True).stdout.strip()

    status = git("status", "--porcelain=v1")
    paths = sorted((root / "src/tutoring_context").glob("*.py")) + [root / "tests/test_e0b.py"]
    metadata = {
        "experiment_id": args.run_id, "experiment": "E0b", "evaluated_split": "dev",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "config_sha256": digest(config_raw), "seed": config["seed"],
        "fit_details": details,
        "dataset": {key: manifest[key] for key in ("dataset_version", "source_revision", "source_checksums",
                   "frozen_split_sha256", "eligible_ids_sha256", "seed")},
        "manifest_sha256": config["split"]["manifest_sha256"],
        "git": {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
                "dirty": bool(status), "status_porcelain": status,
                "tracked_diff_sha256": digest(subprocess.run(
                    ["git", "--no-optional-locks", "diff", "HEAD", "--binary"], cwd=root,
                    check=True, capture_output=True).stdout)},
        "implementation_sha256": {str(p.relative_to(root)): digest(p.read_bytes()) for p in paths},
        "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                        "distributions": dict(sorted((d.metadata["Name"], d.version)
                                               for d in importlib.metadata.distributions()))},
        "evaluation_schema_version": result["schema_version"],
        "artifacts": {"metrics": "metrics.json", "predictions": "dev_predictions.jsonl",
                      "model": "model.joblib", "train_ids": "train_ids.json"},
        "model_loading_note": "Load joblib models only from trusted sources and with compatible sklearn versions",
        "protocol": "Custom problem-disjoint research split; not directly comparable to official-split benchmarks",
        "test_policy": "Research test is sealed; train-only pipeline fit and development-only prediction/evaluation",
    }
    write_results(output, model, result, metadata, [row["example_id"] for row in train])
    print(json.dumps({"experiment_id": args.run_id, "output": str(output),
                      "fit_details": details, "metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
