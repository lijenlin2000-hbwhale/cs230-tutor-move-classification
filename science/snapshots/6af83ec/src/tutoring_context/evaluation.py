"""Development-only four-class evaluation; no data loading, fitting, or file writes."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import isclose, isfinite
from numbers import Real
from types import MappingProxyType
from typing import Any, NotRequired, TypedDict

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from tutoring_context.canonical import LABELS, Record

LABEL_TO_ID: Mapping[str, int] = MappingProxyType({label: i for i, label in enumerate(LABELS)})
ID_TO_LABEL: Mapping[int, str] = MappingProxyType(dict(enumerate(LABELS)))


class PredictionRecord(TypedDict):
    """JSON-ready output; score vectors follow LABELS, never tokenizer/model order."""

    target_id: str
    gold_label: str
    predicted_label: str
    assigned_split: str
    logits: NotRequired[list[float]]
    probabilities: NotRequired[list[float]]


def _target_id(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {key}")
    return value


def _label(row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or value not in LABEL_TO_ID:
        raise ValueError(f"Missing or unknown {key}; expected one of {LABELS}")
    return value


def _scores(value: Any, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != len(LABELS):
        raise ValueError(f"{name} must contain four finite numbers in label order")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in value):
        raise ValueError(f"{name} must contain four finite numbers in label order")
    scores = [float(v) for v in value]
    if name == "probabilities" and (any(v < 0 or v > 1 for v in scores)
                                    or not isclose(sum(scores), 1.0, rel_tol=0, abs_tol=1e-6)):
        raise ValueError("probabilities must be in [0, 1] and sum to one")
    return scores


def evaluate_dev(gold: Iterable[Mapping[str, Any]],
                 predictions: Iterable[Mapping[str, Any]]) -> Record:
    """Align explicit IDs and return deterministic JSON-ready metrics/predictions.

    Gold records use the existing dataset-view fields ``example_id``, ``label``,
    and ``assigned_split``. Other gold fields (including model_input) are ignored.
    Prediction inputs require ``target_id`` and ``predicted_label``; optional
    fields are ``assigned_split``, ``logits`` and ``probabilities``. Labels are
    strings; callers must explicitly decode neural class IDs via ID_TO_LABEL.

    Pass record iterables, not positional label arrays or pre-collapsed dicts:
    duplicates must remain visible for validation. IDs are matched exactly and
    output rows sorted by ID. Every gold record and any supplied prediction split
    must be dev. There is deliberately no test override or final-evaluation path.
    Callers must obtain gold/assignments from the validated frozen loader; this
    architecture-independent function cannot authenticate caller-supplied splits
    or infer whether the caller omitted targets from the intended dev population.

    Output schema ``tutor-move-evaluation-v1`` contains ``metrics`` and
    ``predictions``. Metrics include the fixed label order, zero_division=0,
    sample count, accuracy, four-label macro-F1, per-class precision/recall/F1/
    support, and an unnormalized 4x4 confusion matrix: rows are gold labels,
    columns are predicted labels. Optional scores are validated and serialized
    but never used to derive or alter predicted labels or classification metrics.
    """
    gold_by_id: dict[str, str] = {}
    for row in gold:
        if not isinstance(row, Mapping):
            raise ValueError("Gold records must be mappings")
        if row.get("assigned_split") != "dev":
            raise ValueError("Development evaluation requires assigned_split='dev'; test is sealed")
        tid = _target_id(row, "example_id")
        if tid in gold_by_id:
            raise ValueError("Duplicate gold target ID")
        gold_by_id[tid] = _label(row, "label")
    if not gold_by_id:
        raise ValueError("Cannot evaluate an empty development population")

    predicted_by_id: dict[str, PredictionRecord] = {}
    for row in predictions:
        if not isinstance(row, Mapping):
            raise ValueError("Prediction records must be mappings")
        if set(row) - {"target_id", "predicted_label", "assigned_split", "logits", "probabilities"}:
            raise ValueError("Unexpected prediction fields")
        if "assigned_split" in row and row["assigned_split"] != "dev":
            raise ValueError("Development predictions require assigned_split='dev'; test is sealed")
        tid = _target_id(row, "target_id")
        if tid in predicted_by_id:
            raise ValueError("Duplicate prediction target ID")
        record: PredictionRecord = {
            "target_id": tid, "gold_label": gold_by_id.get(tid, ""),
            "predicted_label": _label(row, "predicted_label"), "assigned_split": "dev",
        }
        if "logits" in row:
            record["logits"] = _scores(row["logits"], "logits")
        if "probabilities" in row:
            record["probabilities"] = _scores(row["probabilities"], "probabilities")
        predicted_by_id[tid] = record
    missing = gold_by_id.keys() - predicted_by_id.keys()
    extra = predicted_by_id.keys() - gold_by_id.keys()
    if missing or extra:
        raise ValueError(f"Target ID mismatch: {len(missing)} missing predictions, {len(extra)} unmatched predictions")

    records = [predicted_by_id[tid] for tid in sorted(gold_by_id)]
    y_true = [r["gold_label"] for r in records]
    y_pred = [r["predicted_label"] for r in records]
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    metrics = {
        "assigned_split": "dev", "label_order": list(LABELS), "zero_division": 0,
        "n_targets": len(records), "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1.mean()),
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                              "f1": float(f1[i]), "support": int(support[i])}
                      for i, label in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "confusion_matrix_rows": "gold_label", "confusion_matrix_columns": "predicted_label",
    }
    return {"schema_version": "tutor-move-evaluation-v1", "metrics": metrics, "predictions": records}
