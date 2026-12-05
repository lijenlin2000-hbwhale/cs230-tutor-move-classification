"""Stable connected components and label-independent candidate split allocation."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction

from tutoring_context.canonical import Record, digest, json_bytes

SPLITS = ("train", "dev", "test")


def assign_groups(dialogues: list[Record], approved_pairs: list[list[int]]) -> None:
    """Join source dialogues before exclusions; component IDs hash sorted membership."""
    parent = {d["dialogue_id"]: d["dialogue_id"] for d in dialogues}
    if len(parent) != len(dialogues):
        raise ValueError("Duplicate dialogue IDs")

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def join(a: str, b: str) -> None:
        a, b = sorted((find(a), find(b)))
        parent[b] = a

    keys: dict[tuple[str, str], str] = {}
    for d in sorted(dialogues, key=lambda r: r["dialogue_id"]):
        for key in (("qid", str(d["qid"])), ("question", d["normalized_question"]),
                    ("conversation", d["provenance"]["conversation_sha256"])):
            if key in keys:
                join(keys[key], d["dialogue_id"])
            else:
                keys[key] = d["dialogue_id"]
    for pair in approved_pairs:
        if len(pair) != 2 or any(type(qid) is not int for qid in pair):
            raise ValueError("Duplicate relation must be a pair of integer qids")
        try:
            join(keys[("qid", str(pair[0]))], keys[("qid", str(pair[1]))])
        except KeyError as error:
            raise ValueError("Approved duplicate edge references unknown problem") from error
    members = defaultdict(list)
    for did in sorted(parent):
        members[find(did)].append(did)
    ids = {root: "mathdial:group:" + digest(json_bytes(ids)) for root, ids in members.items()}
    for d in dialogues:
        d["group_id"] = ids[find(d["dialogue_id"])]


def allocate_candidate(targets: list[Record], ratios: dict[str, float], seed: int) -> dict[str, str]:
    """Greedily minimize sum((count-target)^2/target); exact rational arithmetic."""
    if set(ratios) != set(SPLITS):
        raise ValueError("Expected train/dev/test ratios")
    fractions = {s: Fraction(str(ratios[s])) for s in SPLITS}
    if any(r <= 0 for r in fractions.values()) or sum(fractions.values()) != 1:
        raise ValueError("Ratios must be positive and sum to one")
    weights = Counter(t["group_id"] for t in targets)
    if not weights:
        raise ValueError("No eligible targets")
    desired = {s: fractions[s] * len(targets) for s in SPLITS}
    counts = Counter({s: 0 for s in SPLITS})
    assignments = {}
    ordered = sorted(weights, key=lambda g: (-weights[g], digest(json_bytes([seed, "order", g])), g))
    for group in ordered:
        def score(split: str) -> tuple[Fraction, str, str]:
            error = sum((counts[s] + (weights[group] if s == split else 0) - desired[s]) ** 2
                        / desired[s] for s in SPLITS)
            return error, digest(json_bytes([seed, "split-tie", group, split])), split
        chosen = min(SPLITS, key=score)
        assignments[group] = chosen
        counts[chosen] += weights[group]
    return assignments


def attach_candidate(dialogues: list[Record], targets: list[Record],
                     assignments: dict[str, str]) -> list[Record]:
    """Attach candidate assignments; ledger retains excluded source dialogues too."""
    groups = []
    for d in sorted(dialogues, key=lambda r: r["dialogue_id"]):
        split = assignments.get(d["group_id"])
        d["assigned_split"] = split
        groups.append({"dialogue_id": d["dialogue_id"], "problem_id": d["problem_id"],
                       "normalized_question_sha256": digest(d["normalized_question"].encode("utf-8")),
                       "group_id": d["group_id"], "assigned_split": split,
                       "quarantined": d["quarantined"], "split_status": "candidate",
                       "provenance": d["provenance"]})
    for t in targets:
        t["assigned_split"] = assignments[t["group_id"]]
    return groups
