"""Fail-closed canonical corpus, population, context, and candidate split checks."""
from __future__ import annotations

from collections import Counter, defaultdict

from tutoring_context.canonical import LABELS, TAG, Record, digest, normalize
from tutoring_context.contexts import EXPERIMENTS, experiment_view, turn_lookup
from tutoring_context.splitting import SPLITS


def require(condition: bool, message: str) -> None:
    """Raise a clear contract failure, including under optimized Python."""
    if not condition:
        raise ValueError(message)


def validate(dialogues: list[Record], annotations: list[Record], targets: list[Record],
             exclusions: list[Record], contexts: list[Record], donors: list[Record],
             config: Record) -> None:
    """Check scientific invariants before any generated files are written."""
    expected = config["expected"]
    counts = Counter(e["reason"] for e in exclusions)
    actual = {"source_dialogues": len(dialogues), "teacher_turns": len(annotations),
              "empty_clean_text": counts["empty_clean_text"], "empty_teacher": counts["empty_teacher"],
              "quarantined_dialogues": sum(d["quarantined"] for d in dialogues),
              "quarantined_targets": counts["quarantined_dialogue_target"], "eligible_targets": len(targets)}
    require(actual == expected, f"Accounting differs from approved audit: {actual} != {expected}")
    require(len(annotations) == len(targets) + sum(counts[r] for r in
            ("empty_clean_text", "empty_teacher", "quarantined_dialogue_target")), "Incomplete teacher accounting")
    by_dialogue = {d["dialogue_id"]: d for d in dialogues}
    turns = turn_lookup(dialogues)
    ids = [t["example_id"] for t in targets]
    require(len(by_dialogue) == len(dialogues), "Duplicate dialogue IDs")
    require(len(ids) == len(set(ids)), "Duplicate example IDs")
    require(len(turns) == sum(len(d["turns"]) for d in dialogues if not d["quarantined"]), "Duplicate turn IDs")
    annotation_ids = [a["turn_id"] for a in annotations]
    excluded_ids = [e["turn_id"] for e in exclusions if e["unit"] == "tutor_target"]
    require(len(annotation_ids) == len(set(annotation_ids)), "Duplicate annotations")
    require(len(excluded_ids) == len(set(excluded_ids)), "Duplicate target exclusions")
    require(not set(ids) & set(excluded_ids) and set(ids) | set(excluded_ids) == set(annotation_ids),
            "Teacher identity accounting mismatch")
    labels = {a["turn_id"]: a["label"] for a in annotations}
    for t in targets:
        d = by_dialogue[t["dialogue_id"]]
        require(not d["quarantined"] and t["turn_id"] in turns, "Target from excluded dialogue")
        turn = turns[t["turn_id"]]
        require(turn["role"] == "teacher" and bool(turn["clean_text"]), "Target must be nonempty teacher")
        require(t["example_id"] == t["turn_id"] and t["turn_index"] == turn["turn_index"], "Target position mismatch")
        require(t["label"] in LABELS and t["label"] == labels[t["turn_id"]], "Target label changed")
        require(t["assigned_split"] == d["assigned_split"] in SPLITS, "Dialogue split mismatch")
        require(t["group_id"] == d["group_id"] and t["problem_id"] == d["problem_id"], "Target metadata mismatch")
    for key in ("group_id", "problem_id", "normalized_question"):
        assignments = defaultdict(set)
        for d in dialogues:
            if d["assigned_split"] is not None:
                assignments[d[key]].add(d["assigned_split"])
        require(all(len(s) == 1 for s in assignments.values()), f"Split overlap: {key}")
    for d in dialogues:
        positions = [t["turn_index"] for t in d["turns"]]
        require(positions == sorted(set(positions)), "Nonchronological or repeated original positions")
        if not d["quarantined"]:
            require(positions == list(range(len(positions))), "Original positions lost")
        for turn in d["turns"]:
            require(set(turn) == {"turn_id", "turn_index", "role", "clean_text", "content_available"},
                    "Privileged field in canonical turn")
            require(turn["role"] in ("teacher", "learner") and not TAG.search(turn["clean_text"]),
                    "Annotation leakage or unknown role")
    cmap, rmap = {c["example_id"]: c for c in contexts}, {r["example_id"]: r for r in donors}
    require(len(cmap) == len(contexts) == len(targets) and set(cmap) == set(ids), "Context coverage mismatch")
    require(len(rmap) == len(donors) == len(targets) and set(rmap) == set(ids), "Donor coverage mismatch")
    pool_ids = {c["learner_turn_id"] for c in contexts if c["context_available"]}
    for t in targets:
        c, r = cmap[t["example_id"]], rmap[t["example_id"]]
        prior = [turn for turn in by_dialogue[t["dialogue_id"]]["turns"]
                 if turn["turn_index"] < t["turn_index"] and turn["clean_text"]]
        require(c["history_turn_ids"] == [turn["turn_id"] for turn in prior], "History includes future/missing/reordered turns")
        learners = [turn for turn in prior if turn["role"] == "learner"]
        learner = learners[-1] if learners else None
        require(c["learner_turn_id"] == (learner["turn_id"] if learner else None), "Wrong preceding learner")
        gap = t["turn_index"] - learner["turn_index"] - 1 if learner else None
        require(c["learner_turn_index"] == (learner["turn_index"] if learner else None)
                and c["intervening_turns"] == gap and c["adjacent"] == (gap == 0 if learner else False),
                "Invalid learner distance metadata")
        require(c["context_available"] == r["context_available"] == bool(learner), "Missingness mismatch")
        require(r["seed"] == config["seed"] and r["assigned_split"] == t["assigned_split"], "Donor seed/split mismatch")
        if learner:
            require(r["donor_turn_id"] in pool_ids, "Donor outside selected-learner pool")
            donor = turns[r["donor_turn_id"]]
            require(donor["role"] == "learner" and bool(donor["clean_text"]), "Invalid donor turn")
            require(donor["assigned_split"] == t["assigned_split"], "Cross-split donor")
            require(donor["dialogue_id"] != t["dialogue_id"] and donor["group_id"] != t["group_id"], "Related donor")
            require(normalize(donor["clean_text"]) != normalize(learner["clean_text"]), "Duplicate true context donor")
            require(r["donor_dialogue_id"] == donor["dialogue_id"] and r["donor_group_id"] == donor["group_id"],
                    "Donor metadata mismatch")
            require(r["donor_text_sha256"] == digest(donor["clean_text"].encode("utf-8"))
                    and r["real_context_sha256"] == digest(learner["clean_text"].encode("utf-8")), "Context hash mismatch")
        else:
            require(r["donor_turn_id"] is None and r["donor_text_sha256"] is None, "Random context fabricated for missing real context")
    reference = [(t["example_id"], t["label"], t["assigned_split"]) for t in sorted(targets, key=lambda r: r["example_id"])]
    for experiment in EXPERIMENTS:
        rows = experiment_view(experiment, dialogues, targets, contexts, donors)
        require([(r["example_id"], r["label"], r["assigned_split"]) for r in rows] == reference,
                f"{experiment}: population drift")
