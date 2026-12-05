"""Chronological context references, reproducible donor sampling, and input views."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator

from tutoring_context.canonical import Record, digest, json_bytes, normalize

EXPERIMENTS = ("E0a", "E0b", "E1", "E2", "E2R", "E3", "E4")


def select_contexts(dialogues: list[Record], targets: list[Record]) -> list[Record]:
    """Select latest prior nonempty learner and all prior nonempty clean turns."""
    requested = {t["turn_id"] for t in targets}
    contexts = {}
    for d in dialogues:
        if d.get("quarantined", False):
            continue
        history, learner = [], None
        for turn in d["turns"]:
            if turn["turn_id"] in requested:
                gap = turn["turn_index"] - learner["turn_index"] - 1 if learner else None
                contexts[turn["turn_id"]] = {
                    "example_id": turn["turn_id"],
                    "learner_turn_id": learner["turn_id"] if learner else None,
                    "learner_turn_index": learner["turn_index"] if learner else None,
                    "context_available": learner is not None,
                    "missing_reason": None if learner else "no_prior_nonempty_learner",
                    "adjacent": gap == 0 if learner else False,
                    "intervening_turns": gap,
                    "history_turn_ids": list(history),
                }
            if turn["clean_text"]:
                history.append(turn["turn_id"])
                if turn["role"] == "learner":
                    learner = turn
    if set(contexts) != requested:
        raise ValueError("Context manifest does not cover target IDs exactly")
    return [contexts[t["example_id"]] for t in sorted(targets, key=lambda r: r["example_id"])]


def turn_lookup(dialogues: list[Record]) -> dict[str, Record]:
    """Index clean turns with donor audit metadata; never pass this map as features."""
    return {turn["turn_id"]: dict(turn, dialogue_id=d["dialogue_id"], group_id=d["group_id"],
                                  assigned_split=d["assigned_split"])
            for d in dialogues if not d.get("quarantined", False) for turn in d["turns"]}


def uniform_index(size: int, seed: int, example_id: str, pool_hash: str) -> int:
    """Unbiased integer via SHA-256 rejection; independent of Python RNG/hash state."""
    if size <= 0:
        raise ValueError(f"{example_id}: no valid E2R donor; policy review required")
    limit = 2 ** 256 - (2 ** 256 % size)
    counter = 0
    while True:
        value = int(digest(json_bytes([seed, "e2r-v1", example_id, pool_hash, counter])), 16)
        if value < limit:
            return value % size
        counter += 1


def allowed_index(rank: int, pool_size: int, excluded: list[int]) -> int:
    """Map an allowed rank to sorted pool position without materializing each pool."""
    if rank < 0 or rank >= pool_size - len(excluded):
        raise ValueError("Donor rank outside allowed pool")
    lo, hi = 0, pool_size - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if mid + 1 - bisect_right(excluded, mid) >= rank + 1:
            hi = mid
        else:
            lo = mid + 1
    return lo


def sample_donors(dialogues: list[Record], targets: list[Record], contexts: list[Record],
                  seed: int) -> tuple[list[Record], Record]:
    """Sample uniform eligible learner-turn IDs, preserving missing-context cases."""
    turns = turn_lookup(dialogues)
    by_target = {t["example_id"]: t for t in targets}
    pools: dict[str, set[str]] = defaultdict(set)
    for c in contexts:
        if c["context_available"]:
            pools[by_target[c["example_id"]]["assigned_split"]].add(c["learner_turn_id"])
    sorted_pools = {s: sorted(ids) for s, ids in pools.items()}
    pool_hashes = {s: digest(json_bytes(ids)) for s, ids in sorted_pools.items()}
    group_indices, text_indices = {}, {}
    for split, ids in sorted_pools.items():
        groups, texts = defaultdict(set), defaultdict(set)
        for index, tid in enumerate(ids):
            groups[turns[tid]["group_id"]].add(index)
            texts[normalize(turns[tid]["clean_text"])].add(index)
        group_indices[split], text_indices[split] = groups, texts
    donors = []
    for c in sorted(contexts, key=lambda r: r["example_id"]):
        t = by_target[c["example_id"]]
        split = t["assigned_split"]
        real = turns[c["learner_turn_id"]] if c["context_available"] else None
        donor = None
        count = 0
        if real is not None:
            ids = sorted_pools[split]
            excluded = sorted(group_indices[split][t["group_id"]]
                              | text_indices[split][normalize(real["clean_text"])])
            count = len(ids) - len(excluded)
            rank = uniform_index(count, seed, t["example_id"], pool_hashes[split])
            donor = turns[ids[allowed_index(rank, len(ids), excluded)]]
        donors.append({
            "example_id": t["example_id"], "assigned_split": split, "seed": seed,
            "context_available": c["context_available"], "missing_reason": c["missing_reason"],
            "pool_sha256": pool_hashes.get(split, digest(json_bytes([]))),
            "eligible_donor_count": count,
            "real_context_sha256": digest(real["clean_text"].encode("utf-8")) if real else None,
            "donor_turn_id": donor["turn_id"] if donor else None,
            "donor_dialogue_id": donor["dialogue_id"] if donor else None,
            "donor_group_id": donor["group_id"] if donor else None,
            "donor_text_sha256": digest(donor["clean_text"].encode("utf-8")) if donor else None,
        })
    return donors, {s: {"learner_turn_ids": ids, "pool_sha256": pool_hashes[s]}
                    for s, ids in sorted(sorted_pools.items())}


def experiment_view(experiment: str, dialogues: list[Record], targets: list[Record],
                    contexts: list[Record], donors: list[Record],
                    history_turn_limit: int | None = None) -> Iterator[Record]:
    """Yield keyed data views; model_input is an explicit metadata-free allowlist.

    E3/E4 default to full canonical history. A future experiment must freeze its
    history budget separately. This performs no tokenization or model execution.
    """
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    if history_turn_limit is not None and (type(history_turn_limit) is not int or history_turn_limit < 0):
        raise ValueError("history_turn_limit must be a nonnegative integer or None")
    turns = turn_lookup(dialogues)
    context_map = {c["example_id"]: c for c in contexts}
    donor_map = {d["example_id"]: d for d in donors}
    ids = [t["example_id"] for t in targets]
    if len(set(ids)) != len(ids) or set(ids) != set(context_map) or set(ids) != set(donor_map):
        raise ValueError("Views require identical unique target/context/donor IDs")
    for t in sorted(targets, key=lambda r: r["example_id"]):
        c = context_map[t["example_id"]]
        features: Record = {} if experiment == "E0a" else {"tutor_text": turns[t["turn_id"]]["clean_text"]}
        if experiment in ("E2", "E2R"):
            tid = c["learner_turn_id"] if experiment == "E2" else donor_map[t["example_id"]]["donor_turn_id"]
            features.update(learner_text=turns[tid]["clean_text"] if tid else "",
                            context_available=c["context_available"])
        elif experiment in ("E3", "E4"):
            history = c["history_turn_ids"]
            if history_turn_limit is not None:
                history = history[-history_turn_limit:] if history_turn_limit else []
            features["history"] = [{"role": turns[tid]["role"], "text": turns[tid]["clean_text"]}
                                   for tid in history]
        yield {"example_id": t["example_id"], "label": t["label"],
               "assigned_split": t["assigned_split"], "model_input": features}
