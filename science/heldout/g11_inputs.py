"""Frozen label-free G11-E kernels on explicitly supplied test projections."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

LABELS = ("focus", "probing", "telling", "generic")
FAMILIES = ("E1", "E2", "E2R-LM v2.1", "E3-k2", "E4", "E3-k4", "E1-P")
MATRIX = ("E0a", "E0b") + tuple(f"{arm}:{seed}" for arm in FAMILIES for seed in (42, 43, 44))
ROLE = {"teacher": (565, 35853, 35), "learner": (47984, 1396, 35)}
SAMPLING = {
    "domain": "e2r-lm-v2", "seed": 42, "unit": "distinct_real_e2_learner_turn_id",
    "replacement_across_targets": True, "length_unit": "retained_pinned_roberta_content_tokens",
    "tolerance": "min(3,max(1,real_retained_tokens//10))",
    "selection": "exact_else_nearest_uniform", "exclude_recipient_component": True,
    "exclude_normalized_full_text_copy": True, "exclude_identical_nonempty_retained_tokens": True,
}
LAST_RESORT = {
    "domain": "e2r-lm-v2.1-last-resort", "eligibility": "unchanged_v2_plus_explicit_same_dialogue_check",
    "seed": 42, "selection": "global_minimum_absolute_retained_length_difference",
    "ties": "sorted_distinct_donor_IDs_SHA256_rejection_uniform",
}


def canonical(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(value: object) -> str:
    return sha(canonical(value))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Turn:
    turn_id: str
    index: int
    role: str
    text: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Target:
    target_id: str
    dialogue: str
    component: str
    turns: tuple[Turn, ...]

    @property
    def tutor(self) -> Turn:
        return self.turns[-1]

    @property
    def learner(self) -> Turn | None:
        return next((t for t in reversed(self.turns[:-1]) if t.role == "learner" and t.text), None)


def prepare(rows: Sequence[dict], frame: Sequence[str],
            tokenize: Callable[[str], Sequence[int]]) -> tuple[Target, ...]:
    """Clean prefix only, including empty positions. All structural checks precede tokenization."""
    require(bool(frame) and len(frame) == len(set(frame)), "empty/duplicate frame")
    require([r.get("target_id") for r in rows] == list(frame), "ordered frame mismatch")
    groups, originals = {}, {}
    for row in rows:
        require(set(row) == {"target_id", "dialogue", "component", "split", "turns"},
                "unexpected target fields")
        require(row["split"] == "test", "expected research-test projection")
        did, group = row["dialogue"], row["component"]
        require(all(isinstance(s, str) and bool(s) for s in (did, group)),
                "missing dialogue or component identity")
        require(groups.setdefault(did, group) == group, "dialogue spans components")
        turns = row["turns"]
        require(isinstance(turns, list) and bool(turns), "empty prefix")
        for i, t in enumerate(turns):
            require(set(t) == {"index", "turn_id", "role", "text"}, "unexpected turn fields")
            tid = f"{did}:t{i:04d}"
            require(type(t["index"]) is int and t["index"] == i and t["turn_id"] == tid,
                    "turn identity/chronology mismatch")
            body = t["text"]
            require(t["role"] in ROLE and isinstance(body, str) and body == body.strip(),
                    "invalid role or unclean body")
            require(not re.search(r"\((?:focus|probing|telling|generic)\)", body, re.I),
                    "annotation in feature text")
            value = (did, group, i, t["role"], body)
            require(originals.setdefault(tid, value) == value, "inconsistent repeated turn")
        require(turns[-1]["turn_id"] == row["target_id"] and turns[-1]["role"] == "teacher"
                and bool(turns[-1]["text"]), "future input or invalid tutor target")

    cache = {}
    result = []
    for row in rows:
        turns = []
        for t in row["turns"]:
            body = t["text"]
            if body not in cache:
                tokens = tuple(tokenize(body))
                require(bool(tokens) == bool(body) and all(type(n) is int and 0 <= n < 50265
                                                          for n in tokens), "invalid tokenization")
                cache[body] = tokens
            turns.append(Turn(t["turn_id"], t["index"], t["role"], body, cache[body]))
        result.append(Target(row["target_id"], row["dialogue"], row["component"], tuple(turns)))
    return tuple(result)


def suffix(tokens: tuple[int, ...], n: int) -> tuple[int, ...]:
    return tokens[-n:] if n else ()


@dataclass(frozen=True)
class Segment:
    index: int
    role: str
    body: tuple[int, ...]
    target: bool


@dataclass(frozen=True)
class View:
    # Each inner sequence is a real encoder row. Flat models have one.
    sequences: tuple[tuple[int, ...], ...] = ()
    text: str | None = None
    ledger: tuple[Segment, ...] = ()
    target_mask: tuple[int, ...] = ()

    def digest(self) -> str:
        return fingerprint(asdict(self))


def retain_k2(t: Target) -> tuple[Segment, ...]:
    turns = t.turns[-3:]
    spare = 256 - sum(2 + len(ROLE[x.role]) for x in turns)
    segments = []
    for x in reversed(turns):
        count = min(len(x.tokens), spare)
        is_target = x.index == t.tutor.index
        body = x.tokens[:count] if is_target else suffix(x.tokens, count)
        segments.append(Segment(x.index, x.role, body, is_target))
        spare -= count
    return tuple(reversed(segments))


def history_view(ledger: tuple[Segment, ...], hierarchical: bool = False) -> View:
    require(0 < len(ledger) <= (3 if hierarchical else 5) and
            [s.target for s in ledger] == [False]*(len(ledger)-1)+[True] and
            ledger[-1].role == "teacher" and bool(ledger[-1].body),
            "invalid target ledger")
    require(all(type(s.target) is bool and type(s.index) is int and s.index >= 0 and s.role in ROLE
                and all(type(n) is int and 0 <= n < 50265 for n in s.body) for s in ledger)
            and all(new.index == old.index+1 for old,new in zip(ledger,ledger[1:])), "invalid retained segment")
    ids, mask, turn_rows = [0], [0], []
    for segment in ledger:
        marker = ROLE[segment.role]
        inside = (*marker, *segment.body)
        turn_rows.append((0, *inside, 2))
        boundary = (2,) if segment.target else (2, 2)
        ids.extend((*inside, *boundary))
        mask.extend((0,)*len(marker) + (int(segment.target),)*len(segment.body) + (0,)*len(boundary))
    require(len(ids) == sum(map(len, turn_rows)) == len(mask) <= 256, "ledger budget mismatch")
    return View(tuple(turn_rows) if hierarchical else (tuple(ids),), ledger=ledger, target_mask=tuple(mask))


def tolerance(r: int) -> int:
    return min(3, max(1, r // 10))


def quality(exact: int, positive: int, fallback_gaps: Sequence[int]) -> None:
    require(type(positive) is int and type(exact) is int and 0 < positive and
            0 <= exact <= positive and 10*exact >= 9*positive, "exact coverage")
    require(len(fallback_gaps) <= positive-exact, "inconsistent fallback count")
    require(len(fallback_gaps) <= 2 and all(abs(x) <= 40 for x in fallback_gaps), "fallback ceiling")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def choose(tied: list[str], receptor: str, pool_hash: str, fallback: bool) -> tuple[str, str]:
    ordered = sorted(tied)
    require(bool(ordered), "no eligible donor")
    candidates = fingerprint(ordered)
    policy = LAST_RESORT if fallback else SAMPLING
    limit = 2**256 - 2**256 % len(ordered)
    k = 0
    while True:
        key = [42, policy["domain"], "test", receptor, fingerprint(policy), pool_hash, candidates, k]
        x = int(fingerprint(key), 16)
        if x < limit:
            return ordered[x % len(ordered)], candidates
        k += 1


@dataclass(frozen=True)
class Donors:
    bodies: dict[str, tuple[int, ...] | None]
    rows: tuple[dict, ...]
    digest: str
    pool_digest: str
    counts: dict
    reuse: dict
    masks: dict[str, tuple[bool, bool]]
    audit: dict


def donors(targets: Sequence[Target]) -> Donors:
    pool = {}
    for t in targets:
        x = t.learner
        if x:
            entry = (t.dialogue, t.component, x)
            require(pool.setdefault(x.turn_id, entry) == entry, "inconsistent donor metadata")
    metadata = []
    full_text = {tid: normalized(x.text) for tid, (_, _, x) in pool.items()}
    for tid in sorted(pool):
        did, group, x = pool[tid]
        metadata.append(dict(turn_id=tid, dialogue_id=did, group_id=group, turn_index=x.index,
                             text_sha256=sha(x.text.encode()), normalized_text_sha256=sha(normalized(x.text).encode()),
                             token_count=len(x.tokens)))
    pool_hash = fingerprint(metadata)
    bodies, rows, masks = {}, [], {}
    counts, reuse = Counter(), Counter()
    reuse_group, reuse_text, exclusions = Counter(), Counter(), Counter()
    gaps = []
    for t in targets:
        rid, real = t.target_id, t.learner
        require(rid not in bodies, "duplicate receptor")
        budget = 252 - min(252, len(t.tutor.tokens))
        r = min(len(real.tokens), budget) if real else 0
        excluded = dict(component=0, dialogue=0, normalized_copy=0, retained_copy=0)
        distances = {}
        if real:
            real_normalized = full_text[real.turn_id]
            real_tail = suffix(real.tokens, r)
            for tid, (did, component, x) in pool.items():
                if component == t.component:
                    excluded["component"] += 1
                elif did == t.dialogue:
                    excluded["dialogue"] += 1
                elif full_text[tid] == real_normalized:
                    excluded["normalized_copy"] += 1
                elif r and suffix(x.tokens, min(len(x.tokens), budget)) == real_tail:
                    excluded["retained_copy"] += 1
                else:
                    distances[tid] = min(len(x.tokens), budget) - r
            require(bool(distances), "no eligible donor")
            nearest = min(map(abs, distances.values()))
            fallback = nearest > tolerance(r)
            tied = [k for k,v in distances.items() if abs(v) == nearest]
            tid, candidate_hash = choose(tied, rid, pool_hash, fallback)
            gap = distances[tid]
            tier = "zero_budget" if not budget else ("exact" if not gap else "fallback" if fallback else "strict")
            if fallback:
                gaps.append(gap)
            bodies[rid] = pool[tid][2].tokens
            reuse[tid] += 1
            reuse_group[pool[tid][1]] += 1
            reuse_text[sha(full_text[tid].encode())] += 1
        else:
            tid, gap, tier, candidate_hash, tied = None, None, "missing", None, []
            bodies[rid] = None
        counts[tier] += 1
        exclusions.update(excluded)
        masks[rid] = (bool(r), bool(r and tier in ("exact", "strict")))
        rows.append(dict(example_id=rid, assigned_split="test", real_id=real.turn_id if real else None,
                         recipient_component=t.component, recipient_dialogue=t.dialogue,
                         donor_component=pool[tid][1] if tid else None, donor_dialogue=pool[tid][0] if tid else None,
                         donor_id=tid, budget=budget if real else None, r=r, gap=gap, d=r+gap if tid else None,
                         tolerance=tolerance(r) if r else 0,
                         absolute_gap=abs(gap) if gap is not None else None, tier=tier,
                         eligible=len(distances), ties=len(tied), exclusions=excluded,
                         candidate_sha256=candidate_hash, pool_sha256=pool_hash))
    positive = sum(c for c,_ in masks.values())
    quality(counts["exact"], positive, gaps)
    digest = fingerprint({"test": sorted(rows, key=lambda row: row["example_id"])})
    audit = dict(positive_budget=positive, exact=counts["exact"], strict_mask=sum(s for _,s in masks.values()),
                 pool_size=len(pool), unique_donors=len(reuse),
                 max_absolute_gap=max((r["absolute_gap"] for r in rows if r["donor_id"]),default=0),
                 fallback_signed_gaps=gaps, exclusions=dict(exclusions), reuse_by_component=dict(reuse_group),
                 reuse_by_normalized_text=dict(reuse_text), policy_sha256=fingerprint(SAMPLING),
                 last_resort_sha256=fingerprint(LAST_RESORT))
    return Donors(bodies, tuple(rows), digest, pool_hash, dict(counts), dict(reuse), masks, audit)


def encode(arm: str, t: Target, mapping: Donors | None = None) -> View:
    tutor = t.tutor.tokens
    if arm == "E0a":
        return View()
    if arm == "E0b":
        return View(text=t.tutor.text)
    if arm in ("E1", "E1-P", "E2", "E2R-LM v2.1"):
        context = None
        if arm == "E2" and t.learner:
            context = t.learner.tokens
        if arm == "E2R-LM v2.1":
            require(mapping is not None and t.target_id in mapping.bodies, "missing frozen mapping")
            context = mapping.bodies[t.target_id]
            require((context is None) == (t.learner is None), "donor missingness differs")
        if context is None:
            return View(((0, *tutor[:254], 2),))
        prefix = tutor[:252]
        return View(((0, *suffix(context, 252-len(prefix)), 2, 2, *prefix, 2),))
    require(arm in ("E3-k2", "E3-k4", "E4"), "unknown arm")
    ledger = retain_k2(t)
    if arm != "E3-k4":
        return history_view(ledger, arm == "E4")
    base = history_view(ledger)
    spare = 256 - len(base.sequences[0])
    older = []
    for turn in reversed(t.turns[-5:-3]):
        overhead = len(ROLE[turn.role])+2
        if spare < overhead + bool(turn.tokens):
            break
        n = min(len(turn.tokens), spare-overhead)
        older.append(Segment(turn.index, turn.role, suffix(turn.tokens, n), False))
        spare -= overhead+n
    view = history_view((*reversed(older), *ledger))
    n = len(base.sequences[0])-1
    require(view.sequences[0][-n:] == base.sequences[0][1:] and view.target_mask[-n:] == base.target_mask[1:],
            "k4 displaced k2")
    return view


def freeze_inputs(targets: Sequence[Target], cells: Sequence[str] = MATRIX) -> tuple[list[dict],dict,dict]:
    """Freeze one map for all seeds and one forward view per family in submitted frame order."""
    require(tuple(cells) == MATRIX,"matrix")
    mapping = donors(targets)
    ids = [t.target_id for t in targets]
    frame = [dict(target_id=t.target_id, component=t.component, C=mapping.masks[t.target_id][0],
                  S=mapping.masks[t.target_id][1]) for t in targets]
    views, ledgers = {}, {}
    k2 = []
    for arm in dict.fromkeys(cell.split(":")[0] for cell in cells):
        if arm == "E4":
            # Consume the exact previously retained segments, including real empty turns.
            encoded = [history_view(v.ledger, hierarchical=True) for v in k2]
        else:
            encoded = [encode(arm,t,mapping) for t in targets]
        if arm == "E3-k2":
            k2 = encoded
        if arm in ("E3-k2","E3-k4"):
            ledgers[arm] = [dict(target_id=tid,segments=[asdict(s) for s in v.ledger],target_mask=v.target_mask)
                            for tid,v in zip(ids,encoded,strict=True)]
        views[arm] = [({"text":v.text} if arm=="E0b" else {}
                       if arm=="E0a" else {"sequences":v.sequences}) for v in encoded]
    hashes = {cell:fingerprint([ids,views[cell.split(":")[0]]]) for cell in cells}
    private = dict(ledgers=ledgers,mapping_rows=mapping.rows,pool_digest=mapping.pool_digest,
                   counts=mapping.counts,reuse=mapping.reuse,donor_audit=mapping.audit)
    return frame,dict(target_ids=ids,arm_hashes=hashes,mapping_hash=mapping.digest,views=views),private


def audit_views(frame: list[dict], features: dict, audit: dict) -> None:
    """Cross-check precommit masks, retained bodies, structure and forward-only primitive types."""
    rows = audit["mapping_rows"]
    ids = features["target_ids"]
    require([r["example_id"] for r in rows] == ids and fingerprint(
        {"test":sorted(rows,key=lambda r:r["example_id"])}) == features["mapping_hash"], "map binding")
    gaps, exact, positive = [], 0, 0
    for f,r in zip(frame,rows,strict=True):
        visible = r["r"] > 0
        require(r["pool_sha256"]==audit["pool_digest"] and r["assigned_split"]=="test", "map scope")
        strict = visible and r["gap"] is not None and abs(r["gap"])<=tolerance(r["r"])
        require((f["C"],f["S"])==(visible,strict) and f["component"]==r["recipient_component"],"mask binding")
        if r["real_id"] is not None:
            require(r["donor_id"] is not None and r["donor_component"]!=f["component"] and
                    r["donor_dialogue"]!=r["recipient_dialogue"] and r["d"]-r["r"]==r["gap"],"donor eligibility")
        else:
            require(r["donor_id"] is None and r["gap"] is None,"missing donor")
        positive += int(visible)
        exact += int(visible and r["gap"]==0)
        if visible and not strict:
            gaps.append(r["gap"])
    quality(exact,positive,gaps)
    for arm,views in features["views"].items():
        for view in views:
            if arm=="E0a":
                require(not view,"majority input")
            elif arm=="E0b":
                text = view["text"]
                require(isinstance(text,str) and text.strip()==text and bool(text) and
                        not re.search(r"\((?:focus|probing|telling|generic)\)",text,re.I),"unclean tutor")
            else:
                seqs = view["sequences"]
                require(isinstance(seqs,list) and (1<=len(seqs)<=3 if arm=="E4" else len(seqs)==1)
                        and sum(map(len,seqs))<=256,"encoder shape")
                for seq in seqs:
                    require(isinstance(seq,list) and len(seq)>=2 and seq[0]==0 and seq[-1]==2 and
                            all(type(i) is int and 0<=i<50265 for i in seq),"token schema")
    for arm,ledgers in audit["ledgers"].items():
        require(arm in ("E3-k2","E3-k4") and [r["target_id"] for r in ledgers]==ids,"ledger frame")
        for i,r in enumerate(ledgers):
            segments = tuple(Segment(s["index"],s["role"],tuple(s["body"]),s["target"]) for s in r["segments"])
            reconstructed = history_view(segments)
            require(r["target_id"] == f"{rows[i]['recipient_dialogue']}:t{segments[-1].index:04d}",
                    "ledger target chronology")
            require(tuple(r["target_mask"])==reconstructed.target_mask and
                    canonical(features["views"][arm][i]["sequences"])==canonical(reconstructed.sequences),
                    "retained-content proof")
            if arm=="E3-k2":
                require(len(segments)<=3 and canonical(features["views"]["E4"][i]["sequences"])==
                        canonical(history_view(segments,True).sequences),"E4 retained turn mismatch")
            else:
                recent = audit["ledgers"]["E3-k2"][i]["segments"]
                require(len(segments)<=5 and r["segments"][-len(recent):]==recent,"k4 displaced recent tokens")
    require(set(audit["ledgers"])==({"E3-k2","E3-k4"} & features["views"].keys()),"ledger coverage")
