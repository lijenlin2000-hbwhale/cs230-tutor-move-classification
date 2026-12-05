"""Verify the released counts and summaries using only submission files."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"
LABELS = ("focus", "probing", "telling", "generic")
MODELS = ("E0a", "E0b", "E1", "E2", "E2R-LM v2.1", "E3-k2", "E4", "E3-k4", "E1-P")
SEEDS = (42, 43, 44)
PAIRS = (("E2", "E2R-LM v2.1"), ("E2", "E1"), ("E3-k2", "E2"),
         ("E4", "E3-k2"), ("E3-k4", "E3-k2"), ("E1-P", "E1"))
SUPPORT = {"dev": [1044, 596, 484, 656], "test": [1051, 589, 487, 654]}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name):
    check(math.isclose(float(actual), float(expected), abs_tol=1e-12, rel_tol=0), name)


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def unique(rows, key):
    result = {key(row): row for row in rows}
    check(len(result) == len(rows), "duplicate aggregate identity")
    return result


def verify_files():
    provenance = (ROOT / "PROVENANCE.json").read_bytes()
    check(hashlib.sha256(provenance).hexdigest() == "2840a62cffea41991ba61e952437a26bc65f3acaf061b6a5425c6c464963c8e1", "provenance digest")
    manifest = json.loads(provenance)["files"]
    files = {p.relative_to(ROOT).as_posix() for group in ("evidence", "science", "configs")
             for p in (ROOT / group).rglob("*") if p.is_file()}
    check(files == set(manifest), "unexpected or missing evidence/source file")
    for name, entry in manifest.items():
        path = ROOT / name
        check(path.resolve() == path and hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], name)


def check_cell(value, split):
    dev = split == "dev"
    matrix = value["confusion_matrix" if dev else "confusion"]
    check(len(matrix) == 4 and all(len(row) == 4 for row in matrix), "confusion shape")
    check(all(type(x) is int and x >= 0 for row in matrix for x in row), "invalid count")
    support = list(map(sum, matrix))
    check(support == SUPPORT[split], "gold support or split")
    if dev:
        check(value["assigned_split"] == "dev" and tuple(value["label_order"]) == LABELS
              and value["n_targets"] == sum(support) and value["zero_division"] == 0
              and value["confusion_matrix_rows"] == "gold_label"
              and value["confusion_matrix_columns"] == "predicted_label", "development schema")
    cls = value["per_class"]
    check(set(cls) == set(LABELS), "class coverage")
    scores = []
    for i, label in enumerate(LABELS):
        hits = matrix[i][i]
        predicted = sum(row[i] for row in matrix)
        scores.append(2 * hits / (support[i] + predicted))
        check(cls[label]["support"] == support[i], label)
        close(cls[label]["f1"], scores[-1], "class F1")
        close(cls[label]["precision"], hits / predicted if predicted else 0, "precision")
        close(cls[label]["recall"], hits / support[i], "recall")
        if not dev:
            for j, count in enumerate(matrix[i]):
                close(value["row_rates"][i][j], count / support[i], "gold-row rate")
    close(value["macro_f1"], mean(scores), "macro-F1")
    close(value["accuracy"], sum(matrix[i][i] for i in range(4)) / sum(support), "accuracy")
    if not dev:
        close(value["focus_to_probing"], matrix[0][1] / support[0], "Focus to Probing")
        close(value["probing_to_focus"], matrix[1][0] / support[1], "Probing to Focus")


def check_contrasts(held, rows):
    pairs = {a + " minus " + b for a, b in PAIRS}
    table = unique(rows, lambda r: (r["contrast"], int(r["seed"])))
    check(set(table) == {(p, s) for p in pairs for s in SEEDS}, "18 directed intervals")
    check(set(held["comparisons"]) == pairs, "contrast identities")
    for a, b in PAIRS:
        name = a + " minus " + b
        comp = held["comparisons"][name]
        check(set(comp["seeds"]) == set(map(str, SEEDS)), "contrast seeds")
        changes = []
        for seed in SEEDS:
            first, second = (held["cells"][f"{model}:{seed}"] for model in (a, b))
            point = comp["seeds"][str(seed)]
            row = table[name, seed]
            for field, metric in (("delta", "macro_f1"), ("accuracy_delta", "accuracy")):
                close(point[field], first[metric] - second[metric], name)
                close(row[field], point[field], field)
            lo, hi = point["conditional_interval"]
            check(-1 <= lo <= hi <= 1, "interval bounds")
            close(row["lower95"], lo, "lower percentile")
            close(row["upper95"], hi, "upper percentile")
            changes.append(point["delta"])
        signs = {"+": sum(x > 0 for x in changes), "-": sum(x < 0 for x in changes),
                 "0": changes.count(0)}
        check(comp["sign_counts"] == signs, "signs")
        for key, val in (("mean", mean(changes)), ("sample_sd", stdev(changes))):
            close(comp[key], val, key)
            for seed in SEEDS:
                close(table[name, seed]["three_seed_" + key], val, key)


def check_donor(donor):
    n, positive, strict = (donor[k] for k in ("n", "n_C", "n_S"))
    t = donor["tiers"]
    check((n, positive, strict) == (2781, 2327, 2325), "donor denominators")
    check(t == {"exact": 2308, "strict": 17, "fallback": 2, "missing": 454}
          and sum(t.values()) == n and strict == t["exact"] + t["strict"]
          and strict + t["fallback"] == positive and t["exact"] / positive >= .9
          and donor["maximum_absolute_gap"] == 32, "released donor acceptance")
    for key, val in (("C_over_N", positive/n), ("S_over_N", strict/n), ("S_over_C", strict/positive)):
        close(donor[key], val, key)


def load_verified():
    verify_files()
    dev = json.loads((DATA / "development.json").read_bytes())
    held = json.loads((DATA / "heldout.json").read_bytes())
    cells = read_csv("cells.csv")
    identity = unique(read_csv("model_identities.csv"), lambda r: (r["condition"], int(r["seed"])))
    models = {(m, s) for m in MODELS for s in ((42,) if m in MODELS[:2] else SEEDS)}
    check(set(identity) == models, "model identity matrix")
    expected = {(split, m, s, "") for split in SUPPORT for m, s in models}
    expected.update(("dev", "E1-L", 42, str(i)) for i in range(13))
    by_key = unique(cells, lambda r: (r["split"], r["condition"], int(r["seed"]), r["probe_level"]))
    check(set(by_key) == expected, "experiment matrix")
    results = {}
    for split, series in (("dev", dev), ("test", held["cells"])):
        by_id = unique([r for r in cells if r["split"] == split], lambda r: r["run_id"])
        check(set(series) == set(by_id), "split-specific run coverage")
        for run_id, row in by_id.items():
            model, seed = row["condition"], int(row["seed"])
            val = series[run_id]
            check_cell(val, split)
            check(int(row["targets"]) == sum(SUPPORT[split]), "index population")
            close(row["accuracy"], val["accuracy"], "indexed accuracy")
            close(row["macro_f1"], val["macro_f1"], "indexed F1")
            if model == "E1-L":
                check(row["category"] == "probe" and not row["selected_epoch"]
                      and row["source_commit"] == "449c3cf729df15eb2d9a10e029c89ce0d9e1ae16"
                      and row["selected_artifact_sha256"] == identity["E1", 42]["artifact_sha256"], "probe identity")
                continue
            ident = identity[model, seed]
            check(row["source_commit"] == ident["source_revision"]
                  and row["selected_artifact_sha256"] == ident["artifact_sha256"]
                  and re.fullmatch("[0-9a-f]{64}", ident["historical_config_sha256"])
                  and ident["class_order"].split() == list(LABELS), "fit or revision")
            category = "baseline" if model in MODELS[:2] else "exploratory" if model in MODELS[-2:] else "principal"
            check(row["category"] == category and row["selected_epoch"] == ("" if category == "baseline" else "3"), "model scope")
            results[split, model, seed] = val
    check(set(held["families"]) == set(MODELS[2:]), "family coverage")
    for model in MODELS[2:]:
        for metric in ("accuracy", "macro_f1"):
            values = [results["test", model, s][metric] for s in SEEDS]
            family = held["families"][model][metric]
            close(family["mean"], mean(values), metric)
            close(family["sample_sd"], stdev(values), "family sample SD")
    probes = unique(read_csv("probe_metrics.csv"), lambda r: int(r["level"]))
    check(set(probes) == set(range(13)), "probe levels")
    for level, row in probes.items():
        ref = by_key["dev", "E1-L", 42, str(level)]
        check(row["converged"] == "True" and row["n_train"] == "12971" and row["n_dev"] == "2780", "probe coverage")
        for metric in ("accuracy", "macro_f1"):
            close(row[metric], ref[metric], "probe metric")
    costs = unique(read_csv("training_cost.csv"), lambda r: (r["condition"], int(r["seed"])))
    check(set(costs) == {(m, s) for m in MODELS[2:] for s in SEEDS}, "training resource matrix")
    for (model, seed), row in costs.items():
        check(row["run_id"] == by_key["dev", model, seed, ""]["run_id"] and row["gpu"] == "Tesla T4"
              and float(row["seconds"]) > 0 and int(row["peak_allocated_bytes"]) > 0
              and int(row["successful_updates"]) + int(row["amp_skips"]) == int(row["planned_windows"]), "historical resource record")
    contrasts = read_csv("contrasts.csv")
    check_contrasts(held, contrasts)
    check_donor(held["donor"])
    return results, held, contrasts


if __name__ == "__main__":
    load_verified()
    print("Verified aggregate identities, 36 dev and 23 held-out cells, 18 published intervals, donor summaries and 21 historical resource observations.")
