"""Arithmetic on committed G11 records, with fixed class, frame and seed order."""
from __future__ import annotations

from math import isfinite
from statistics import mean, stdev

import numpy as np

from tutoring_context.g11_inputs import LABELS, MATRIX, fingerprint, require

PAIRS = (("E2","E2R-LM v2.1"),("E2","E1"),("E3-k2","E2"),("E4","E3-k2"),
         ("E3-k4","E3-k2"),("E1-P","E1"))


def validate_frame(frame: list[dict]) -> list[str]:
    require(isinstance(frame,list) and bool(frame), "empty frame")
    for r in frame:
        require(set(r) == {"target_id","component","C","S"}
                and all(isinstance(r[k],str) and bool(r[k]) for k in ("target_id","component"))
                and type(r["C"]) is bool and type(r["S"]) is bool and (not r["S"] or r["C"]),
                "private frame schema")
    ids = [r["target_id"] for r in frame]
    require(len(set(ids)) == len(ids), "duplicate frame identity")
    return ids


def validate_predictions(cell: str, rows: list[dict], ids: list[str]) -> list[int]:
    require(cell in MATRIX and [r.get("target_id") for r in rows] == ids, "cell/frame mismatch")
    result = []
    for r in rows:
        fields = {"target_id","assigned_split","predicted_label"}
        if cell not in MATRIX[:2]:
            fields.add("logits")
        require(set(r) == fields and r["assigned_split"] == "test" and r["predicted_label"] in LABELS,
                "prediction schema/label")
        y = LABELS.index(r["predicted_label"])
        if "logits" in fields:
            v = r["logits"]
            require(isinstance(v,list) and len(v) == 4 and
                    all(type(x) in (float,int) and isfinite(x) for x in v) and y == v.index(max(v)),
                    "logit order/argmax")
        result.append(y)
    return result


def matrix_order(cells: list[str]) -> None:
    require(tuple(cells) == MATRIX, "incomplete or reordered approved matrix")


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(4*y+pred,minlength=16).reshape(4,4)


def macro(counts: np.ndarray) -> np.ndarray:
    diag = counts.diagonal(axis1=-2,axis2=-1)
    den = counts.sum(axis=-2)+counts.sum(axis=-1)
    return np.divide(2*diag,den,out=np.zeros_like(diag,dtype=float),where=den!=0).mean(axis=-1)


def metrics(cm: np.ndarray) -> dict:
    support, predicted, tp = cm.sum(axis=1), cm.sum(axis=0), cm.diagonal()
    rates = [[float(x/n) for x in row] if n else [None]*4 for row,n in zip(cm,support,strict=True)]
    per_class = {}
    for i,label in enumerate(LABELS):
        p = float(tp[i]/predicted[i]) if predicted[i] else 0.
        r = float(tp[i]/support[i]) if support[i] else 0.
        per_class[label] = dict(support=int(support[i]), precision=p, recall=r,
                                f1=float(2*p*r/(p+r)) if p+r else 0.)
    return dict(accuracy=float(tp.sum()/cm.sum()), macro_f1=float(macro(cm)), per_class=per_class,
                confusion=cm.tolist(), row_rates=rates, focus_to_probing=rates[0][1],
                probing_to_focus=rates[1][0])


def transitions(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    counts = dict(unchanged=int((a==b).sum()), corrected=int(((b!=y)&(a==y)).sum()),
                  new_errors=int(((a!=y)&(b==y)).sum()), changed_both_wrong=int(((a!=b)&(a!=y)&(b!=y)).sum()))
    require(sum(counts.values()) == len(y) and counts["corrected"]-counts["new_errors"] ==
            int((a==y).sum()-(b==y).sum()), "transition identity")
    return counts | {"disagreements":len(y)-counts["unchanged"]}


def draws_for(components: list[str]) -> np.ndarray:
    c = len(components)
    require(c>0 and components == sorted(set(components)), "component order")
    return np.random.Generator(np.random.PCG64(42)).integers(0,c,size=(2000,c),dtype=np.int64,endpoint=False)


def seed_stats(values: list[float]) -> dict:
    require(len(values)==3,"incomplete matched-seed series")
    signs = ["+" if x>0 else "-" if x<0 else "0" for x in values]
    return dict(mean=mean(values),sample_sd=stdev(values),signs=signs,
                sign_counts={s:signs.count(s) for s in ("+","0","-")})


def score(frame: list[dict], gold: list[dict], predictions: dict, cells: list[str]) -> dict:
    """Pure kernel. The file-backed scorer may invoke it only after verifying commitment."""
    matrix_order(cells)
    ids = validate_frame(frame)
    require(set(predictions)==set(cells) and [r.get("target_id") for r in gold]==ids and
            all(set(r)=={"target_id","label"} and r["label"] in LABELS for r in gold), "gold/matrix join")
    y = np.array([LABELS.index(r["label"]) for r in gold],dtype=np.int64)
    groups = sorted({r["component"] for r in frame})
    idx = {g:i for i,g in enumerate(groups)}
    axis = np.array([idx[r["component"]] for r in frame])
    draws = draws_for(groups)
    weights = np.stack([np.bincount(d,minlength=len(groups)) for d in draws])
    values, per_cell, bootstrap = {}, {}, {}
    for cell in cells:
        p = np.array(validate_predictions(cell,predictions[cell],ids))
        values[cell] = p
        cms = np.bincount(16*axis+4*y+p,minlength=16*len(groups)).reshape(len(groups),16)
        per_cell[cell] = metrics(cms.sum(axis=0).reshape(4,4))
        bootstrap[cell] = macro((weights@cms).reshape(-1,4,4))
    pairs, families = {}, {}
    for a,b in PAIRS:
        if f"{a}:42" not in cells:
            continue
        seeds, deltas = {}, []
        for seed in (42,43,44):
            k,j = f"{a}:{seed}",f"{b}:{seed}"
            differences = bootstrap[k]-bootstrap[j]
            delta = per_cell[k]["macro_f1"]-per_cell[j]["macro_f1"]
            deltas.append(delta)
            row = dict(delta=delta, accuracy_delta=per_cell[k]["accuracy"]-per_cell[j]["accuracy"],
                       transitions=transitions(y,values[k],values[j]),
                       conditional_interval=np.quantile(differences,[.025,.975],method="linear").tolist(),
                       paired_draws=differences.tolist())
            if (a,b)==PAIRS[0]:
                sensitivity = {}
                for name in ("C","S"):
                    mask = np.array([r[name] for r in frame])
                    n = int(mask.sum())
                    sub = {cell:metrics(confusion(y[mask],values[cell][mask])) for cell in (k,j)} if n else {}
                    sensitivity[name] = dict(n=n,coverage=n/len(ids),arms=sub,
                                             delta=sub[k]["macro_f1"]-sub[j]["macro_f1"] if n else None)
                row["sensitivity"] = sensitivity
            seeds[str(seed)] = row
        pairs[f"{a} minus {b}"] = dict(seeds=seeds,**seed_stats(deltas),
                                      accuracy_summary=seed_stats([r["accuracy_delta"] for r in seeds.values()]))
    for cell in cells[2::3]:
        arm = cell.rsplit(":",1)[0]
        families[arm] = {metric:seed_stats([per_cell[f"{arm}:{s}"][metric] for s in (42,43,44)])
                         for metric in ("macro_f1","accuracy")}
    return dict(cells=per_cell, families=families, pairs=pairs, draw_indices=draws.tolist(),
                sorted_components=groups,frame_digest=fingerprint(frame))
