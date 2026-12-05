"""Independent release arithmetic on the complete committed predictions."""
from __future__ import annotations

import math
from statistics import mean, stdev

import numpy as np

from tutoring_context.g11_inputs import LABELS, MATRIX, fingerprint, require


def equal(actual: object, reference: object, path: str = "release") -> None:
    if type(reference) is dict:
        require(type(actual) is dict and set(actual)==set(reference), path+" keys")
        for key in reference:
            equal(actual[key],reference[key],f"{path}/{key}")
    elif type(reference) is list:
        require(type(actual) is list and len(actual)==len(reference), path+" shape")
        for i,(x,y) in enumerate(zip(actual,reference,strict=True)):
            equal(x,y,f"{path}/{i}")
    elif type(reference) is float:
        require(type(actual) in (float,int) and math.isfinite(actual)
                and abs(actual-reference)<=1e-12, path+" value")
    else:
        require(type(actual) is type(reference) and actual==reference,path+" count/value")


def direct(gold: list[str], labels: list[str]) -> dict:
    counts = [[sum(x==g and y==p for x,y in zip(gold,labels,strict=True))
               for p in LABELS] for g in LABELS]
    per, rates = {}, []
    for i,label in enumerate(LABELS):
        hit = counts[i][i]
        n,m = gold.count(label),labels.count(label)
        per[label] = dict(f1=2.*hit/(m+n) if m+n else 0.,precision=hit/m if m else 0.,
                          recall=hit/n if n else 0.,support=n)
        rates.append([v/n if n else None for v in counts[i]])
    return dict(confusion=counts,per_class=per,row_rates=rates,focus_to_probing=rates[0][1],
                probing_to_focus=rates[1][0],macro_f1=sum(x["f1"] for x in per.values())/4,
                accuracy=sum(x==y for x,y in zip(gold,labels,strict=True))/len(gold))


def stats(xs: list[float]) -> dict:
    signs = ["+" if v>0 else "-" if v<0 else "0" for v in xs]
    return dict(mean=mean(xs),sample_sd=stdev(xs),signs=signs,
                sign_counts={s:sum(x==s for x in signs) for s in ("+","0","-")})


def verify(frame: list[dict], gold_rows: list[dict], predictions: dict, cells: list[str], report: dict) -> None:
    require(tuple(cells) == MATRIX and set(cells)==set(predictions), "verification matrix")
    ids = [r["target_id"] for r in frame]
    require(bool(ids) and len(set(ids))==len(ids) and ids==[r["target_id"] for r in gold_rows],
            "verification frame")
    require(all(set(r)=={"component","target_id","C","S"} and bool(r["target_id"])
                and bool(r["component"]) and type(r["C"]) is bool
                and type(r["S"]) is bool and (r["C"] or not r["S"]) for r in frame)
            and all(set(r)=={"target_id","label"} for r in gold_rows),"verification schema")
    y = [r["label"] for r in gold_rows]
    require(all(k in LABELS for k in y),"gold labels")
    groups = sorted({r["component"] for r in frame})
    draw = np.random.Generator(np.random.PCG64(42)).integers(
        0,len(groups),size=(2000,len(groups)),dtype=np.int64,endpoint=False)
    labels, cell_metrics, series = {}, {}, {}
    for cell in cells:
        rows = predictions[cell]
        require([r["target_id"] for r in rows]==ids, "verification ID order")
        labels[cell] = seq = [r["predicted_label"] for r in rows]
        for r in rows:
            require(r["assigned_split"]=="test" and r["predicted_label"] in LABELS,"prediction domain")
            allowed = {"assigned_split","target_id","predicted_label"}
            if cell in MATRIX[:2]:
                require(set(r)==allowed,"baseline schema")
            else:
                v = r["logits"]
                require(set(r)==allowed|{"logits"} and len(v)==4 and
                        all(type(x) in (int,float) and math.isfinite(x) for x in v) and
                        LABELS[max(range(4),key=v.__getitem__)]==r["predicted_label"], "verification argmax")
        cell_metrics[cell] = direct(y,seq)
        # Accumulate class marginals and correct counts by component, independently
        # of the scorer's confusion tensor and matrix of component multiplicities.
        nums = np.zeros((len(groups),4),dtype=np.int64)
        dens = np.zeros_like(nums)
        index = {g:i for i,g in enumerate(groups)}
        for row,g,p in zip(frame,y,seq,strict=True):
            i = index[row["component"]]
            dens[i,LABELS.index(g)] += 1
            dens[i,LABELS.index(p)] += 1
            if p==g:
                nums[i,LABELS.index(g)] += 2
        n,d = nums[draw].sum(axis=1),dens[draw].sum(axis=1)
        series[cell] = np.divide(n,d,where=d!=0,out=np.zeros_like(n,dtype=float)).sum(axis=1)/4

    pairs, families = {}, {}
    for a,b in (("E2","E2R-LM v2.1"),("E2","E1"),("E3-k2","E2"),("E4","E3-k2"),
                ("E3-k4","E3-k2"),("E1-P","E1")):
        if f"{a}:42" not in cells:
            continue
        by_seed, deltas = {}, []
        for seed in (42,43,44):
            k,j = f"{a}:{seed}",f"{b}:{seed}"
            transitions = dict(unchanged=0,corrected=0,new_errors=0,changed_both_wrong=0)
            for g,old,new in zip(y,labels[j],labels[k],strict=True):
                category = ("unchanged" if old==new else "corrected" if new==g
                            else "new_errors" if old==g else "changed_both_wrong")
                transitions[category] += 1
            transitions["disagreements"] = len(y)-transitions["unchanged"]
            delta = cell_metrics[k]["macro_f1"]-cell_metrics[j]["macro_f1"]
            deltas.append(delta)
            values = (series[k]-series[j]).tolist()
            ordered = sorted(values)
            endpoints = []
            for q in (.025,.975):
                x = q*(len(values)-1)
                i = math.floor(x)
                endpoints.append(ordered[i]+(x-i)*(ordered[i+1]-ordered[i]))
            row = dict(delta=delta,accuracy_delta=cell_metrics[k]["accuracy"]-cell_metrics[j]["accuracy"],
                       transitions=transitions,paired_draws=values,conditional_interval=endpoints)
            if a=="E2" and b=="E2R-LM v2.1":
                row["sensitivity"] = {}
                for mask in ("C","S"):
                    ix = [i for i,r in enumerate(frame) if r[mask]]
                    arms = {arm:direct([y[i] for i in ix],[labels[arm][i] for i in ix])
                            for arm in (k,j)} if ix else {}
                    row["sensitivity"][mask] = dict(n=len(ix),coverage=len(ix)/len(y),arms=arms,
                        delta=arms[k]["macro_f1"]-arms[j]["macro_f1"] if ix else None)
            by_seed[str(seed)] = row
        pairs[f"{a} minus {b}"] = dict(seeds=by_seed,**stats(deltas),
                                      accuracy_summary=stats([r["accuracy_delta"] for r in by_seed.values()]))
    for k in cells[2::3]:
        arm = k.rsplit(":",1)[0]
        families[arm] = {m:stats([cell_metrics[f"{arm}:{s}"][m] for s in (42,43,44)])
                         for m in ("accuracy","macro_f1")}
    equal(report,dict(cells=cell_metrics,pairs=pairs,families=families,draw_indices=draw.tolist(),
                      sorted_components=groups,frame_digest=fingerprint(frame)))
