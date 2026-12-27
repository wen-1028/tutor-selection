"""Replay comparisons from saved results, partition errors."""
import csv
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from experiment import SEEDS, allocate, write_csv

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"


def check():
    assert np.allclose(allocate(np.array([2.,2.,1.]),.3),[.45,.45,0])
    with (OUT/"metrics.csv").open() as f:
        metrics = {(r["seed"],r["method"]):r for r in csv.DictReader(f) if r["source"]=="all"}
    counts = defaultdict(Counter)
    with (OUT/"decisions.csv").open() as f:
        for r in csv.DictReader(f):
            assert len({r["old"],r["new"],r["other"]})==3
            g,h,w = (float(r[k]) for k in ("gain","risk","weight"))
            assert 0<=g<=1 and 0<=h<=1
            old,new,other = [int(float(r[k])) for k in ("old_good","new_good","other_good")]
            for method,alpha in [("dynamic",1),("dynamic_1.5",1.5)]:
                c = counts[r["seed"],method]
                c["total"] += w
                swap = g>alpha*h
                if swap:
                    c["swapped"] += w
                    c["fixed"] += w*(new-old==1)
                    c["broken"] += w*(new-old==-1)
                if not (new if swap else old):
                    if not (old or new or other):
                        c["none_good"] += w
                    elif not (old or new):
                        c["discarded_good"] += w
                    elif not swap:
                        c["missed_gain"] += w
                    else:
                        c["wrong_swap"] += w
                    c["failed"] += w
    errors = ["none_good","discarded_good","missed_gain","wrong_swap"]
    summary = []
    for (seed,method),c in counts.items():
        total = 195*21*5
        assert abs(c["total"]/total-.30)<1e-8
        assert abs(sum(c[e] for e in errors)-c["failed"])<1e-7
        for key in ["fixed","broken","swapped"]:
            assert abs(c[key]/total-float(metrics[seed,method][key]))<1e-8
        assert metrics[seed,"margin10"]["swapped"]==metrics[seed,"dynamic_matched"]["swapped"]
        summary.append([seed,method,*(c[e]/c["failed"] for e in errors)])
    for method in ["dynamic","dynamic_1.5"]:
        agg = sum((counts[str(s),method] for s in SEEDS),Counter())
        line = ["pooled",method,*(agg[e]/agg["failed"] for e in errors)]
        summary.append(line)
        print(method,"conditional on an unsatisfactory result after requesting an extra reply:")
        print({k:f"{v:.2%}" for k,v in zip(errors,line[2:])})
    write_csv(OUT/"errors.csv",["seed","method",*errors],summary)


if __name__=="__main__":
    check()
