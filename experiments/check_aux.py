"""Regression checks, route audits and paired error analysis for aux_experiment.py."""
import csv
from collections import Counter, defaultdict
import json
import sys

import numpy as np
import budget_pilot as bp
from auxiliary import OUT, ROOT, dataset, infer, score_all
from experiment import SEEDS, write_csv


def read(path):
    with path.open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def regress():
    n = 0
    for file in ("metrics.csv","deduplicated.csv"):
        keys = ("seed","source","scheduler","method")
        def ident(row):
            return tuple(row[k] for k in keys)
        ref = {ident(r):r for r in read(ROOT/"rerank_results"/file)}
        for r in read(OUT/file):
            if r["features"]!="base":
                continue
            expected = ref[ident(r)]
            for k in ("candidates","good","leak","fixed","broken","swapped"):
                assert np.isclose(float(r[k]),float(expected[k]),rtol=0,atol=1e-8)
            n+=1
    assert n==2*6*3*2*4
    print(n,"baseline rows reproduced")
    old = iter(read(ROOT/"rerank_results"/"decisions.csv"))
    n = 0
    checks = defaultdict(Counter)
    for r in read(OUT/"decisions.csv"):
        ref = next(old)
        for k in ("seed","fold","scheduler","source","conversation_id","weight","A","B","C"):
            assert r[k]==ref[k]
        for k in ("dynamic","list","gate_abc","safe"):
            assert r[k+"_base"]==ref[k]
        n+=1
        weight = float(r["weight"])
        a,b = r["gate_abc_base"],r["gate_abc_both"]
        d = float(r[b+"_good"])-float(r[a+"_good"])
        c = checks[r["scheduler"]]
        c["changed"] += weight*(a!=b)
        c["rescued"] += weight*(d>0)
        c["broken"] += weight*(d<0)
        c["failed"] += weight*(float(r[b+"_good"])==0)
        c["none"] += weight*(sum(float(r[t+"_good"]) for t in "ABC")==0)
    assert next(old,None) is None
    print(n,"old decisions, schedules, and candidate triples matched")
    write_csv(OUT/"changes.csv",["scheduler","changed","rescued","broken","no_good_share_of_failures"],
              [[s,*(c[k]/(195*105*len(SEEDS)) for k in ("changed","rescued","broken")),
                c["none"]/c["failed"]] for s,c in checks.items()])


def audit(rows):
    data = dataset(rows)
    y = data[1]
    print("Good, and additionally both diagnostics:",int(y[:,0].sum()),int(np.prod(y[:,[0,3,4]],axis=1).sum()))
    pairs = defaultdict(Counter)
    heads = {(r["seed"],r["conversation_id"],r["tutor"]):r for r in read(OUT/"predictions.csv")}
    for r in read(OUT/"pairs.csv"):
        a,b = [heads[r["seed"],r["conversation_id"],r[k]] for k in ("A","B")]
        for task in ("id","loc"):
            assert abs(max(float(t[task+"_score"]) for t in [a,b])-float(r["best_"+task+"_score"]))<1e-7
        for sch in ("low","leak"):
            w = float(r[sch])
            for route in ("all",r["route"]):
                c = pairs[sch,route]
                c["total"] += w
                for field in ("id","loc","good"):
                    c["neither_"+field] += w*(1-float(r["has_"+field]))
                c["both_leak"] += w*float(r["both_leak"])
    result = []
    for (sch,route),c in sorted(pairs.items()):
        total = pairs[sch,"all"]["total"]
        assert np.isclose(total,195*21*len(SEEDS)*.30)
        result.append([sch,route,c["total"]/total,*(c[k]/c["total"] for k in
                       ("neither_id","neither_loc","neither_good","both_leak"))])
    write_csv(OUT/"routing.csv",["scheduler","route","share","neither_id","neither_loc",
              "neither_good","both_leak"],result)
    summaries = defaultdict(list)
    fields = ("accuracy","macro_f1","negative_recall","positive_recall")
    for r in read(OUT/"classifiers.csv"):
        summaries[r["source"],r["task"],r["rule"]].append([float(r[k]) for k in fields])
    write_csv(OUT/"classifier_means.csv",["source","task","rule",*fields],
              [[*k,*np.mean(v,axis=0)] for k,v in summaries.items()])
    test = list(range(3))
    calc = score_all(list(range(len(y))),test,*data,SEEDS[0])
    texts = [rows[0]["anno_llm_responses"][name]["response"] for name in bp.NAMES[:3]]
    full = infer(rows[0]["conversation_history"],texts)
    two = infer(rows[0]["conversation_history"],texts[:2])
    assert full["prompt_for_extra"]==two["prompt_for_extra"]
    assert np.allclose([list(s.values()) for s in full["reply_scores"]],calc[:3,[0,1,2,9,10]])
    demo = infer("Tutor: What is 85 minus 77? Student: I think it is 12.",
                 ["Good job!","Consider this again.",
                  "Look at the ones column. What happens when you try to subtract seven from five?"])
    (OUT/"demo.json").write_text(json.dumps(demo,indent=2,ensure_ascii=False),encoding="utf8")
    print("Inference round trip and pre-C prompt independence passed.")


if __name__=="__main__":
    regress()
    audit(bp.load(sys.argv[1] if len(sys.argv)>1 else None))
