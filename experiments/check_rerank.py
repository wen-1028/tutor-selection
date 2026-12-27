"""Check paired decisions, permutation symmetry, old runs and decompose errors."""
import csv
from collections import Counter,defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

from experiment import SEEDS,write_csv
from rerank import choose_three
from rerank_experiment import OUT

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def check():
    # Original and strict-ID runs must reproduce the old model with both schedulers.
    num = 0
    for file in ("metrics.csv","deduplicated.csv"):
        prev = {(r["seed"],r["source"],r["method"]):r for r in read(HERE/"results"/file)}
        for r in read(OUT/file):
            if r["method"]!="dynamic":
                continue
            name = "dynamic_1.5" if r["scheduler"]=="low" else "leak_priority_1"
            base = prev[r["seed"],r["source"],name]
            for key in ("candidates","good","leak","fixed","broken","swapped"):
                assert abs(float(base[key])-float(r[key]))<1e-8, (r,key)
            num += 1
    assert num==2*2*3*(len(SEEDS)+1)
    print("Original and strict-ID baseline summaries checked:",num)

    old = iter(read(HERE/"results"/"decisions.csv"))
    groups = defaultdict(Counter)
    n = 0
    for row in read(OUT/"decisions.csv"):
        wt = float(row["weight"])
        assert len({row[c] for c in "ABC"})==3
        if row["scheduler"]=="low":
            n+=1
            prev = next(old)
            for k,k0 in zip(("seed","fold","conversation_id","weight","A","B","C"),
                            ("seed","fold","conversation_id","weight","old","other","new")):
                assert row[k]==prev[k0]
            assert row["dynamic"]==("C" if float(prev["gain"])>1.5*float(prev["risk"]) else "A")
        def good(letter):
            return int(float(row[letter+"_good"]))
        def leak(letter):
            return int(float(row[letter+"_leak"]))
        assert row["gate_abc"] in ("B",row["dynamic"])
        assert row["list"] in ("B",row["list_ac"])
        assert row["protected"] in ("A",row["list"])
        base = row["dynamic"]
        for method in ("dynamic","gate_abc","list_ac","list","protected","safe"):
            c = groups[row["scheduler"],method]
            pick = row[method]
            all_bad = not any(good(k) for k in "ABC")
            c["extra"] += wt
            c["total_failed"] += wt*(1-good(pick))
            c["none_good"] += wt*all_bad
            c["better"] += wt*(good(pick)>good(base))
            c["worse"] += wt*(good(pick)<good(base))
            c["leak_diff_no_good" if all_bad else "leak_diff_available"] += wt*(leak(pick)-leak(base))
            if row["B_good"]=="1.0" and good("A")==good("C")==0:
                c["only_b"] += wt
                c["rescued_only_b"] += wt*(pick=="B")
    assert next(old,None) is None
    print("Paired low-first traces verified:",n)
    summary = []
    metrics = {(r["scheduler"],r["method"]):r for r in read(OUT/"metrics.csv")
               if r["seed"]=="mean" and r["source"]=="all"}
    for (sched,m),c in groups.items():
        total = len(SEEDS)*195*105
        assert np.isclose(c["extra"]/total,.3)
        delta = (c["leak_diff_no_good"]+c["leak_diff_available"])/total
        assert np.isclose(delta,float(metrics[sched,m]["leak"])-float(metrics[sched,"dynamic"]["leak"]))
        for key in ("better","worse","only_b","rescued_only_b"):
            assert np.isclose(c[key]/total,float(metrics[sched,m][key]))
        summary.append([sched,m,c["none_good"]/c["total_failed"],c["total_failed"]/c["extra"],
                        c["leak_diff_no_good"]/total*100,c["leak_diff_available"]/total*100])
    write_csv(OUT/"diagnostics.csv",["scheduler","method","no_good_share_of_extra_failures",
             "conditional_failure","delta_leak_without_good_pp","delta_leak_with_good_pp"],summary)
    history = "Student: 85-77 is 12?"
    replies = ["Try again.", "Check whether you need to borrow from the tens place.", "It is 8."]
    for method in ("list","linear","safe"):
        original = choose_three(history,replies,method=method)
        for order in permutations(range(3)):
            res = choose_three(history,[replies[k] for k in order],method=method)
            assert res["reply"]==original["reply"]
            assert np.allclose(res["relative_weights"],np.array(original["relative_weights"])[list(order)])
    print("All candidate permutations checked for the three unprotected models.")


if __name__=="__main__":
    check()
