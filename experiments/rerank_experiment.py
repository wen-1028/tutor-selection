"""Paired evaluation with the exact same OOF scores and batch budgets as experiment.py."""
import argparse
import json
from pathlib import Path

import numpy as np

import budget_pilot as pilot
from experiment import (SEEDS, BUDGET, extract, cross_fitted_folds, train_gate, pair_indices,
                        expand, allocate, write_csv)
from replacement import stage_one, FEATURES
from rerank import ListRanker, choose_three, protect_first, gate_scores, gate_choice

OUT = Path(__file__).parent/"rerank_results"
METRICS = ("candidates","good","leak","fixed","broken","swapped","picked_b","only_b",
           "rescued_only_b","better","worse","better_b","worse_b","no_good")
RANKERS = {"linear":(False,False), "list":(True,False), "safe":(True,True)}
REF = "dynamic"


def choices(x,idx,gate,rankers):
    """No test labels. Rows of idx are A=initial winner, B=runner-up, C=extra."""
    triples = x[idx]
    a,_,c = triples.transpose(1,0,2)
    utilities = gate_scores(gate,triples)
    dynamic = np.where(utilities[:,2]>0,2,0)
    # Unchanged A/C tie-breaking for the control with B reinstated.
    out = {REF:dynamic, "margin10":np.where(c[:,0]-a[:,0]>.1,2,0),
           "gate_abc":gate_choice(utilities)}
    for name,model in rankers.items():
        scores = model.scores(triples)
        if name=="list":
            # Same three visible features, but B is not eligible in this control.
            out["list_ac"] = np.where(scores[:,2]>scores[:,0],2,0)
            out["protected"] = protect_first(scores).argmax(axis=1)
        out[name] = scores.argmax(axis=1)
    return out


def evaluate(rows,data,seed,export):
    words,y,ctx = data
    results,trace = {},[]
    oof = np.full((len(y),len(FEATURES)),np.nan)
    for f,train,test,inside,x in cross_fitted_folds(rows,data,seed):
        ii = test[:,None]*7+np.arange(7)
        oof[ii] = x[ii]
        gate = train_gate(inside,train,y,len(FEATURES))
        rankers = {name:ListRanker(*config).fit(inside,train,y) for name,config in RANKERS.items()}
        a,b = pair_indices(test,x)
        # No candidate C is used in the decision to allocate a third reply.
        allocations = {"low":allocate(-x[a,0],BUDGET),
                       "leak":allocate(x[a,1]-x[a,0],BUDGET)}
        old,extra = expand(a,test)
        idx = np.column_stack([old,np.repeat(b,5),extra])
        picks = choices(x,idx,gate,rankers)
        z = np.arange(len(idx))
        ref_good = y[idx[z,picks[REF]],0]
        init = y[old,0]
        only_b = np.all(y[idx,0]==[0,1,0],axis=1)
        none_good = y[idx,0].sum(axis=1)==0
        for schedule,allocation in allocations.items():
            w = np.repeat(allocation,5)
            for name,pick in picks.items():
                chosen = idx[z,pick]
                good = y[chosen,0]
                leak = y[chosen,1]
                delta = good-init
                better,worse = (good>ref_good),(good<ref_good)
                values = np.column_stack([2+w,init+w*delta,y[old,1]+w*(leak-y[old,1]),
                    w*(delta>0),w*(delta<0),w*(pick!=0),w*(pick==1),w*only_b,
                    w*only_b*(pick==1),w*better,w*worse,w*better*(pick==1),w*worse*(pick==1),
                    w*none_good])
                values = values.reshape(len(test),105,-1).mean(axis=1)
                key = (schedule,name)
                if key not in results:
                    results[key] = np.zeros((len(rows),len(METRICS)))
                results[key][test] = values
                assert np.allclose(values[:,1]-values[:,3]+values[:,4],
                                   init.reshape(len(test),105).mean(axis=1))
                assert np.isclose(values[:,0].mean(),2+BUDGET)
            for k in np.flatnonzero(w):
                r = rows[old[k]//7]
                trace.append([seed,f,schedule,r["conversation_id"],r["Data"],w[k],
                    *(pilot.NAMES[t%7] for t in idx[k]),*y[idx[k],0],*y[idx[k],1],
                    *("ABC"[p[k]] for p in picks.values())])
    for (sched,name),v in results.items():
        assert np.allclose(v[:,1]-results[sched,REF][:,1],v[:,9]-v[:,10])
    if export:
        # Independent export for interactive use. Never read for CV.
        models = {n:ListRanker(*args).fit(oof,np.arange(len(rows)),y).state()
                  for n,args in RANKERS.items()}
        scorers = []
        stage_one(list(range(len(y))),[],words,y,ctx,seed,scorers)
        gate = train_gate(oof,np.arange(len(rows)),y,len(FEATURES))
        gate_state = {key:getattr(gate,key).tolist() for key in ("center","scale","coef")}
        export.write_text(json.dumps(dict(features=FEATURES,scorers=scorers,models=models,gate=gate_state)),
                          encoding="utf8")
        texts = [rows[0]["anno_llm_responses"][n]["response"] for n in pilot.NAMES[:3]]
        for name in models:
            res = choose_three(rows[0]["conversation_history"],texts,export,name)
            assert np.isclose(sum(res["relative_weights"]),1)
    return results,trace,list(picks)


def report(rows,runs,out):
    avg = {key:np.mean([r[key] for r in runs.values()],axis=0)
           for key in next(iter(runs.values()))}
    _,gid = np.unique([pilot.group(r) for r in rows],return_inverse=True)
    n = int(gid.max()+1)
    weights = np.random.default_rng(222).multinomial(n,np.full(n,1/n),size=5000)[:,gid]
    weights = weights/weights.sum(axis=1,keepdims=True)
    table = []
    for s,r in [*runs.items(),("mean",avg)]:
        for src in ("all","MathDial","Bridge"):
            mask = [src=="all" or row["Data"]==src for row in rows]
            for (schedule,name),v in r.items():
                m = v[mask].mean(axis=0)
                table.append([s,src,schedule,name,*m,m[8]/m[7] if m[7] else np.nan])
                if s=="mean" and src=="all":
                    print(schedule,name," ".join(f"{t*100:.3f}" for t in m[1:11]))
    write_csv(out/"metrics.csv",["seed","source","scheduler","method",*METRICS,"only_b_recall"],table)
    ci = []
    for (schedule,name),v in avg.items():
        if name==REF:
            continue
        controls = [REF]+(["list_ac","linear"] if name=="list" else ["list"] if name in ("safe","protected") else [])
        for ref in controls:
            diff = (v-avg[schedule,ref])*100
            bounds = np.quantile(weights@diff,[.025,.975],axis=0)
            for j,k in enumerate(METRICS[1:6],1):
                ds = [(r[schedule,name][:,j]-r[schedule,ref][:,j]).mean()*100 for r in runs.values()]
                ci.append([schedule,name,ref,k,diff[:,j].mean(),*bounds[:,j],min(ds),max(ds)])
    write_csv(out/"paired.csv",["scheduler","method","ref","metric","delta_pp","lower","upper",
              "min_seed","max_seed"],ci)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file",nargs="?")
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--drop-duplicates",action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows = pilot.load(args.file,args.drop_duplicates)
    data = extract(rows)
    runs,trace = {},[]
    for seed in args.seeds:
        print("seed",seed,flush=True)
        export = args.out/"model.json" if seed==args.seeds[0] else None
        runs[seed],t,names = evaluate(rows,data,seed,export)
        trace.extend(t)
    report(rows,runs,args.out)
    write_csv(args.out/"decisions.csv",["seed","fold","scheduler","conversation_id","source","weight",
        "A","B","C","A_good","B_good","C_good","A_leak","B_leak","C_leak",*names],trace)


if __name__=="__main__":
    main()
