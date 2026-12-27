"""Paired group CV of auxiliary feedback classifiers, routing and reply ranking."""
import argparse
from pathlib import Path
import numpy as np
import budget_pilot as pilot
from experiment import SEEDS, BUDGET, allocate, cross_fitted_folds, pair_indices, expand, write_csv
from rerank import gate_choice, gate_scores
from auxiliary import (COLUMNS, OUT, VARIANTS, TASKS, dataset, score_all, build_rankers,
                       export_model, routes)

METRICS = ("candidates","good","leak","fixed","broken","swapped","identified","located","all_five")
SOURCES = ("all","MathDial","Bridge")


def binary(truth,pred):
    tp,fn,fp,tn = np.bincount((2*truth+pred).astype(int),minlength=4)[::-1]
    return [(tp+tn)/len(truth), tp/max(1,2*tp+fp+fn)+tn/max(1,2*tn+fp+fn),
            tn/max(1,tn+fp),tp/max(1,tp+fn),tp,fn,fp,tn]


def diagnostics(rows,y,oof,thresholds,seed):
    stats = []
    for src in SOURCES:
        mask = np.repeat([src=="all" or r["Data"]==src for r in rows],7)
        for j,name in enumerate(TASKS):
            truth = y[mask,3+j]
            s = oof[mask,9+j]
            for policy,pred in [("always_yes",np.ones(len(s))),("half",s>=.5),
                                ("train_prior",s>=thresholds[mask,j])]:
                stats.append([seed,src,name,policy,*binary(truth,pred)])
    return stats


def evaluate(rows,data,seed,out=None):
    _,y,_ = data
    oof = np.full((len(y),len(COLUMNS)),np.nan)
    thresholds = np.zeros((len(y),2))
    metrics,trace,route_rows = {},[],[]
    truth = np.column_stack((y[:,0:2],y[:,3:5],y[:,0]*y[:,3]*y[:,4]))
    for f,train,test,inner,x in cross_fitted_folds(rows,data,seed,score_fn=score_all):
        assert np.all(np.isnan(inner.reshape(len(rows),7,-1)[test]))
        tr,te = [7*d[:,None]+np.arange(7) for d in (train,test)]
        oof[te] = x[te]
        cut = y[tr,3:5].mean(axis=(0,1))
        thresholds[te] = cut
        a,b = pair_indices(test,x)
        ab = np.column_stack((a,b))
        # All variants keep the same initial selection and pre-C scheduling.
        schedule = {"low":allocate(-x[a,0],BUDGET),"leak":allocate(x[a,1]-x[a,0],BUDGET)}
        route = routes(x[ab],cut)
        for i in range(len(a)):
            row = rows[a[i]//7]
            route_rows.append([seed,f,row["conversation_id"],row["Data"],pilot.NAMES[a[i]%7],
                        pilot.NAMES[b[i]%7],schedule["low"][i],schedule["leak"][i],route[i],
                        *x[ab[i],9:].max(axis=0),*y[ab[i],3:5].max(axis=0),
                        y[ab[i],0].max(),y[ab[i],1].min()])
        old,new = expand(a,test)
        idx = np.column_stack([old,np.repeat(b,5),new])
        picks = {}
        for variant,extra in VARIANTS.items():
            cols = [*range(9),*extra]
            gate,rank,safe = build_rankers(inner[:,cols],train,y)
            feats = x[:,cols][idx]
            u = gate_scores(gate,feats)
            policies = {"dynamic":np.where(u[:,2]>0,2,0),"gate_abc":gate_choice(u),
                        "list":rank.scores(feats).argmax(axis=1),"safe":safe.scores(feats).argmax(axis=1)}
            for name,pick in policies.items():
                chosen = idx[np.arange(len(idx)),pick]
                picks[name+"_"+variant] = pick
                delta = truth[chosen]-truth[old]
                for sched,weights in schedule.items():
                    w = np.repeat(weights,5)
                    values = truth[old]+w[:,None]*delta
                    scores = np.column_stack((2+w,values[:,:2],w*(delta[:,0]>0),w*(delta[:,0]<0),
                                             w*(pick!=0),values[:,2:]))
                    arr = scores.reshape(len(test),105,-1).mean(axis=1)
                    assert np.allclose(arr[:,1]-arr[:,3]+arr[:,4],y[a,0].reshape(-1,21).mean(axis=1))
                    assert np.isclose(arr[:,0].mean(),2+BUDGET)
                    key = (sched,name,variant)
                    if key not in metrics:
                        metrics[key] = np.zeros((len(rows),len(METRICS)))
                    metrics[key][test] = arr
        for sched,weights in schedule.items():
            for k in np.flatnonzero(np.repeat(weights,5)):
                row = rows[old[k]//7]
                trace.append([seed,f,sched,row["conversation_id"],row["Data"],weights[k//5],
                             *(pilot.NAMES[t%7] for t in idx[k]),*y[idx[k],0],*y[idx[k],1],
                             *("ABC"[p[k]] for p in picks.values())])
    assert np.all(np.isfinite(oof))
    if out:
        export_model(out/"model.json",data,oof,seed)
    heads = diagnostics(rows,y,oof,thresholds,seed)
    predicted = [[seed,rows[k//7]["conversation_id"],rows[k//7]["Data"],pilot.NAMES[k%7],
                  *y[k,3:5],*oof[k,9:11],*thresholds[k]] for k in range(len(y))]
    return metrics,heads,trace,list(picks),route_rows,predicted


def report(rows,runs,out):
    avg = {k:np.mean([r[k] for r in runs.values()],axis=0) for k in next(iter(runs.values()))}
    table = []
    for seed,run in [*runs.items(),("mean",avg)]:
        for src in SOURCES:
            mask = [src=="all" or row["Data"]==src for row in rows]
            for key,v in run.items():
                table.append([seed,src,*key,*v[mask].mean(axis=0)])
    write_csv(out/"metrics.csv",["seed","source","scheduler","method","features",*METRICS],table)
    _,gid = np.unique([pilot.group(row) for row in rows],return_inverse=True)
    n = int(gid.max()+1)
    w = np.random.default_rng(222).multinomial(n,np.full(n,1/n),size=5000)[:,gid]
    w = w/w.sum(axis=1,keepdims=True)
    ci = []
    for key,v in avg.items():
        if key[-1]=="base":
            continue
        ref = (*key[:2],"base")
        diff = (v-avg[ref])*100
        bounds = np.quantile(w@diff,[.025,.975],axis=0)
        for j,k in enumerate(METRICS[1:],1):
            ds = [(r[key][:,j]-r[ref][:,j]).mean()*100 for r in runs.values()]
            ci.append([*key,k,diff[:,j].mean(),*bounds[:,j],min(ds),max(ds)])
    write_csv(out/"paired.csv",["scheduler","method","features","metric","delta_pp","lower","upper",
                               "min_seed","max_seed"],ci)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file",nargs="?")
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--drop-duplicates",action="store_true")
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    rows = pilot.load(args.file,args.drop_duplicates)
    data = dataset(rows)
    runs,stats,traces,pairs,heads = {},[],[],[],[]
    for seed in args.seeds:
        print("seed",seed,flush=True)
        runs[seed],s,t,names,r,h = evaluate(rows,data,seed,out if seed==args.seeds[0] else None)
        stats.extend(s)
        traces.extend(t)
        pairs.extend(r)
        heads.extend(h)
    report(rows,runs,out)
    write_csv(out/"classifiers.csv",["seed","source","task","rule","accuracy","macro_f1",
                             "negative_recall","positive_recall","tp","fn","fp","tn"],stats)
    write_csv(out/"predictions.csv",["seed","conversation_id","source","tutor","id","loc",
                             "id_score","loc_score","id_cut","loc_cut"],heads)
    write_csv(out/"decisions.csv",["seed","fold","scheduler","conversation_id","source","weight",
                     "A","B","C","A_good","B_good","C_good","A_leak","B_leak","C_leak",*names],traces)
    write_csv(out/"pairs.csv",["seed","fold","conversation_id","source","A","B","low","leak","route",
              "best_id_score","best_loc_score","has_id","has_loc","has_good","both_leak"],pairs)


if __name__=="__main__":
    main()
