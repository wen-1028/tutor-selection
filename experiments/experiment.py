"""Grouped, cross-fitted evaluation of AI tutor replacement policies."""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import budget_pilot as pilot
from replacement import Replacement, stage_one, context_features, evaluate_saved

SEEDS = [42,17,73,101,2026]
BUDGET = .30
METRICS = ["candidates","good","leak","fixed","broken","swapped"]
PAIRS = np.array(list(itertools.combinations(range(7),2)))
UNSEEN = np.array([[k for k in range(7) if k not in pair] for pair in PAIRS])


def allocate(priority, fraction):
    """Expected inclusion weights under a fixed within-batch quota, splitting ties."""
    if fraction in (0,1):
        return np.full(len(priority),float(fraction))
    n = fraction*len(priority)
    cut = np.sort(priority)[::-1][int(n)]
    w = (priority>cut).astype(float)
    w[priority==cut] = (n-w.sum())/np.sum(priority==cut)
    assert np.isclose(w.mean(),fraction)
    return w


def pair_indices(docs, scores):
    ids = (7*docs[:,None,None]+PAIRS).reshape(-1,2)
    a,b = ids.T
    keep = scores[a,0]>=scores[b,0]
    return np.where(keep,a,b),np.where(keep,b,a)


def expand(old,docs):
    return np.repeat(old,5),(7*docs[:,None,None]+UNSEEN).ravel()


def train_gate(x,docs,y,columns):
    a,_ = pair_indices(docs,x)
    old,new = expand(a,docs)
    assert np.all(np.isfinite(x[old])) and np.all(np.isfinite(x[new]))
    # 21 starting pairs x 5 possible new replies. One dialogue has total weight 1.
    weight = np.full(len(old),1/105)
    return Replacement().fit(x[old,:columns],x[new,:columns],y[new,0]-y[old,0],weight)


def extract(rows):
    replies = [r["anno_llm_responses"][name] for r in rows for name in pilot.NAMES]
    def outcome(reply):
        a = reply["annotation"]
        usable = a["Providing_Guidance"]=="Yes" and a["Actionability"]=="Yes"
        return (*pilot.label(reply), int(usable))
    y = np.array(list(map(outcome,replies)),dtype=float)
    words = [pilot.tokens(r["response"]) for r in replies]
    ctx = np.array([context_features(rows[i//7]["conversation_history"],r["response"])
                    for i,r in enumerate(replies)])
    return words,y,ctx


def cross_fitted_folds(rows,data,seed,score_fn=stage_one):
    """Yield train/test documents and their inner/outer held-out reply scores."""
    words,y,ctx = data
    folds = np.array(pilot.split(rows,seed))
    assert len({(pilot.group(r),f) for r,f in zip(rows,folds)})==len(set(map(pilot.group,rows)))
    # A model excluding folds f and g can supply inner scores for g when f
    # is the test fold and vice versa. All features and vocabularies re-fit.
    def fit(excluded):
        mask = np.repeat(np.isin(folds,excluded),7)
        return score_fn(np.flatnonzero(~mask).tolist(),np.flatnonzero(mask).tolist(),
                         words,y,ctx,seed)
    inner = {fg:fit(fg) for fg in itertools.combinations(range(5),2)}
    for f in range(5):
        test,train = np.flatnonzero(folds==f),np.flatnonzero(folds!=f)
        x = fit([f])
        inside = np.full_like(x,np.nan)
        for g in range(5):
            if g!=f:
                idx = np.repeat(folds==g,7)
                inside[idx] = inner[tuple(sorted((f,g)))][idx]
        assert np.isnan(inside[np.repeat(folds==f,7)]).all()
        yield f,train,test,inside,x


def evaluate(rows,data,seed,out,save_model=False):
    words,y,ctx = data
    full_oof = np.full((len(y),9),np.nan)
    results = {}
    records = []
    for f,train,test,inside,x in cross_fitted_folds(rows,data,seed):
        full_oof[7*test[:,None]+np.arange(7)] = x[7*test[:,None]+np.arange(7)]
        a,b = pair_indices(test,x)
        top,second = x[a,0],x[b,0]
        # The scheduler uses only the two observed replies.
        low = allocate(-top,BUDGET)
        gap = allocate(second-top,BUDGET)
        old,new = expand(a,test)
        diff = x[new,0]-x[old,0]
        delta = y[new,0]-y[old,0]
        leakdiff = y[new,1]-y[old,1]

        def put(name,values):
            if name not in results:
                results[name] = np.zeros((len(rows),len(METRICS)))
            results[name][test] = values

        def policy(name,allocation,decision):
            u = np.broadcast_to(allocation,top.shape)
            w = np.repeat(u,5)*decision
            values = np.column_stack([2+np.repeat(u,5),y[old,0]+w*delta,
                    y[old,1]+w*leakdiff,w*(delta==1),w*(delta==-1),w])
            v = values.reshape(len(test),105,-1).mean(axis=1)
            assert np.allclose(v[:,1]-v[:,3]+v[:,4],y[a,0].reshape(-1,21).mean(axis=1))
            put(name,v)

        def baseline(name,cost,quality):
            # No replacement stage, so transitions are undefined.
            v = np.full((len(test),6),np.nan)
            v[:,0] = cost
            v[:,1:3] = quality.reshape(len(test),-1,2).mean(axis=1)
            put(name,v)
        rank = y.reshape(-1,7,3)[train].mean(axis=0)
        baseline("free_good",1,y[7*test+rank[:,0].argmax(),:2])
        baseline("free_cautious",1,y[7*test+(rank[:,0]-rank[:,1]).argmax(),:2])
        i,j = np.minimum(a,b),np.maximum(a,b)
        baseline("pair_source",2,y[np.where(rank[i%7,0]>=rank[j%7,0],i,j),:2])
        baseline("pair_random",2,(y[i,:2]+y[j,:2])/2)
        q = ctx[i,0]-ctx[j,0]
        baseline("pair_question",2,(y[i,:2]*(1+q[:,None])+y[j,:2]*(1-q[:,None]))/2)
        policy("two",0,diff>0)
        policy("random30",BUDGET,diff>0)
        policy("gap30",gap,diff>0)
        policy("low30",low,diff>0)
        policy("margin10",low,diff>.10)
        policy("three",1,diff>0)
        for columns,name in [(1,"gate_score"),(3,"gate_scores3"),(9,"dynamic")]:
            gate = train_gate(inside,train,y,columns)
            gain,risk = gate.predict(x[old,:columns],x[new,:columns])
            policy(name,low,gain>risk)
        for alpha in (1.25,1.5,2.0):
            policy(f"dynamic_{alpha:g}",low,gain>alpha*risk)
        # Exploratory scheduler: the initial reply is unchanged. Only eligibility
        # for a third reply is changed, before observing that reply.
        for beta in (.5,1.0):
            leak_priority = allocate(-top+beta*x[a,1],BUDGET)
            policy(f"leak_priority_{beta:g}",leak_priority,gain>1.5*risk)
        # Matched replacement volume relative to the fixed margin rule,
        # using only model predictions within the scheduled batch.
        active = np.repeat(low,5)
        priority = gain-risk
        order = np.argsort(-priority,kind="stable")
        quota = np.sum(active*(diff>.10))
        before = np.cumsum(active[order])-active[order]
        swap = np.zeros(len(old))
        swap[order] = np.clip((quota-before)/np.maximum(active[order],1e-12),0,1)
        assert np.isclose(swap@active,quota)
        policy("dynamic_matched",low,swap)
        for k in np.flatnonzero(active):
            d = int(old[k]//7)
            records.append([seed,f,rows[d]["conversation_id"],rows[d]["Data"],
                pilot.NAMES[old[k]%7],pilot.NAMES[b[k//5]%7],pilot.NAMES[new[k]%7],
                active[k],x[old[k],0],x[new[k],0],gain[k],risk[k],*y[old[k],:2],*y[new[k],:2],
                y[b[k//5],0]])
    if save_model:
        # Refit only after evaluation. This export never generates test predictions.
        scorers = []
        stage_one(list(range(len(y))),[],words,y,ctx,seed,scorers)
        model = train_gate(full_oof,np.arange(len(rows)),y,9)
        model.save(out/"demo_model.json",scorers)
        check = stage_one(list(range(len(y))),[0,1],words,y,ctx,seed)
        expected = model.predict(check[:1],check[1:2])
        pred = evaluate_saved(out/"demo_model.json",rows[0]["conversation_history"],
                          *(rows[0]["anno_llm_responses"][n]["response"] for n in pilot.NAMES[:2]))
        assert np.allclose([pred["gain"],pred["risk"]],np.ravel(expected))
    return results,records


def write_csv(path,header,records):
    with path.open("w",encoding="utf8",newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for row in records:
            w.writerow(["" if isinstance(x,float) and np.isnan(x) else
                        round(x,9) if isinstance(x,float) else x for x in row])


def report(rows,runs,out):
    means = {n:np.mean([r[n] for r in runs.values()],axis=0) for n in next(iter(runs.values()))}
    table = []
    for seed,r in [(k,v) for k,v in runs.items()]+[("mean",means)]:
        for src in ("all","MathDial","Bridge"):
            mask = [src=="all" or src==s["Data"] for s in rows]
            for name,vals in r.items():
                scores = vals[mask].mean(axis=0)
                table.append([seed,src,name,*scores])
                if seed=="mean" and src=="all":
                    print(f"{name:18s}", *(f"{x:.3f}" for x in scores))
    write_csv(out/"metrics.csv",["seed","source","method",*METRICS],table)
    # Paired group bootstrap, after averaging predictions across repeated seeds.
    _,gid = np.unique([pilot.group(r) for r in rows],return_inverse=True)
    n = int(gid.max()+1)
    counts = np.random.default_rng(222).multinomial(n,np.full(n,1/n),size=5000)[:,gid]
    counts = counts/counts.sum(axis=1,keepdims=True)
    intervals = []
    for ref in ["low30","margin10","dynamic_1.5"]:
        compare = (["leak_priority_0.5","leak_priority_1"] if ref=="dynamic_1.5" else
                   ["dynamic","dynamic_1.25","dynamic_1.5","dynamic_2","dynamic_matched",
                    "gate_score","gate_scores3"])
        for name in compare:
            delta = (means[name]-means[ref])*100
            ci = np.quantile(counts@delta,[.025,.975],axis=0)
            for j,k in enumerate(METRICS[1:],1):
                diffs = [(r[name][:,j]-r[ref][:,j]).mean()*100 for r in runs.values()]
                intervals.append([name,ref,k,delta[:,j].mean(),*ci[:,j],min(diffs),max(diffs)])
    write_csv(out/"paired.csv",["method","ref","metric","diff_pp","lower","upper","min_seed","max_seed"],intervals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("file",nargs="?")
    p.add_argument("--out",type=Path,default=Path(__file__).parent/"results")
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    p.add_argument("--drop-duplicates",action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    rows = pilot.load(args.file,args.drop_duplicates)
    data = extract(rows)
    results,decisions = {},[]
    for seed in args.seeds:
        print("seed",seed,flush=True)
        results[seed],log = evaluate(rows,data,seed,args.out,seed==args.seeds[0])
        decisions.extend(log)
    report(rows,results,args.out)
    write_csv(args.out/"decisions.csv",["seed","fold","conversation_id","source","old","other",
        "new","weight","old_score","new_score","gain","risk","old_good","old_leak","new_good","new_leak",
        "other_good"],decisions)


if __name__=="__main__":
    main()
