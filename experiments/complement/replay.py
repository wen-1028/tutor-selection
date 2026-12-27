"""Recover the five original training folds and rank fresh C replies without grading them."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from generate import DIR, PROMPTS, sha
sys.path.insert(0,str(DIR.parent))
import budget_pilot as bp
from auxiliary import dataset,score_all,features,build_rankers,routes,COLUMNS
from experiment import cross_fitted_folds,pair_indices,allocate,BUDGET,write_csv
from rerank import gate_choice,gate_scores

OUT=DIR/"results"
MANIFEST=PROMPTS.with_name("pilot_cases.csv")
ARMS=("control","treatment")
METHODS=("initial","score","dynamic","gate_abc","list","safe")

def csvrows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def jsonrows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def prepare(path,out=OUT):
    rows=bp.load(path)
    data=dataset(rows)
    _,labels,_=data
    cases=csvrows(MANIFEST)
    reference={r["conversation_id"]:i for i,r in enumerate(rows)}
    prompts={r["case"]:r for r in jsonrows(PROMPTS)}
    assert len({bp.group(rows[reference[c["conversation_id"]]]) for c in cases})==40
    assert len(cases)==len(prompts)==40
    for f,train,test,inside,x in cross_fitted_folds(rows,data,42,score_fn=score_all):
        train_idx=(7*train[:,None]+np.arange(7)).ravel().tolist()
        test_idx=(7*test[:,None]+np.arange(7)).ravel().tolist()
        state={}
        frozen=score_all(train_idx,test_idx,*data,42,state)
        np.testing.assert_allclose(frozen[test_idx],x[test_idx])
        assert not set(train_idx)&set(test_idx)
        rankers=build_rankers(inside,train,labels)
        a,b=pair_indices(test,x)
        priority=allocate(x[a,1]-x[a,0],BUDGET)
        lookup={(i,j):u for i,j,u in zip(a,b,priority)}
        for case in cases:
            if int(case["fold"])!=f:continue
            d=reference[case["conversation_id"]]
            assert d in test and d not in train
            row=rows[d]
            ids=[7*d+bp.NAMES.index(case[t]) for t in ("A","B")]
            assert lookup[tuple(ids)]==1
            prompt=prompts[case["case"]]
            ctx=json.loads(prompt["control"].split("\n",1)[1])
            assert ctx==json.loads(prompt["treatment"].split("\n",1)[1])
            assert ctx['dialogue']==row["conversation_history"]
            assert ctx["previous_drafts"]==[row["anno_llm_responses"][case[t]]["response"] for t in ("A","B")]
            assert routes(x[ids][None],state['cut'])[0]==case['route']
            for i,t in zip(ids,ctx["previous_drafts"]):
                np.testing.assert_allclose(x[i],features(state,ctx['dialogue'],t))
            yield case,ctx,state,rankers,x[ids],labels[ids],prompt

def main(path):
    new={(r['case'],r['arm']):r for r in jsonrows(OUT/'generated.jsonl')}
    assert len(new)==80 and sha(PROMPTS)==json.loads((OUT/"config.json").read_text())["prompts"]
    choices=[]
    scores=[]
    for c,ctx,state,(gate,rank,safe),ab,labels,prompt in prepare(path):
        for arm in ARMS:
            r=new[c['case'],arm]
            assert r['prompt_sha']==hashlib.sha256(prompt[arm].encode()).hexdigest()
            x=np.vstack((ab,features(state,ctx["dialogue"],r['reply'])))[None,:,:]
            u=gate_scores(gate,x)
            pick=[0,int(np.argmax(x[0,:,0])),2 if u[0,2]>0 else 0,
                  int(gate_choice(u)[0]),int(rank.scores(x)[0].argmax()),int(safe.scores(x)[0].argmax())]
            choices.append([c['case'],arm,c["fold"],c["source"],c["route"],
                            *labels[:,0],*labels[:,1],*("ABC"[i] for i in pick)])
            for j,cand in enumerate('ABC'):
                scores.append([c['case'],arm,cand,*x[0,j],u[0,j],
                               rank.scores(x)[0,j],safe.scores(x)[0,j]])
    assert len(choices)==80
    write_csv(OUT/"choices.csv",["case","arm","fold","source","route","A_good","B_good","A_leak","B_leak",*METHODS],sorted(choices))
    write_csv(OUT/"scores.csv",["case","arm","candidate",*COLUMNS,"risk_utility","list_score","safe_score"],sorted(scores))
    print("Frozen fold checks passed. Ranked",len(choices),"triples.")
if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
