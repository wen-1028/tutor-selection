"""Exploratory grouped cross-validation. Reuse frozen scorers and paired outputs."""
from guided import *
from evaluate import exact
from compare_guided import collect
import random

def main():
    data=csvrows(GUIDED/'cases.csv')
    base=csvrows(OUT/'cases.csv')
    assert len(data)==len(base)==48 and all(d['case']==b['case'] for d,b in zip(data,base))
    assert len({r['case'] for r in base})==48
    scorer=load(OUT/'scorer.json');model=load(OUT/'selector.json')
    X=np.stack([design(np.stack([features(scorer,d['history'],d[k]) for k in 'AB']),
                       [d['A'],d['B']],d['route'],model['defects']) for d in base])
    np.testing.assert_allclose(X[:,4:8],[[float(d[k]) for k in DEFECTS] for d in base])
    metrics=['all_fail','final_good','final_leak','lost','rescue','use_c','miss','c_good','tokens']
    ordinary,guided=[np.array([[int(d[a+k]) for k in metrics] for d in data]) for a in ['ordinary_','']]
    diff=guided-ordinary
    Y=diff[:,:4]
    # Positive outcomes include fixing the pool, fixing the selected reply and
    # preventing leakage. Additional cost when a good A is displaced.
    weights=np.array([-1.,1.,-.5,-.5])
    flags=[];details=[]
    for seed in [42,17,73,101,2026]:
        rng=random.Random(seed)
        folds=np.full(48,-1)
        for route in ROUTES:
            idx=[i for i,d in enumerate(base) if d['route']==route]
            rng.shuffle(idx);folds[idx]=np.arange(12)%4
        assert np.all(np.bincount(folds)==12)
        delta=np.zeros((48,4))
        for f in range(4):
            tr=folds!=f
            m=fit_ridge(X[tr],Y[tr],list(range(X.shape[1])))
            for j in np.flatnonzero(~tr):
                delta[j]=predict(X[j],m)
        for name,w in [('risk',weights),('no_extra_cost',np.array([-1.,1.,-.5,0.]))]:
            scores=delta@w
            on=scores>.05
            out=np.where(on[:,None],guided,ordinary)
            flags.append(dict(seed=seed,version=name,guided=int(on.sum()),**dict(zip(metrics,out.sum(0)))))
            for i,d in enumerate(data):
                details.append(dict(case=d['case'],seed=seed,fold=folds[i],version=name,score=scores[i],
                                    guided=int(on[i]),**dict(zip(metrics,out[i]))))
    write(GUIDED/'cv_totals.csv',flags)
    write(GUIDED/'cv_predictions.csv',details)
    # For new queries only. This fit is not used to report cross-validation.
    demo=fit_ridge(X,Y,list(range(X.shape[1])))
    dump(GUIDED/'demo_model.json',dict(weights=weights.tolist(),threshold=.05,ridge=demo,features=NAMES,
                                       targets=metrics[:4]))
    # Check each paired join and the two strategies used in the supplementary experiment.
    original={d['case']:d for d in jsonrows(OUT/'prompts.jsonl')}
    generated=collect()
    for d,b in zip(data,base):
        p=d['case']
        assert (float(b['neither_good'])>=.60)==bool(int(d['activate']))
        assert generated[p]['reply']==d['reply']
        assert json.loads(original[p]['control'].split('\n',1)[1])['dialogue']==b['history']
        assert int(d['all_fail'])+int(d['miss'])+int(d['final_good'])==1
    for r in csvrows(GUIDED/'totals.csv'):
        if r['mode']!='primary' or r['policy']=='random_expected':continue
        actual={'ordinary':ordinary,'guided_all':guided,'guided_select':np.where(np.array([int(d['activate']) for d in data])[:,None],guided,ordinary)}[r['policy']]
        assert all(int(r[k])==v for k,v in zip(metrics,actual.sum(0)))
if __name__=='__main__':main()
