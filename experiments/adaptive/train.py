"""Old paired generations only. Fresh outcomes are not read here."""
from selector import *
from split import split
from experiment import cross_fitted_folds

def normalized(t):
    return ' '.join(t.split())

def grade_c(reply,code,drafts,truth,mode):
    if mode=='primary':
        for k,d in enumerate(drafts):
            if normalized(reply)==normalized(d):return truth[k]
    return [int(code[0] in ('GP' if mode=='relaxed' else 'G') and 'L' not in code),int('L' in code)]

def fit(path):
    rows,_=split(path)
    data=dataset(rows)
    y=data[1]
    index={r['conversation_id']:i for i,r in enumerate(rows)}
    old=csvrows(MANIFEST)
    reviews={(r['case'],r['key']):r for r in csvrows(OLD/'results/reviews.csv')}
    old_prompts={p['case']:p for p in jsonrows(OLD.parent/'aux_results/paired_prompts.jsonl')}
    full=np.full((len(y),11),np.nan)
    training=[]
    for fold,tr,te,inside,x in cross_fitted_folds(rows,data,42,score_fn=score_all):
        ii=(te[:,None]*7+np.arange(7)).ravel()
        full[ii]=x[ii]
        state={}
        score_all((tr[:,None]*7+np.arange(7)).ravel().tolist(),ii.tolist(),*data,42,state)
        head=fit_defects(inside,tr,y)
        gate=train_gate(inside,tr,y,11)
        for c in old:
            d=index[c['conversation_id']]
            if d not in te:continue
            r=rows[d];p=c['case'];h=r['conversation_history']
            ids=[7*d+bp.NAMES.index(c[k]) for k in 'AB']
            drafts=[reviews[p,k]['reply'] for k in 'AB']
            assert all(old_prompts[p][a]==t for a,t in prompts(h,drafts,c['route']).items())
            v=design(x[ids],drafts,c['route'],head)
            order=np.argsort(-x[ids,0],kind='stable')
            ab=y[ids,:2].astype(int).tolist()
            targets=[]
            for arm in ARMS:
                q=reviews[p,arm]
                outcome=grade_c(q['reply'],q['code'],drafts,ab,'primary')
                triple=np.vstack([x[ids][order],features(state,h,q['reply'])])
                choice,_=pick(gate,triple)
                selected=([ab[j] for j in order]+[outcome])[choice]
                targets.append([max(z[0] for z in ab+[outcome]),selected[0],outcome[0],selected[1]])
            training.append(dict(case=p,fold=fold,**dict(zip(NAMES,v.tolist())),
                                 **{'delta_'+k:int(w) for k,w in zip(TARGETS,np.subtract(*targets[::-1]))}))
    assert len(set(t['case'] for t in training))==len(training)==40 and np.isfinite(full).all()
    write(OUT/'training.csv',training)
    X=np.array([[t[k] for k in NAMES] for t in training])
    Y=np.array([[t['delta_'+k] for k in TARGETS] for t in training])
    print('nonzero deltas',np.count_nonzero(Y,axis=0))
    docs=np.arange(len(rows))
    model=dict(features=NAMES,targets=TARGETS,weights=WEIGHTS.tolist(),threshold=.05,
               defects=fit_defects(full,docs,y),gate=obj(train_gate(full,docs,y,11)),
               ridge={k:fit_ridge(X,Y,cols) for k,cols in COLUMNS.items()})
    dump(OUT/'selector.json',model)
    state=load(OUT/'scorer.json')
    decisions=[]
    manifest={c['case']:c for c in csvrows(OUT/'manifest.csv')}
    for q in jsonrows(OUT/'prompts.jsonl'):
        p=q['case'];ctx=json.loads(q['control'].split('\n',1)[1])
        result=decide(ctx['dialogue'],ctx['previous_drafts'],state,model)
        assert result['route']==manifest[p]['route'] and result['initial']==1
        assert result['prompt']==q[result['decisions']['adaptive']]
        decisions.append(dict(case=p,route=result['route'],**result['defects'],
                              **{'pred_'+k:w for k,w in result['delta'].items()},
                              **{'score_'+k:w for k,w in result['utilities'].items()},**result['decisions']))
    write(OUT/'decisions.csv',decisions)
    for k in POLICIES: print(k,[sum(d[k]=='treatment' and d['route']==r for d in decisions) for r in ROUTES])
    paths=[OUT/f for f in ['scorer.json','selector.json','prompts.jsonl','decisions.csv','manifest.csv','holdout.json']]
    frozen={p.name:sha(p) for p in paths}
    if (OUT/'freeze.json').exists():assert frozen==load(OUT/'freeze.json')
    else:dump(OUT/'freeze.json',frozen)
if __name__=='__main__':fit(sys.argv[1])
