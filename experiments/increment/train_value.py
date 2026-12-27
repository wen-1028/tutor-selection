"""Fit on prior paired data only. Generate nested OOF features for policy targets."""
from value import *

def train_rows():
    data=csvrows(OUT/'cases.csv')
    guided={t['case']:t for t in csvrows(OUT/'guided/cases.csv')}
    review={t['id']:t for t in jsonrows(OUT/'masked.jsonl')}
    indexes=load(OUT/'key.json')['items']
    original={(t['case'],t['arm']):t for t in csvrows(OUT/'outcomes.csv') if t['mode']=='primary'}
    added={}
    for line in (HERE/'training_tags.txt').read_text().splitlines():
        mid,*nums=line.split()
        assert len(nums)==5 and all(c in '012345' for c in nums)
        key=indexes[mid];p=key['case']
        for k,num in zip([*key['order'],'guided'],nums):added[p,k]=tags(num)
    assert len(added)==240
    X=[];Z=[];Y=[];train=[]
    for d in data:
        p=d['case'];h=d['history']
        texts=[d['A'],d['B'],d['control_C'],d['treatment_C'],guided[p]['reply']]
        c=review[d['review']]
        assert c['history']==h and c['replies']==[texts[KEYS.index(k)] for k in indexes[d['review']]['order']]
        x,z=matrix(h,texts)
        y=[int(d['A_good']),int(d['B_good']),*[int(original[p,k]['c_good']) for k in ARMS[:2]],int(guided[p]['c_good'])]
        seen={}
        for k,t,b in zip(KEYS,texts,y):
            tag=added[p,k]
            assert seen.setdefault(normalize(t),tag)==tag,(p,k)
            train.append(dict(case=p,key=k,reply=t,**dict(zip(TAG_NAMES,tag)),good=b))
        X.append(x);Z.append(z);Y.append([[*added[p,k],v] for k,v in zip(KEYS,y)])
    write(RES/'training.csv',train)
    return data,np.array(X),np.array(Z),np.array(Y)

def fit(x,z,y,idx):
    # Leave whole dialogues out of meta-features. No test dialogue inside the heads.
    parts=np.array_split(np.random.default_rng(923).permutation(idx),4)
    probs=np.full((*y.shape[:2],3),np.nan)
    def heads(i):
        return fit_heads(np.vstack(z[i]),np.vstack(y[i,:,:3]),18)
    for part in parts:
        tr=np.setdiff1d(idx,part)
        probs[part]=apply(z[part],heads(tr))
    meta=stack_features(np.vstack(x[idx]),np.vstack(probs[idx]))
    assert np.isfinite(meta).all()
    return dict(heads=heads(idx),quality=fit_heads(meta,y[idx,:,3].reshape(-1,1),12))

def train():
    data,x,z,y=train_rows()
    print('train heads, good',y.sum((0,1)))
    n=len(data);docs=np.arange(n)
    folds=np.full(n,-1)
    rng=random.Random(700)
    for r in sorted(set(c['route'] for c in data)):
        ix=[i for i,c in enumerate(data) if c['route']==r]
        rng.shuffle(ix);folds[ix]=np.arange(len(ix))%4
    assert set(folds)==set(range(4))
    saved=[]
    for f in range(4):
        sub=fit(x,z,y,docs[folds!=f])
        for i in docs[folds==f]:
            d=data[i];p,q=scores(x[i],z[i],sub)
            v=pre_features(x[i,:2],p[:2],q[:2],[d['A'],d['B']],d['route'])
            arms=[];prior=[]
            for k in range(2,5):
                triple=[0,1,k]
                old,new,_,_=rank(x[i,triple],q[triple])
                def utility(j):
                    good=y[i,triple[j],3]
                    lost=y[i,0,3]*(1-good)
                    covered=y[i,triple,3].max()
                    return good+.5*covered-.5*lost
                arms.append(utility(new));prior.append(utility(old))
            saved.append(dict(case=d['case'],fold=int(f),x=v.tolist(),
                              value=np.subtract(arms[1:],arms[0]).tolist(),prior=np.subtract(prior[1:],prior[0]).tolist(),
                              scores=p.tolist(),quality=q.tolist()))
    assert len({s['case'] for s in saved})==48
    lines(RES/'training_oof.jsonl',saved)
    model=fit(x,z,y,docs)
    V=np.array([r['x'] for r in saved])
    # Distinguish added input features from changed policy targets.
    model['routers']={name:fit_ridge(V,np.array([r[target] for r in saved]),list(range(ncol)))
                      for name,target,ncol in [('matched','prior',12),('no_tags','value',12),('value','value',17)]}
    model['columns']=list(calc('','',np.zeros(11)))
    dump(RES/'model.json',model)
    frozen=[]
    for row in jsonrows(RES/'prompts.jsonl'):
        ctx=json.loads(row['control'].split('\n',1)[1])
        result=choose(ctx['dialogue'],ctx['previous_drafts'],model)
        assert result['initial']==1
        assert row['guided']==guided_prompt(ctx['dialogue'])
        assert all(row[a]==t for a,t in prompts(ctx['dialogue'],ctx['previous_drafts'],result['route']).items())
        frozen.append(dict(case=row['case'],route=result['route'],**result['choices'],**{'delta_'+k:v for k,v in result['expected_advantage']['value'].items()}))
    write(RES/'decisions.csv',frozen)
    print('policies',{k:dict(Counter(d[k] for d in frozen)) for k in ('adaptive','threshold','risk','matched','no_tags','value')})
    hashes={name:sha(RES/name) for name in ['model.json','prompts.jsonl','manifest.csv','training.csv','decisions.csv']}
    if (RES/'freeze.json').exists():assert load(RES/'freeze.json')==hashes
    else:dump(RES/'freeze.json',hashes)
if __name__=='__main__':train()
