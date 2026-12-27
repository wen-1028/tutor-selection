"""Reserve entire unseen subjects. No evaluation labels used for scheduling."""
from common import *
from collections import Counter,defaultdict
import random

def split(path):
    assert sha(Path(path))==bp.HASH
    rows=bp.load(path)
    index={r['conversation_id']:bp.group(r) for r in rows}
    old={index[c['conversation_id']] for c in csvrows(MANIFEST)}
    assert len(old)==40
    new=sorted(set(index.values())-old)
    rng=random.Random(1862)
    rng.shuffle(new)
    hold=set(new[:76])
    train=[r for r in rows if bp.group(r) not in hold]
    test=[r for r in rows if bp.group(r) in hold]
    assert not old&hold
    print(len(train),len(test),'docs',len(set(index.values())-hold),len(hold),'groups')
    return train,test

def plan(path):
    train,test=split(path)
    state={}
    data=dataset(train)
    score_all(list(range(len(train)*7)),[],*data,42,state)
    X=np.array([features(state,r['conversation_history'],r['anno_llm_responses'][n]['response']) for r in test for n in bp.NAMES])
    a,b=pair_indices(np.arange(len(test)),X)
    eligible=allocate(X[a,1]-X[a,0],BUDGET)==1
    pools=defaultdict(list)
    for i,j,r in zip(a[eligible],b[eligible],routes(np.stack([X[a[eligible]],X[b[eligible]]],axis=1),state['cut'])):
        pools[str(r)].append((test[i//7],bp.NAMES[i%7],bp.NAMES[j%7]))
    print({k:(len(v),len(set(bp.group(x[0]) for x in v))) for k,v in pools.items()})
    rng=random.Random(823)
    seen=set()
    picked=[]
    for route in sorted(ROUTES,key=lambda k:len(set(bp.group(x[0]) for x in pools[k]))):
        rng.shuffle(pools[route])
        count=0
        for row,m,n in pools[route]:
            g=bp.group(row)
            if g in seen:continue
            seen.add(g)
            picked.append((row,m,n,route))
            count+=1
            if count==12:break
    print('available',Counter(d[-1] for d in picked))
    rng.shuffle(picked)
    cases=[]; jobs=[]
    for j,(row,m,n,r) in enumerate(picked,1):
        p=f'N{j:02d}'
        cases.append(dict(case=p,conversation_id=row['conversation_id'],source=row['Data'],A=m,B=n,route=r))
        texts=[row['anno_llm_responses'][k]['response'] for k in [m,n]]
        jobs.append(dict(case=p,**prompts(row['conversation_history'],texts,r)))
    assert len(seen)==len(jobs)
    if (OUT/'generated.jsonl').exists():
        assert jobs==jsonrows(OUT/'prompts.jsonl') and cases==csvrows(OUT/'manifest.csv')
    write(OUT/'manifest.csv',cases)
    lines(OUT/'prompts.jsonl',jobs)
    dump(OUT/'holdout.json',[r['conversation_id'] for r in test])
    dump(OUT/'scorer.json',state)
if __name__=='__main__':plan(sys.argv[1])
