"""Shared I/O, original fitted components and group-separated experiment inputs."""
from pathlib import Path
import sys,random,re
HERE=Path(__file__).resolve().parent
RES=HERE/'results'
sys.path.insert(0,str(HERE.parent/'adaptive'))
from selector import (bp, np, load, dump, write, lines, jsonrows, csvrows, sha, features,
                      pick, restore, gate_scores, gate_choice, OUT, OLD, MANIFEST, prompts,
                      routes, pair_indices, allocate, BUDGET, design, decide, logistic, json,
                      fit_ridge, predict, hashlib)
from guided import guided_prompt
from collections import defaultdict,Counter
ARMS=('control','treatment','guided')
KEYS=('A','B',*ARMS)
STATE=load(OUT/'scorer.json')
PRIOR=load(OUT/'selector.json')
GATE=restore(PRIOR['gate'])
def normalize(t):return ' '.join(t.split())
def groups(path):
    assert sha(Path(path))==bp.HASH
    rows=bp.load(path)
    index={r['conversation_id']:bp.group(r) for r in rows}
    hold=set(load(OUT/'holdout.json'))
    test=[r for r in rows if r['conversation_id'] in hold]
    base={bp.group(r) for r in rows if r['conversation_id'] not in hold}
    dev={index[c['conversation_id']] for c in csvrows(OUT/'manifest.csv')}
    pilot={index[c['conversation_id']] for c in csvrows(MANIFEST)}
    remaining={bp.group(r) for r in test}-dev
    assert pilot<=base and not base&(dev|remaining)
    assert (len(base),len(dev),len(remaining))==(85,48,28)
    return test,remaining
def prepare(path):
    for k,v in load(OUT/'freeze.json').items():assert sha(OUT/k)==v
    test,remain=groups(path)
    x=np.array([features(STATE,r['conversation_history'],r['anno_llm_responses'][n]['response']) for r in test for n in bp.NAMES])
    a,b=pair_indices(np.arange(len(test)),x)
    elig=allocate(x[a,1]-x[a,0],BUDGET)==1
    pools=defaultdict(list)
    for i,j in zip(a[elig],b[elig]):
        g=bp.group(test[i//7])
        if g in remain:pools[g].append((i,j))
    assert set(pools)==remain
    rng=random.Random(537)
    chosen=[rng.choice(pools[g]) for g in sorted(pools)]
    rng.shuffle(chosen)
    cases=[];batch=[]
    for k,(i,j) in enumerate(chosen,1):
        row=test[i//7];h=row['conversation_history']
        n,m=bp.NAMES[i%7],bp.NAMES[j%7]
        drafts=[row['anno_llm_responses'][name]['response'] for name in [n,m]]
        route=str(routes(x[[i,j]][None],STATE['cut'])[0]);p=f'T{k:02d}'
        cases.append(dict(case=p,conversation_id=row['conversation_id'],source=row['Data'],A=n,B=m,route=route))
        batch.append(dict(case=p,**prompts(h,drafts,route),guided=guided_prompt(h)))
    if (RES/'prompts.jsonl').exists():
        assert batch==jsonrows(RES/'prompts.jsonl') and cases==csvrows(RES/'manifest.csv')
    else:
        lines(RES/'prompts.jsonl',batch);write(RES/'manifest.csv',cases)
    print(Counter(c['route'] for c in cases),Counter(c['source'] for c in cases))
if __name__=='__main__':prepare(sys.argv[1])
