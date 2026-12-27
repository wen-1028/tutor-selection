from policy import *
import secrets
def freeze():
    prompts={r['case']:r for r in jsonrows(OUTDIR/'prompts.jsonl')}
    raw=jsonrows(OUTDIR/'generated.jsonl')
    runs={(r['case'],r['arm']):r for r in raw}
    assert len(runs)==len(raw)==120 and len(prompts)==40
    model=load(MODEL)
    rows=[];cards=[]
    for d in tasks():
        p=d['case'];h=d['history']
        first=[runs[p,k] for k in ['first','second']]
        initial=[r['reply'] for r in first]
        result,ts,query=assess(h,initial,model)
        assert query==prompts[p]['prompt'] and result['arm']==prompts[p]['arm']
        for k in ['first','second','third']:
            assert runs[p,k]['prompt_sha']==hashlib.sha256((query if k=='third' else d[k]).encode()).hexdigest()
        rows.append(dict(case=p,category=d['category'],**result))
        cards.append(dict(case=p,history=h,texts=dict(zip('ABC',ts+[runs[p,'third']['reply']]))))
    on=select_batch(rows,model)
    for i,r in enumerate(rows):r['request']=int(i in on)
    write(OUTDIR/'schedule.csv',rows)
    frozen={p.name:sha(p) for p in [MODEL,ROOT/'problems.tsv',ROOT/'预设方案.md',OUTDIR/'schedule.csv',OUTDIR/'generated.jsonl',RES/'model.json',ROOT/'policy.py']}
    f=OUTDIR/'freeze.json'
    if f.exists():assert frozen==load(f)
    else:dump(f,frozen)
    keyfile=OUTDIR/'key.json'
    seed=load(keyfile)['seed'] if keyfile.exists() else int((Path(__file__).resolve().parent/'results'/'seed.txt').read_text())
    rng=random.Random(seed);rng.shuffle(cards)
    key={};masked=[]
    for i,d in enumerate(cards,1):
        mid=f'Q{i:02d}';order=list('ABC');rng.shuffle(order)
        key[mid]=dict(case=d['case'],order=order)
        masked.append(dict(id=mid,history=d['history'],replies=[d['texts'][k] for k in order]))
    if keyfile.exists():
        assert key==load(keyfile)['items'] and masked==jsonrows(OUTDIR/'masked.jsonl')
    else:
        dump(keyfile,dict(seed=seed,items=key));lines(OUTDIR/'masked.jsonl',masked)
    return masked,key
if __name__=='__main__':
    masked,_=freeze()
    for r in masked[int(sys.argv[1])-1:int(sys.argv[2])]:
        print(r['id'],normalize(r['history']))
        for i,t in enumerate(r['replies'],1):print(i,normalize(t))
