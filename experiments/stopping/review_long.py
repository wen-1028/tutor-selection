from evaluate import *
from collections import defaultdict
LONG=OUTDIR/'long'
def check():
    replay()
    original={d['case']:d for d in csvrows(OUTDIR/'cases.csv')}
    runs=jsonrows(LONG/'generated.jsonl')
    log={(t['case'],t['arm']):t for t in runs}
    assert len(log)==len(runs)==120
    prompts={d['case']:d for d in jsonrows(LONG/'prompts.jsonl')}
    model=load(MODEL);rows=[];missing=[]
    for d in tasks():
        p=d['case'];h=d['history']
        first,second,third=[log[p,a] for a in ['first','second','third']]
        pred,texts,query=assess(h,[first['reply'],second['reply']],model)
        assert query==prompts[p]['prompt'] and pred['arm']==prompts[p]['arm']
        for a,s in zip([first,second,third],[d['first'],d['second'],query]):
            assert a['prompt_sha']==hashlib.sha256(s.encode()).hexdigest()
        ts=texts+[third['reply']]
        known={normalize(original[p][k]):original[p][k+'_code'] for k in 'ABC'}
        tok=lambda d:d['input_tokens']+d['output_tokens']
        row=dict(case=p,category=d['category'],history=h,**pred,post='ABC'[accept(h,texts,ts[-1])],
                 first_tokens=tok(first)+tok(second),c_tokens=tok(third),capped=int('limit' in [second['stop'],third['stop']]))
        for k,t in zip('ABC',ts):
            row[k]=t
            if normalize(t) in known:row[k+'_code']=known[normalize(t)]
            else:
                row[k+'_code']=''
                missing.append((p,k,h,t))
        rows.append(row)
    order=random.Random(82731);order.shuffle(missing)
    on=select_batch(rows,model)
    for i,d in enumerate(rows):
        d['request']=int(i in on)
        d['selected']=d['post'] if i in on else d['base']
    frozen=LONG/'schedule.csv'
    write(frozen,[{k:d[k] for k in ('case','base','arm','risk','benefit','request')} for d in rows])
    digest=dict(schedule=sha(frozen),generated=sha(LONG/'generated.jsonl'),model=sha(MODEL))
    if (LONG/'freeze.json').exists():assert load(LONG/'freeze.json')==digest
    else:dump(LONG/'freeze.json',digest)
    cards=[dict(id=f'L{i:02}',case=p,key=k,history=h,reply=t) for i,(p,k,h,t) in enumerate(missing,1)]
    return rows,cards
def merged():
    rows,cards=check()
    labels=dict(x.split() for x in (LONG/'ratings.txt').read_text().splitlines())
    assert set(labels)=={r['id'] for r in cards}
    by={d['case']:d for d in rows}
    for d in cards:
        c=labels[d['id']]
        assert re.fullmatch('[GPVMU]L?',c)
        by[d['case']][d['key']+'_code']=c
    for d in rows:
        seen={}
        for k in 'ABC':
            assert seen.setdefault(normalize(d[k]),d[k+'_code'])==d[k+'_code'],d['case']
    write(LONG/'cases.csv',rows)
    return rows
if __name__=='__main__':
    if len(sys.argv)==2:summarize(sys.argv[1],merged())
    else:
        _,cards=check()
        print('items',len(cards))
        for d in cards[int(sys.argv[1])-1:int(sys.argv[2])]:
            print(d['id'],normalize(d['history']),normalize(d['reply']))
