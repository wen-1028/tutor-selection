from prepare import freeze
from policy import *
from collections import Counter
import re
def load_reviews():
    masked,key=freeze()
    by={c['id']:c for c in masked}
    answers={}
    for line in (OUTDIR/'ratings.txt').read_text().splitlines():
        mid,*codes=line.split()
        assert len(codes)==3 and all(re.fullmatch('[GPVMU]L?',x) for x in codes),line
        p=key[mid]['case'];entry={};seen={}
        for k,code,t in zip(key[mid]['order'],codes,by[mid]['replies']):
            assert seen.setdefault(normalize(t),code)==code,(mid,k)
            entry[k]=t;entry[k+'_code']=code
        assert p not in answers
        answers[p]=dict(review=mid,**{k:entry[k] for k in ['A','B','C','A_code','B_code','C_code']})
    assert len(answers)==40
    return answers

def replay():
    answers=load_reviews()
    raw={(d['case'],d['arm']):d for d in jsonrows(OUTDIR/'generated.jsonl')}
    scheduled={r['case']:r for r in csvrows(OUTDIR/'schedule.csv')}
    rows=[]
    for d in tasks():
        p=d['case'];h=d['history'];ans=answers[p]
        entries=[raw[p,a] for a in ['first','second','third']]
        decision=scheduled[p];ts=[ans[k] for k in 'AB']
        old=decision['base'];j=accept(h,ts,ans['C']);new='ABC'[j]
        assert new in (old,'C')
        third=entries[2];tok=lambda t:t['input_tokens']+t['output_tokens']
        rows.append(dict(case=p,category=d['category'],history=h,**ans,
                   arm=decision['arm'],base=old,post=new,risk=float(decision['risk']),
                   benefit=float(decision['benefit']),request=int(decision['request']),
                   selected=new if int(decision['request']) else old,
                   first_tokens=sum(map(tok,entries[:2])),c_tokens=tok(third),
                   capped=int(any(e['stop']=='limit' for e in entries))))
    write(OUTDIR/'cases.csv',rows)
    return rows

def prior_cases(path):
    cache=OUTDIR/'prior28.jsonl'
    if path=='--cached':
        rows=jsonrows(cache)
        assert len(rows)==len({d['case'] for d in rows})==28
        return rows
    docs={r['conversation_id']:r for r in bp.load(path)}
    manifest={r['case']:r for r in csvrows(RES/'manifest.csv')}
    runs={(r['case'],r['arm']):r for r in jsonrows(RES/'generated.jsonl')}
    by={r['case']:r for r in csvrows(RES/'ab_reference.csv')}
    outcome={(r['case'],r['arm']):r for r in csvrows(RES/'outcomes.csv') if r['mode']=='primary' and r['ranker']=='guard_c' and r['policy']==r['arm']}
    model=load(MODEL);rows=[]
    for d in csvrows(RES/'cases.csv'):
        p=d['case'];base=by[p];m=manifest[p];doc=docs[m['conversation_id']]
        r,_,_=assess(d['history'],[d['A'],d['B']],model)
        assert r['arm']==d['new_arm'] and r['base']==base['pick']
        z=outcome[p,r['arm']];g=runs[p,r['arm']]
        assert z['good']==d['guard_good'] and z['leak']==d['guard_leak']
        c=dict(case=p,category=d['route'],base=r['base'],post=z['pick'],risk=r['risk'],benefit=r['benefit'],
               c_tokens=g['input_tokens']+g['output_tokens'],first_tokens=0)
        for k in 'ABC':
            if k=='C' and z['pick']!='C':continue
            a,b=bp.label(doc['anno_llm_responses'][m[k]]) if k!='C' else (int(z['good']),int(z['leak']))
            c[k+'_code']='G' if a else 'VL' if b else 'V'
        rows.append(c)
    lines(cache,rows)
    return rows

METRICS=['extra','selected_c','good','leak','fixed','lost','extra_tokens','total_tokens','net']
def policies(rows):
    n=len(rows);m=load(MODEL)
    def top(k,key):
        ix=sorted(range(n),key=lambda i:(-rows[i][key],rows[i]['case']))[:k]
        return np.isin(np.arange(n),ix).astype(float)
    on=select_batch(rows,m)
    k=len(on);quota=int(m['budget']*n)
    return dict(stop=np.zeros(n),always=np.ones(n),adaptive=np.array([float(i in on) for i in range(n)]),
                risk=top(k,'risk'),random_expected=np.full(n,k/n),utility30=top(quota,'benefit'),
                risk30=top(quota,'risk'),random30=np.full(n,quota/n))

def values(rows,flags,relaxed=False):
    cost=load(MODEL)['cost']
    def measure(code):return (int(code=='G' or (relaxed and code=='P')),int('L' in code))
    outcomes=[]
    for d,a in zip(rows,flags):
        g,l=measure(d[d['base']+'_code']);cg,cl=measure(d[d['post']+'_code'])
        fixed=a*(1-g)*cg;lost=a*g*(1-cg)
        good=g+fixed-lost;leak=l+a*(cl-l);tokens=a*d['c_tokens']
        net=fixed-1.5*lost-.5*(leak-l)-cost*a
        outcomes.append([a,a*(d['post']=='C'),good,leak,fixed,lost,tokens,tokens+d['first_tokens'],net])
    return np.array(outcomes)
def stats(rows,scope,relaxed=False):
    n=len(rows)
    bags=policies(rows)
    result={k:values(rows,v,relaxed) for k,v in bags.items()}
    totals=[];paired=[];curve=[]
    for k,mat in result.items():
        sums=mat.sum(0)
        totals.append(dict(scope=scope,policy=k,n=n,**dict(zip(METRICS,np.round(sums,6))),
                          net_good=round(sums[4]-sums[5],5),saved_calls=n-round(sums[0],5)))
    rng=np.random.default_rng(411)
    samples=np.zeros((10000,n))
    for group in sorted({d['category'] for d in rows}):
        i=[j for j,d in enumerate(rows) if d['category']==group]
        samples[:,i]=rng.multinomial(len(i),[1/len(i)]*len(i),size=10000)/n
    for k,ref in [('adaptive','stop'),('adaptive','always'),('adaptive','risk'),('always','stop'),('utility30','risk30')]:
        diff=result[k]-result[ref]
        lo,hi=np.quantile(samples@diff,[.025,.975],axis=0)
        for j,key in enumerate(METRICS):
            inc=int((diff[:,j]>0).sum());dec=int((diff[:,j]<0).sum())
            paired.append(dict(scope=scope,policy=k,reference=ref,metric=key,n=n,increased=inc,decreased=dec,
                             mean_diff=diff[:,j].mean(),low=lo[j],high=hi[j],exact_p=exact(inc,dec) if j<6 else ''))
    # Full-information replay: fixed k, no cost threshold, same admission test.
    for key in ['benefit','risk','random']:
        order=sorted(range(n),key=lambda i:(-rows[i].get(key,0),rows[i]['case']))
        base=result['stop'];delta=result['always']-base
        for k in range(n+1):
            s=base.sum(0)+(delta.sum(0)*k/n if key=='random' else delta[order[:k]].sum(0))
            curve.append(dict(scope=scope,order=key,k=k,**dict(zip(METRICS,np.round(s,6)))))
    return totals,paired,curve
def summarize(path,extra=None):
    rows=replay()
    sets=[('primary',rows),('relaxed',rows),('prior28',prior_cases(path))]
    if extra is not None:sets.append(('long',extra))
    tables=[stats(s,name,name=='relaxed') for name,s in sets]
    for filename,parts in zip(['totals','paired','budget_curve'],zip(*tables)):
        write(OUTDIR/(filename+'.csv'),[d for part in parts for d in part])
    for name,s in sets:
        print(name,'changed',sum(d['base']!=d['post'] for d in s),'requested',sum(policies(s)['adaptive']))
if __name__=='__main__':
    if (OUTDIR/'long'/'ratings.txt').exists():
        sys.path.insert(0,str(ROOT))
        from review_long import merged
        summarize(sys.argv[1],merged())
    else:summarize(sys.argv[1])
