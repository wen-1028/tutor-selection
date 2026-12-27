"""Join the locked review with frozen choices and run paired comparisons."""
import json,math,re
import numpy as np
from replay import OUT,ARMS,METHODS,csvrows,jsonrows,write_csv,PROMPTS

def grades():
    rows={}
    for line in (OUT/"ratings.txt").read_text().splitlines():
        if not line.strip():continue
        mid,*codes=line.split()
        assert mid not in rows and len(codes)==4 and all(re.fullmatch("[GPVMU]L?[012]",c) for c in codes),line
        rows[mid]=codes
    assert len(rows)==40
    lookup=json.loads((OUT/"key.json").read_text())["items"]
    masked={d["id"]:d for d in jsonrows(OUT/"masked.jsonl")}
    prompts={p["case"]:json.loads(p["control"].split("\n",1)[1]) for p in jsonrows(PROMPTS)}
    generated={(r['case'],r['arm']):r for r in jsonrows(OUT/'generated.jsonl')}
    joined={}
    for mid,codes in rows.items():
        item=lookup[mid]
        p=item["case"]
        ctx=prompts[p]
        assert masked[mid]['history']==ctx['dialogue']
        seen={}
        for j,(key,code) in enumerate(zip(item["order"],codes),1):
            text=ctx['previous_drafts']['AB'.index(key)] if key in ('A','B') else generated[p,key]['reply']
            assert masked[mid]["replies"][j-1]==text
            seen.setdefault(text,code)
            assert seen[text]==code,(mid,j)
            joined[p,key]=dict(case=p,key=key,review_id=mid,slot=j,code=code,diagnosis=int(code[-1]),
                good=int(code[0]=='G' and 'L' not in code),relaxed=int(code[0] in 'GP' and 'L' not in code),
                leak=int('L' in code),incorrect=int(code[0]=='M'),reply=text)
    assert len(joined)==160
    write_csv(OUT/"reviews.csv",list(next(iter(joined.values()))),[list(r.values()) for _,r in sorted(joined.items())])
    return joined,generated

def exact(w,l):
    n=w+l
    return min(1,2*sum(math.comb(n,j) for j in range(min(w,l)+1))/2**n)

def calculate():
    reviews,generated=grades()
    choices=csvrows(OUT/"choices.csv")
    routing={r['route']:float(r['share']) for r in csvrows(PROMPTS.with_name('routing.csv')) if r['scheduler']=='leak' and r['route']!='all'}
    assert len(choices)==80
    data=[]
    for mode in ('originalAB','uniform','relaxed'):
        for c in choices:
            p,arm=c['case'],c['arm']
            q={k:reviews[p,k if k!='C' else arm] for k in 'ABC'}
            good={k:int(float(c[k+'_good'])) if mode=='originalAB' and k!='C' else
                  v['relaxed' if mode=='relaxed' else 'good'] for k,v in q.items()}
            leak={k:int(float(c[k+'_leak'])) if mode=='originalAB' and k!='C' else v['leak'] for k,v in q.items()}
            d=dict(mode=mode,case=p,arm=arm,route=c['route'],source=c['source'],
                   ab_fail=int(not(good['A'] or good['B'])),all_fail=int(not any(good.values())),
                   c_good=good['C'],c_leak=leak['C'],c_incorrect=q['C']['incorrect'],
                   output_tokens=generated[p,arm]['output_tokens'],input_tokens=generated[p,arm]['input_tokens'])
            for m in METHODS:
                pick=c[m]
                d[m+'_good']=good[pick]
                d[m+'_leak']=leak[pick]
                d[m+'_use_c']=int(pick=='C')
                d[m+'_miss']=int(any(good.values()) and not good[pick])
                d[m+'_rescue']=int(d['ab_fail'] and good[pick])
                d[m+'_lost']=int(good['A'] and not good[pick])
                assert d[m+'_good']+d[m+'_miss']+d['all_fail']==1
            data.append(d)
    keys=list(data[0])
    write_csv(OUT/'outcomes.csv',keys,[list(d.values()) for d in data])
    rng=np.random.default_rng(714)
    stats=[]
    for mode in ('originalAB','uniform','relaxed'):
        for scope in ('all',*routing,'weighted'):
            groups=list(routing) if scope in ('all','weighted') else [scope]
            sub=[[d for d in data if d['mode']==mode and d['route'] in groups and d['arm']==arm] for arm in ARMS]
            assert [d['case'] for d in sub[0]]==[d['case'] for d in sub[1]]
            n=len(sub[0])
            assert n==len(groups)*10
            weights=np.array([routing[d['route']]/10 if scope=='weighted' else 1/n for d in sub[0]])
            weights/=weights.sum()
            # Same resampled pairs for both arms, preserving route stratum sizes.
            boot=np.zeros((10000,n))
            for g in groups:
                idx=[k for k,d in enumerate(sub[0]) if d['route']==g]
                boot[:,idx]=rng.multinomial(10,[.1]*10,size=10000)*weights[idx]
            vals=np.array([[[d[k] for k in keys[5:]] for d in a] for a in sub])
            delta=vals[1]-vals[0]
            bounds=np.quantile(boot@delta,[.025,.975],axis=0)
            for j,k in enumerate(keys[5:]):
                w,l=(int((delta[:,j]>0).sum()),int((delta[:,j]<0).sum()))
                binary=not k.endswith('_tokens')
                stats.append([mode,scope,n,k,weights@vals[0,:,j],weights@vals[1,:,j],weights@delta[:,j],
                              *bounds[:,j],w,l,exact(w,l) if binary and scope!='weighted' else ''])
    write_csv(OUT/'paired.csv',['mode','scope','n','measure','control','treatment','difference',
              'low','high','increased_pairs','decreased_pairs','exact_p'],stats)
    for mode,scope,n,k,a,b,d,lo,hi,inc,dec,p in stats:
        if scope=='all' and (mode=='originalAB' or k in ('c_good','gate_abc_good','all_fail')):
            scale=1 if k.endswith("_tokens") else 100
            unit="tokens/prompt" if scale==1 else "pp"
            print(f"{mode} {k} totals {n*a:.0f} {n*b:.0f}, delta {d*scale:+.2f} {unit} [{lo*scale:.2f},{hi*scale:.2f}], up {inc} down {dec} p={p}")

if __name__=="__main__":calculate()
