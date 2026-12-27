"""Exploratory third strategy. All thresholds are set before reading its outcomes."""
from guided import *
from evaluate import exact,grade_c
import re
def collect():
    generated=jsonrows(GUIDED/'generated.jsonl')
    lookup={t['case']:t for t in generated}
    assert len(lookup)==len(generated)==48
    assert sha(GUIDED/'prompts.jsonl')==load(GUIDED/'config.json')['prompts']
    for q in jsonrows(GUIDED/'prompts.jsonl'):
        assert lookup[q['case']]['prompt_sha']==hashlib.sha256(q['guided'].encode()).hexdigest()
    return lookup

def show():
    replies=collect()
    for r,entry in sorted(load(OUT/'key.json')['items'].items()):
        print(r,' '.join(replies[entry['case']]['reply'].split()))

def compare():
    G=collect()
    labels=dict(x.split() for x in (GUIDED/'ratings.txt').read_text().splitlines())
    assert len(labels)==48 and all(re.fullmatch('[GPVMU]L?[012]',c) for c in labels.values())
    reviews={(d['case'],d['key']):d for d in csvrows(OUT/'reviews.csv')}
    state=load(OUT/'scorer.json');model=load(OUT/'selector.json')
    ordinary={(r['mode'],r['case']):r for r in csvrows(OUT/'outcomes.csv') if r['arm']=='control'}
    old={(d['case'],d['arm']):d for d in jsonrows(OUT/'generated.jsonl')}
    cases=csvrows(OUT/'cases.csv')
    orig={c['case']:c for c in csvrows(OUT/'manifest.csv')}
    raw={r['conversation_id']:r for r in bp.load(sys.argv[1])}
    metrics=['c_good','c_leak','all_fail','final_good','final_leak','miss','rescue','lost','use_c','tokens']
    details=[];totals=[];stats=[]
    for mode in ['primary','uniform','relaxed','uncapped']:
        primary='primary' if mode=='uncapped' else mode
        baseline=[];new=[];activate=[];routes_seen=[]
        for d in cases:
            p=d['case']; row=G[p];h=d['history'];texts=[d['A'],d['B']]
            if mode=='uncapped' and 'limit' in (d['control_stop'],row['stop']):continue
            decision=decide(h,texts,state,model)
            use=decision['defects']['neither_good']>=.60
            activate.append(use);routes_seen.append(d['route'])
            c=orig[p]
            r=raw[c['conversation_id']]
            if primary=='primary':ab=[list(bp.label(r['anno_llm_responses'][c[k]])) for k in 'AB']
            else:ab=[grade_c('',reviews[p,k]['code'],[],[],primary) for k in 'AB']
            t=row['reply'];code=labels[d['review']]
            z=grade_c(t,code,texts,ab,primary)
            X=np.stack([features(state,h,text) for text in texts+[t]])
            j,u=pick(restore(model['gate']),X)
            good,leak=(ab+[z])[j];failed=1-max(a[0] for a in ab);bad=failed*(1-z[0])
            values=[*z,bad,good,leak,1-good-bad,failed*good,ab[0][0]*(1-good),int(j==2),row['input_tokens']+row['output_tokens']]
            new.append(values)
            baseline.append([int(ordinary[primary,p][k]) for k in metrics])
            if mode=='primary':
                details.append(dict(case=p,review=d['review'],route=d['route'],neither_good=d['neither_good'],
                      activate=int(use),reply=t,code=code,stop=row['stop'],pick='ABC'[j],utility=u,**dict(zip(metrics,values)),
                      **{'ordinary_'+k:v for k,v in zip(metrics,baseline[-1])}))
        A=np.array(baseline);B=np.array(new);n=len(A);f=np.array(activate)[:,None]
        D=np.where(f,B,A)
        rng=np.random.default_rng(9298)
        w=np.zeros((10000,n))
        for r in ROUTES:
            ix=np.flatnonzero(np.array(routes_seen)==r)
            if len(ix):w[:,ix]=rng.multinomial(len(ix),[1/len(ix)]*len(ix),size=len(w))/n
        for name,v,count in [('ordinary',A,0),('guided_all',B,n),('guided_select',D,f.sum()),
                             ('random_expected',A+(B-A)*f.mean(),f.sum())]:
            totals.append(dict(mode=mode,policy=name,n=n,guided=count,**dict(zip(metrics,v.sum(0)))))
            if name not in ('guided_all','guided_select'):continue
            delta=v-A
            lo,hi=np.quantile(w@delta,[.025,.975],axis=0)
            for i,k in enumerate(metrics):
                inc=int((delta[:,i]>0).sum());dec=int((delta[:,i]<0).sum())
                stats.append(dict(mode=mode,policy=name,metric=k,delta=delta[:,i].mean(),lower=lo[i],upper=hi[i],
                                  increased=inc,decreased=dec,p=exact(inc,dec) if k!='tokens' else ''))
    write(GUIDED/'cases.csv',details);write(GUIDED/'totals.csv',totals);write(GUIDED/'paired.csv',stats)
if __name__=='__main__':
    if len(sys.argv)==1:show()
    else:compare()
