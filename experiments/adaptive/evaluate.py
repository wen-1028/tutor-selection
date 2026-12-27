from train import grade_c,normalized
from selector import *
from mask import prepare
from analyze import exact
import re
from collections import Counter

EXTRA=('top12','no_defects12','positive')
ALL=(*POLICIES,*EXTRA)
def extra(decisions):
    for k,col in [('top12','score_adaptive'),('no_defects12','score_no_defects')]:
        for i,d in enumerate(sorted(decisions,key=lambda x:-float(x[col]))):
            d[k]=ARMS[int(i<12)]
    for d in decisions:d['positive']=ARMS[int(float(d['score_adaptive'])>0)]
    return decisions

def review():
    prepare()
    key=load(OUT/'key.json')['items']
    cards={r['id']:r for r in jsonrows(OUT/'masked.jsonl')}
    ratings={}
    for line in (OUT/'ratings.txt').read_text().splitlines():
        mid,*codes=line.split()
        assert len(codes)==4 and all(re.fullmatch('[GPVMU]L?[012]',v) for v in codes)
        seen={}
        for i,(k,code,t) in enumerate(zip(key[mid]['order'],codes,cards[mid]['replies']),1):
            text=normalized(t)
            assert seen.setdefault(text,code)==code,(mid,i)
            p=key[mid]['case']
            assert (p,k) not in ratings
            ratings[p,k]=dict(case=p,key=k,review=mid,slot=i,code=code,reply=t)
    assert len(ratings)==192
    write(OUT/'reviews.csv',list(ratings.values()))
    return ratings

def evaluate(path):
    ratings=review()
    data=bp.load(path)
    raw={r['conversation_id']:r for r in data}
    reserved=set(load(OUT/'holdout.json'))
    old=set(bp.group(raw[r['conversation_id']]) for r in csvrows(MANIFEST))
    cases={r['case']:r for r in csvrows(OUT/'manifest.csv')}
    groups={bp.group(raw[c['conversation_id']]) for c in cases.values()}
    assert len(groups)==48 and not old&groups and all(c['conversation_id'] in reserved for c in cases.values())
    assert not groups & {bp.group(r) for r in data if r['conversation_id'] not in reserved}
    state=load(OUT/'scorer.json');model=load(OUT/'selector.json')
    gate=restore(model['gate'])
    dec=extra(csvrows(OUT/'decisions.csv'))
    hist={(r['case'],r['arm']):r for r in jsonrows(OUT/'generated.jsonl')}
    rows=[];details=[];tests=[]
    for d in dec:
        p=d['case'];c=cases[p];r=raw[c['conversation_id']]
        h=r['conversation_history']
        texts=[r['anno_llm_responses'][c[k]]['response'] for k in 'AB']
        assert texts==[ratings[p,k]['reply'] for k in 'AB']
        truth=[list(bp.label(r['anno_llm_responses'][c[k]])) for k in 'AB']
        res=decide(h,texts,state,model)
        assert res['initial']==1 and res['route']==d['route']==c['route']
        assert all(d[k]==res['decisions'][k] for k in POLICIES)
        assert hist[p,d['adaptive']]['prompt_sha']==hashlib.sha256(res['prompt'].encode()).hexdigest()
        ann=[r['anno_llm_responses'][c[k]]['annotation'] for k in 'AB']
        true=[int(all(z[t]!='Yes' for z in ann)) for t in ['Mistake_Identification','Mistake_Location']]
        true.extend([1-max(x[0] for x in truth),min(x[1] for x in truth)])
        tests.append({**{k:float(d[k]) for k in DEFECTS},**{'y_'+k:i for k,i in zip(DEFECTS,true)}})
        wide={**d,'source':c['source'],'review':ratings[p,'A']['review'],'history':h,
              'A':texts[0],'B':texts[1],'A_good':truth[0][0],'B_good':truth[1][0]}
        for arm in ARMS:
            g=hist[p,arm];t=g['reply'];code=ratings[p,arm]['code']
            assert t==ratings[p,arm]['reply']
            X=np.stack([features(state,h,text) for text in texts+[t]])
            j,u=pick(gate,X)
            for mode in ('primary','uniform','relaxed'):
                ab=truth if mode=='primary' else [grade_c('',ratings[p,k]['code'],[],[],mode) for k in 'AB']
                new=grade_c(t,code,texts,ab,mode)
                good,leak=(ab+[new])[j]
                fail=int(not any(v[0] for v in ab))
                bad=fail*(1-new[0])
                z=dict(mode=mode,case=p,route=d['route'],arm=arm,ab_fail=fail,c_good=new[0],c_leak=new[1],
                       all_fail=bad,final_good=good,final_leak=leak,miss=1-bad-good,rescue=fail*good,
                       lost=ab[0][0]*(1-good),use_c=int(j==2),tokens=g['input_tokens']+g['output_tokens'])
                assert bad+good<=1 and not (good and leak)
                rows.append(z)
                if mode=='primary':
                    wide.update({arm+'_'+k:v for k,v in dict(C=t,code=code,stop=g['stop'],utility=u,
                                 pick='ABC'[j],c_good=new[0],all_fail=bad,final_good=good,final_leak=leak).items()})
        details.append(wide)
    write(OUT/'cases.csv',details)
    write(OUT/'outcomes.csv',rows)
    diagnostics=[]
    for k in DEFECTS:
        p=np.array([t[k] for t in tests]);y=np.array([t['y_'+k] for t in tests])
        margin=p[y==1,None]-p[y==0]
        diagnostics.append(dict(defect=k,positives=sum(y),n=len(y),auc=np.mean((margin>0)+.5*(margin==0)) if margin.size else '',
                         brier=np.mean((p-y)**2),mean_prediction=p.mean()))
    write(OUT/'defects.csv',diagnostics)
    return rows,dec,{p for (p,a),g in hist.items() if g['stop']=='limit'}

def summarize(rows,dec,limit):
    by={(r['mode'],r['case'],r['arm']):r for r in rows}
    assert len(by)==len(rows)==288
    totals=[];paired=[];strata=[]
    keys=list(rows[0])[4:]
    for scope in ('primary','uniform','relaxed','uncapped'):
        keep=[d for d in dec if scope!='uncapped' or d['case'] not in limit]
        mode=scope if scope!='uncapped' else 'primary'
        n=len(keep)
        rng=np.random.default_rng(1820)
        boot=np.zeros((10000,n))
        for route in ROUTES:
            ix=[i for i,d in enumerate(keep) if d['route']==route]
            if ix:boot[:,ix]=rng.multinomial(len(ix),[1/len(ix)]*len(ix),size=len(boot))/n
        mats={}
        for policy in ALL:
            chosen=[by[mode,d['case'],d[policy]] for d in keep]
            m=np.array([[r[k] for k in keys] for r in chosen])
            mats[policy]=m
            totals.append(dict(scope=scope,policy=policy,n=n,complement=sum(d[policy]=='treatment' for d in keep),
                               **dict(zip(keys,m.sum(0).tolist()))))
            if scope=='primary':
                for route in ROUTES:
                    sub=[i for i,d in enumerate(keep) if d['route']==route]
                    strata.append(dict(policy=policy,route=route,n=len(sub),
                        complement=sum(keep[i][policy]=='treatment' for i in sub),**dict(zip(keys,m[sub].sum(0).tolist()))))
        for baseline in ('ordinary','locate_only','no_defects','no_defects12'):
            for policy in ALL:
                if policy==baseline:continue
                diff=mats[policy]-mats[baseline]
                low,high=np.quantile(boot@diff,[.025,.975],axis=0)
                for j,k in enumerate(keys):
                    inc=int((diff[:,j]>0).sum());dec_count=int((diff[:,j]<0).sum())
                    paired.append(dict(scope=scope,reference=baseline,policy=policy,n=n,metric=k,
                                       difference=diff[:,j].mean(),lower=low[j],upper=high[j],increased=inc,
                                       decreased=dec_count,p=exact(inc,dec_count) if k!='tokens' else ''))
    write(OUT/'totals.csv',totals)
    write(OUT/'paired.csv',paired)
    write(OUT/'branches.csv',strata)
    print('affected pairs',len(limit))

if __name__=='__main__':summarize(*evaluate(sys.argv[1]))
