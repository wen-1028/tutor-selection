"""Replay a full generator × ranker factorial and compute comparisons by dialogue."""
from value import *
from review import read
from train import grade_c
from analyze import exact

POLICIES=(*ARMS,'locate','adaptive','threshold','risk','matched','no_tags','value')
RANKS=('old','margin','base_fit','value','guard_c','guard_margin')
METRICS=('good','lost','fixed','rescue','leak','miss','all_fail','use_c','swapped','wrong','tokens')
def metric_rows(path):
    reviews=read()
    docs,remain=groups(path)
    byid={r['conversation_id']:r for r in docs}
    cases={d['case']:d for d in csvrows(RES/'manifest.csv')}
    assert {bp.group(byid[d['conversation_id']]) for d in cases.values()}==remain
    gen={(r['case'],r['arm']):r for r in jsonrows(RES/'generated.jsonl')}
    model=load(RES/'model.json')
    train=csvrows(RES/'training.csv')
    assert len(train)==240
    dev={r['case']:r for r in csvrows(OUT/'cases.csv')}
    simple=np.array([features(STATE,dev[d['case']]['history'],d['reply']) for d in train])
    refit=fit_heads(simple[:,[0,1,2,9,10]],np.array([[int(r['good'])] for r in train]),12)
    joined=[];out=[];choices=[];tags_eval=[]
    for decision in csvrows(RES/'decisions.csv'):
        p=decision['case'];case=cases[p];doc=byid[case['conversation_id']];h=doc['conversation_history']
        ts=[reviews[p,k]['reply'] for k in KEYS]
        assert ts[:2]==[doc['anno_llm_responses'][case[k]]['response'] for k in 'AB']
        orig=[list(bp.label(doc['anno_llm_responses'][case[k]])) for k in 'AB']
        pred=choose(h,ts[:2],model)
        assert all(pred['choices'][k]==decision[k] for k in POLICIES)
        assert pred['initial']==1 and pred['route']==case['route']
        x,z=matrix(h,ts)
        tags_hat,q=scores(x,z,model)
        np.testing.assert_allclose(q[:2],[t['quality'] for t in pred['estimates']])
        qb=apply(x[:,[0,1,2,9,10]],refit)[:,0]
        codes=[reviews[p,k]['code'] for k in KEYS]
        uniform=[grade_c(t,c,[],[],'uniform') for t,c in zip(ts,codes)]
        for i,k in enumerate(KEYS):
            tags_eval.append(dict(case=p,key=k,**dict(zip(TAG_NAMES,tags(reviews[p,k]['tag']))),
                        **dict(zip(['pred_'+s for s in TAG_NAMES],tags_hat[i])),old_score=x[i,0],quality=q[i],
                        strict=uniform[i][0],base_refit=qb[i]))
        arm_rows={}
        wide=dict(case=p,review=reviews[p,'A']['id'],source=case['source'],route=case['route'],history=h,
                  A=ts[0],B=ts[1],A_good=orig[0][0],B_good=orig[1][0],old_arm=decision['adaptive'],new_arm=decision['value'])
        for i,a in enumerate(ARMS,2):
            ix=[0,1,i]
            old,new,u,v=rank(x[ix],q[ix])
            base=rank(x[ix],qb[ix])[1]
            margin=int(gate_choice((.5*np.array(u)-[0,.08,.08])[None])[0])
            picks=dict(zip(RANKS,[old,margin,base,new,guard_c(u,q[ix]),guard_c(u,q[ix],True)]))
            run=gen[p,a]
            assert run['reply']==ts[i]
            choices.append(dict(case=p,arm=a,**{r:'ABC'[j] for r,j in picks.items()},old_B=u[1],old_C=u[2],
                        new_B=v[1],new_C=v[2],q_A=q[0],q_B=q[1],q_C=q[i]))
            wide[a+'_C']=ts[i];wide[a+'_code']=codes[i]
            for mode in ('primary','uniform','relaxed'):
                ab=orig if mode=='primary' else [grade_c(ts[j],codes[j],[],[],mode) for j in (0,1)]
                c=grade_c(ts[i],codes[i],ts[:2],ab,mode)
                fail=1-max(t[0] for t in ab);bad=fail*(1-c[0])
                for r,j in picks.items():
                    g,l=(ab+[c])[j]
                    if mode=='primary' and r in ('old','value','guard_c'):
                        wide[a+'_'+r+'_pick']='ABC'[j]
                        wide[a+'_'+r+'_good']=g
                    arm_rows[a,r,mode]=dict(arm=a,pick='ABC'[j],a_good=ab[0][0],ab_fail=fail,
                        good=g,lost=ab[0][0]*(1-g),fixed=(1-ab[0][0])*g,rescue=fail*g,
                        leak=l,miss=1-bad-g,all_fail=bad,use_c=int(j==2),swapped=int(j!=0),
                        wrong=int(j!=0 and not g),tokens=run['input_tokens']+run['output_tokens'])
        for mode in ('primary','uniform','relaxed'):
            for pol in POLICIES:
                for r in RANKS:
                    out.append(dict(mode=mode,case=p,policy=pol,ranker=r,**arm_rows[decision[pol],r,mode]))
        for name,pol,r in [('before','adaptive','old'),('after','value','value'),('guard','value','guard_c')]:
            result=arm_rows[decision[pol],r,'primary']
            wide[name+'_reply']=ts['AB'.index(result['pick']) if result['pick']!='C' else KEYS.index(result['arm'])]
            wide[name+'_good']=result['good'];wide[name+'_leak']=result['leak']
        joined.append(wide)
    for filename,rs in [('cases',joined),('outcomes',out),('ranks',choices),('predictions',tags_eval)]:
        write(RES/(filename+'.csv'),rs)
    diagnostics=[]
    for name,k in [(s,'pred_'+s) for s in TAG_NAMES]+[('strict',m) for m in ['old_score','base_refit','quality']]:
        y=np.array([d[name] for d in tags_eval]);v=np.array([d[k] for d in tags_eval])
        delta=v[y==1,None]-v[y==0];tp=((v>=.5)&(y==1)).sum()
        diagnostics.append(dict(target=name,score=k,n=len(y),positive=y.sum(),pred_pos=(v>=.5).sum(),
                 auc=((delta>0)+.5*(delta==0)).mean() if delta.size else '',
                 f1=2*tp/max(y.sum()+(v>=.5).sum(),1),brier=np.mean((v-y)**2)))
    write(RES/'diagnostics.csv',diagnostics)
    return out,{p for (p,a),r in gen.items() if r['stop']=='limit'}
def summarize(out,limit):
    totals=[];stats=[]
    for mode in ['primary','uniform','relaxed','uncapped']:
        by=defaultdict(list)
        for d in out:
            if mode=='uncapped' and d['case'] in limit:continue
            if d['mode']==('primary' if mode=='uncapped' else mode):
                by[d['policy'],d['ranker']].append(d)
        ids=[d['case'] for d in by['adaptive','old']];n=len(ids)
        boot=np.random.default_rng(134).multinomial(n,[1/n]*n,size=10000)/n
        def mat(key):return np.array([[r[m] for m in METRICS] for r in by[key]])
        for k,rows in by.items():
            pol,r=k
            assert [d['case'] for d in rows]==ids and len(set(ids))==n
            a=mat(k)
            totals.append(dict(scope=mode,policy=pol,ranker=r,n=n,a_good=sum(t['a_good'] for t in rows),
                       ab_fail=sum(t['ab_fail'] for t in rows),**dict(zip(METRICS,a.sum(0)))))
            refs={('adaptive','old'),(pol,'old'),('value','value'),('control','old'),(pol,'guard_margin')}
            for ref in sorted(refs-{k}):
                dif=a-mat(ref)
                lo,hi=np.quantile(boot@dif,[.025,.975],axis=0)
                for j,m in enumerate(METRICS):
                    plus=int((dif[:,j]>0).sum());minus=int((dif[:,j]<0).sum())
                    stats.append(dict(scope=mode,policy=pol,ranker=r,ref_policy=ref[0],ref_ranker=ref[1],
                                      metric=m,n=n,increased=plus,decreased=minus,delta=dif[:,j].mean(),
                                      low=lo[j],high=hi[j],exact_p=exact(plus,minus) if m!='tokens' else ''))
    write(RES/'totals.csv',totals);write(RES/'paired.csv',stats)
if __name__=='__main__':summarize(*metric_rows(sys.argv[1]))
