from policy import *
def main(path):
    dev=csvrows(OUT/'cases.csv');manifest={d['case']:d for d in csvrows(OUT/'manifest.csv')}
    oof={d['case']:d for d in jsonrows(RES/'training_oof.jsonl')}
    g={d['case']:d for d in csvrows(OUT/'guided/cases.csv')}
    orig={(d['case'],d['arm']):d for d in csvrows(OUT/'outcomes.csv') if d['mode']=='primary'}
    raw=bp.load(path);index={r['conversation_id']:r for r in raw}
    assert len(dev)==len(oof)==48
    assert len({bp.group(index[d['conversation_id']]) for d in manifest.values()})==48
    old=[' '.join(r['conversation_history'].lower().split()) for r in raw]
    assert not any(r['history'].split('\n')[0][7:].lower() in t for r in tasks() for t in old)
    train=[];X=[];Y=[]
    for d in dev:
        p=d['case'];man=manifest[p];h=d['history'];texts=[d['A'],d['B']]
        r=index[man['conversation_id']]
        ab=[bp.label(r['anno_llm_responses'][man[k]]) for k in 'AB']
        v=oof[p]['x']
        x=np.stack([features(STATE,h,t) for t in texts])
        gain,risk=GATE.predict(x[:1],x[1:]);best=int(gain[0]>1.5*risk[0])
        good,leak=ab[best]
        for i,arm in enumerate(ARMS):
            label=g[p] if arm=='guided' else orig[p,arm]
            c=g[p]['reply'] if arm=='guided' else d[arm+'_C']
            q=np.array(oof[p]['quality'])[[0,1,i+2]]
            _,_,u,_=rank(np.vstack([x,features(STATE,h,c)]),q)
            j=guard_c(u,q)
            assert j in (best,2)
            a,b=(ab+[(int(label['c_good']),int(label['c_leak']))])[j]
            f=vector(v,best,x[best,1],arm)
            y=[int(a>good),int(a<good),b-leak]
            train.append(dict(case=p,arm=arm,baseline='AB'[best],choice='ABC'[j],**dict(zip(NAMES,f)),fix=y[0],damage=y[1],leak_delta=y[2]))
            X.append(f);Y.append(y)
    fit_and_check(np.array(X),np.array(Y))
    write(OUTDIR/'training.csv',train)

def cached():
    rows=csvrows(OUTDIR/'training.csv')
    assert len(rows)==len({(r['case'],r['arm']) for r in rows})==144
    assert len({r['case'] for r in rows})==48
    data=lambda keys:np.asarray([[float(r[k]) for k in keys] for r in rows])
    fit_and_check(data(NAMES),data(['fix','damage','leak_delta']))

def fit_and_check(X,Y):
    m=fit_ridge(X,Y,list(range(len(NAMES))))
    m.update(features=NAMES,weights=[1.,-1.5,-.5],cost=.02,budget=.30)
    if MODEL.exists():assert load(MODEL)==m
    else:dump(MODEL,m)
    print(len(Y),'paired training rows',Y.sum(0),'nonzero',np.count_nonzero(Y,axis=0))
if __name__=='__main__':
    if sys.argv[1:]==['--cached']:cached()
    else:main(sys.argv[1])
