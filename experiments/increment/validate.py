"""Validate paired decisions, including replay of the training-only out-of-fold estimates."""
from value import *
from evaluate_value import POLICIES,RANKS

def audit():
    raw=csvrows(RES/'outcomes.csv')
    assert len(raw)==len(POLICIES)*len(RANKS)*28*3
    index={(r['case'],r['mode'],r['policy'],r['ranker']):r for r in raw}
    assert len(index)==len(raw)
    cases=csvrows(RES/'cases.csv')
    assert len(cases)==28
    for d in cases:
        for name,pol,r in [('before','adaptive','old'),('after','value','value'),('guard','value','guard_c')]:
            r=index[d['case'],'primary',pol,r]
            assert d[name+'_good']==r['good'] and d[name+'_leak']==r['leak']
            assert d[name+'_reply']==d[r['pick'] if r['pick']!='C' else r['arm']+'_C']
        for k in ARMS:
            t=index[d['case'],'primary',k,'old']
            v=index[d['case'],'primary',k,'value']
            assert t['all_fail']==v['all_fail']
    for d in raw:
        assert int(d['a_good'])+int(d['fixed'])-int(d['lost'])==int(d['good'])
        assert int(d['good'])+int(d['miss'])+int(d['all_fail'])==1
        assert int(d['rescue'])==int(d['ab_fail'])*int(d['good'])
    for d in csvrows(RES/'totals.csv'):
        assert int(d['good'])+int(d['all_fail'])+int(d['miss'])==int(d['n'])
        assert int(d['good'])==int(d['a_good'])+int(d['fixed'])-int(d['lost'])
    assert len(csvrows(RES/'predictions.csv'))==140
    print('28 test groups, 140 replies,',len(index),'records verified')

def oof():
    old={r['case']:r for r in csvrows(OUT/'cases.csv')}
    guided={r['case']:r for r in csvrows(OUT/'guided/cases.csv')}
    y={(r['case'],r['key']):int(r['good']) for r in csvrows(RES/'training.csv')}
    acc=defaultdict(Counter)
    for row in jsonrows(RES/'training_oof.jsonl'):
        p=row['case'];d=old[p];h=d['history']
        for arm in ARMS:
            ts=[d['A'],d['B'],guided[p]['reply'] if arm=='guided' else d[arm+'_C']]
            x=np.stack([features(STATE,h,t) for t in ts])
            q=np.array(row['quality'])[[0,1,KEYS.index(arm)]]
            a,b,u,v=rank(x,q)
            yy=[y[p,k] for k in ['A','B',arm]]
            assert ('ABC'[a]==(guided[p]['pick'] if arm=='guided' else d[arm+'_pick']))
            for method,j in [('old',a),('value',b),('guard_c',guard_c(u,q)),('guard_margin',guard_c(u,q,True))]:
                acc[arm,method].update(dict(n=1,good=yy[j],lost=yy[0]*(1-yy[j]),fixed=(1-yy[0])*yy[j],
                    rescue=(1-max(yy[:2]))*yy[j],selected_c=int(j==2)))
    write(RES/'dev_oof.csv',[dict(arm=a,ranker=r,**v) for (a,r),v in acc.items()])
if __name__=='__main__':
    audit();oof()
