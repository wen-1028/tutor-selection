"""Independent checks on scheduling, efficacy and the value of the third response."""
from evaluate import *
from collections import Counter

def verify():
    totals={(r['scope'],r['policy']):r for r in csvrows(OUTDIR/'totals.csv')}
    model=load(MODEL)
    summary=[];audits=[];sources=[]
    for scope,folder in [('primary',OUTDIR),('long',OUTDIR/'long')]:
        table=csvrows(folder/'cases.csv')
        assert len(table)==len({r['case'] for r in table})==40
        log={(r['case'],r['arm']):r for r in jsonrows(folder/'generated.jsonl')}
        eligible=sorted([r for r in table if float(r['benefit'])>model['cost']],key=lambda r:(-float(r['benefit']),r['case']))
        chosen=set(r['case'] for r in eligible[:12])
        assert len(chosen)<=12
        pairs=[]
        for row in table:
            p=row['case']
            texts=[log[p,k]['reply'] for k in ['first','second']]
            assert row['C']==log[p,'third']['reply']
            actual=answer_or_request(row['history'],texts,model,int(p in chosen))
            assert actual['append']==bool(int(row['request']))
            assert finish(row['history'],actual,row['C'])==row[row['selected']]
            assert finish(row['history'],actual,'')==row[row['base']]
            stopped=answer_or_request(row['history'],texts,model,0)
            assert not stopped['append'] and 'prompt' not in stopped
            X=np.stack([features(STATE,row['history'],row[k]) for k in 'AB'])
            gain,risk=GATE.predict(X[:1],X[1:])
            assert row['base']==('B' if gain[0]>1.5*risk[0] else 'A')
            assert row['post'] in ('C',row['base'])
            good=lambda k:int(row[k+'_code']=='G')
            a=max(good('A'),good('B'))
            pairs.append(dict(scope=scope,case=p,has_ab=a,has_abc=max(a,good('C')),novel=(1-a)*good('C'),
                         duplicate=int(normalize(row['C']) in (normalize(row['A']),normalize(row['B']))),
                         initial=good('A'),ab_lost=good('A')*(1-good(row['base'])),
                         ab_fixed=(1-good('A'))*good(row['base']),before=good(row['base']),always=good(row['post']),adaptive=good(row['selected']),
                         any_cap=int(row['capped'])))
        audits.extend(pairs)
        # Diagnostics by original prompt order, before ranking reorders A and B.
        for arm in ['first','second','third','base','post','selected']:
            labels=[]
            for r in table:
                if arm in ('base','post','selected'):
                    k=r[arm]
                    src=next(a for a in ('first','second','third') if log[r['case'],a]['reply']==r[k])
                    if k=='C':src='third'
                else:
                    src=arm
                    k=next(k for k in 'ABC' if log[r['case'],src]['reply']==r[k])
                labels.append((r[k+'_code'],log[r['case'],src]['stop']=='limit'))
            sources.append(dict(scope=scope,source=arm,n=len(labels),
                good=sum(y=='G' for y,_ in labels),leak=sum('L' in y for y,_ in labels),
                capped=sum(cap for _,cap in labels),good_uncapped=sum(y=='G' and not cap for y,cap in labels)))
        sm={k:sum(r[k] for r in pairs) for k in list(pairs[0])[2:]}
        print(scope,sm)
        for pol,key in [('stop','base'),('always','post'),('adaptive','selected')]:
            agg=totals[scope,pol]
            is_called=lambda d:pol=='always' or (pol=='adaptive' and d['case'] in chosen)
            assert sum(is_called(r) for r in table)==float(agg['extra'])
            assert sum(r[r[key]+'_code']=='G' for r in table)==float(agg['good'])
            assert sum('L' in r[r[key]+'_code'] for r in table)==float(agg['leak'])
            assert sum(int(r['first_tokens'])+is_called(r)*int(r['c_tokens']) for r in table)==float(agg['total_tokens'])
            assert float(agg['good'])==sm['before']+float(agg['fixed'])-float(agg['lost'])
        summary.append(dict(scope=scope,**sm,eligible=len(eligible),unusable_math=sum(r[k+'_code'][0]=='M' for r in table for k in 'ABC')))
    write(OUTDIR/'sources.csv',sources)
    write(OUTDIR/'coverage.csv',summary);write(OUTDIR/'audit.csv',audits)
    print('Verified both replays, A/B baseline, budget, fallback, labels and token totals.')
if __name__=='__main__':verify()
