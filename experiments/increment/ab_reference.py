"""Check whether paying for C added any successes over the same frozen A/B gate."""
from shared import *
def main(path):
    test,_=groups(path)
    docs={d['conversation_id']:d for d in test}
    rows=[]
    cases={d['case']:d for d in csvrows(RES/'cases.csv')}
    for d in csvrows(RES/'manifest.csv'):
        p=d['case'];r=docs[d['conversation_id']];c=cases[p]
        x=np.stack([features(STATE,c['history'],c[k]) for k in 'AB'])
        gain,risk=GATE.predict(x[:1],x[1:])
        k='B' if gain[0]>1.5*risk[0] else 'A'
        g,l=bp.label(r['anno_llm_responses'][d[k]])
        ag,al=bp.label(r['anno_llm_responses'][d['A']])
        rows.append(dict(case=p,initial_good=ag,initial_leak=al,pick=k,good=g,leak=l,
                         lost=int(ag and not g),fixed=int(g and not ag),
                         guard_gain=int(c['guard_good'])-g,guard_leak_change=int(c['guard_leak'])-l))
    write(RES/'ab_reference.csv',rows)
    print({k:sum(d[k] for d in rows) for k in rows[0] if k not in ('pick','case')})
if __name__=='__main__':main(sys.argv[1])
