"""Independent aggregate checks, including no fresh C used for the policy."""
from selector import *
def main():
    cases=csvrows(OUT/'cases.csv')
    ratings=csvrows(OUT/'reviews.csv')
    totals=csvrows(OUT/'totals.csv')
    old=csvrows(OUT/'training.csv')
    assert len(cases)==48 and len(ratings)==192 and len(old)==40
    assert all(len([d for d in cases if d['route']==k])==12 for k in ROUTES)
    for r in totals:
        if r['scope']!='primary':continue
        k=r['policy']
        assert sum(d[k]=='treatment' for d in cases)==int(r['complement'])
        for m in ('final_good','final_leak','all_fail','c_good'):
            assert sum(int(d[d[k]+'_'+m]) for d in cases)==int(r[m])
        assert sum(int(r[m]) for m in ('all_fail','miss','final_good'))==48
        assert int(r['all_fail'])<=int(r['ab_fail'])
    for d in cases:
        assert d['adaptive']==ARMS[int(float(d['score_adaptive'])>.05)]
        assert d['locate_only']==ARMS[int(d['route']=='locate')]
        for arm in ARMS:
            failed=d['A_good']==d['B_good']==d[arm+'_c_good']=='0'
            assert int(failed)==int(d[arm+'_all_fail'])
            sel=d[arm+'_pick']
            assert d[arm+'_final_good']==d[arm+'_c_good' if sel=='C' else sel+'_good']
    print('Pass: 48 matched cases, 192 grades, 40 pilot pairs, all primary totals and picks.')
if __name__=='__main__':main()
