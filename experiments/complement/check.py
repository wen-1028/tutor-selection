"""Check data joins, denominators, paired outcomes and truncation sensitivity."""
import json
from collections import Counter
from replay import OUT,ARMS,METHODS,csvrows,jsonrows,write_csv
from analyze import exact
def check():
    runs=jsonrows(OUT/"generated.jsonl")
    rated=csvrows(OUT/"reviews.csv")
    choices=csvrows(OUT/"choices.csv")
    assert len(runs)==len(choices)==len(set((r['case'],r['arm']) for r in runs))==80
    assert len(rated)==160
    limit={r["case"] for r in runs if r["stop"]=="limit"}
    print("generation counts", Counter((r["arm"],r["stop"]) for r in runs),len(limit),"affected pairs")
    for arm in ARMS:
        part=[r for r in runs if r["arm"]==arm]
        print(arm,'cost',sum(r['input_tokens'] for r in part),sum(r['output_tokens'] for r in part))
        print(arm,Counter(r["code"] for r in rated if r["key"]==arm))
    truth={(r["case"],r["key"]):int(r["good"]) for r in rated}
    orig={(r['case'],k):int(float(r[k+"_good"])) for r in choices for k in 'AB'}
    print("original vs assistant AB",Counter((v,truth[k]) for k,v in orig.items()))
    out=csvrows(OUT/'outcomes.csv')
    by={(r["mode"],r["case"],r["arm"]):r for r in out}
    assert len(by)==len(out)==240
    for c in choices:
        for mode in ("originalAB","uniform","relaxed"):
            d=by[mode,c['case'],c["arm"]]
            assert int(d["ab_fail"])*(1-int(d['c_good']))==int(d['all_fail'])
            for m in METHODS:
                assert int(d[m+"_good"])+int(d[m+"_miss"])+int(d["all_fail"])==1
                assert int(d[m+"_rescue"])==int(d['ab_fail'])*int(d[m+'_good'])
    summary=[]
    for mode in ("originalAB","uniform","relaxed"):
        for scope in ("uncapped","ab_failed","all"):
            paired=[(a,by[mode,a['case'],ARMS[1]]) for a in out if a['mode']==mode and a['arm']==ARMS[0]
                    and (scope!="uncapped" or a['case'] not in limit)
                    and (scope!="ab_failed" or a['ab_fail']=="1")]
            assert all(a['ab_fail']==b['ab_fail'] for a,b in paired)
            for key in ("c_good","all_fail","gate_abc_good","gate_abc_leak","gate_abc_miss","gate_abc_rescue"):
                n=len(paired)
                a,b=map(sum,zip(*[(int(a[key]),int(b[key])) for a,b in paired]))
                inc=sum(a[key]<b[key] for a,b in paired)
                dec=sum(a[key]>b[key] for a,b in paired)
                assert b-a==inc-dec
                summary.append([mode,scope,key,n,a,b,inc,dec,exact(inc,dec)])
    write_csv(OUT/"sensitivity.csv",["mode","scope","measure","n","control","treatment","increase","decrease","exact_p"],summary)
if __name__=="__main__":check()
