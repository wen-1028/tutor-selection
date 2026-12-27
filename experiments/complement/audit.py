"""Supplementary duplicate and branch audits. No fitting, rewriting or rescoring."""
import json
from collections import Counter
from replay import OUT, ARMS, PROMPTS, csvrows, jsonrows, write_csv
from analyze import exact

def save(name,records):
    keys=list(records[0])
    assert all(list(row)==keys for row in records)
    write_csv(OUT/name,keys,[list(r.values()) for r in records])

def norm(text):
    return " ".join(text.split())

def main():
    generated={(r["case"],r["arm"]):r for r in jsonrows(OUT/"generated.jsonl")}
    decisions={(r["case"],r["arm"]):r for r in csvrows(OUT/"choices.csv")}
    reviews={(r["case"],r["key"]):r for r in csvrows(OUT/"reviews.csv")}
    scores={(r["case"],r["arm"]):r for r in csvrows(OUT/"scores.csv") if r["candidate"]=="C"}
    outcomes={(r["case"],r["arm"]):r for r in csvrows(OUT/"outcomes.csv") if r["mode"]=="originalAB"}
    assert generated.keys()==decisions.keys()==scores.keys()==outcomes.keys()
    details=[]
    updated={}
    for item in jsonrows(PROMPTS):
        p=item["case"]
        ctx=json.loads(item["control"].split("\n",1)[1])
        ref=decisions[p,ARMS[0]]
        row=dict(case=p,route=ref["route"],source=ref["source"],fold=ref["fold"],
                 review_id=reviews[p,'A']['review_id'],dialogue=ctx["dialogue"])
        for k in 'AB':
            row[k]=reviews[p,k]["reply"]
            row[k+"_original_good"]=int(float(ref[k+"_good"]))
            row[k+"_code"]=reviews[p,k]["code"]
        for arm in ARMS:
            pair=(p,arm)
            ch=decisions[pair]
            r=reviews[pair]
            o=outcomes[pair]
            pick=ch["gate_abc"]
            same=[k for k in 'AB' if norm(row[k])==norm(r['reply'])]
            assert all(ch[k+suffix]==ref[k+suffix] for k in "AB" for suffix in ["_good","_leak"])
            fixed={metric:int(o[metric]) for metric in ['c_good','all_fail','gate_abc_good','gate_abc_leak']}
            if same:
                assert len({(ch[k+"_good"],ch[k+"_leak"]) for k in same})==1
                fixed["c_good"]=row[same[0]+"_original_good"]
                fixed["all_fail"]=int(o["ab_fail"])*(1-fixed["c_good"])
                if pick=="C":
                    fixed["gate_abc_good"]=fixed["c_good"]
                    fixed["gate_abc_leak"]=int(float(ch[same[0]+"_leak"]))
            updated[pair]=fixed
            extra=dict(C=r["reply"],code=r["code"],stop=generated[pair]['stop'],copy_of="".join(same),
                       C_utility=scores[pair]["risk_utility"],pick=pick,all_fail=o["all_fail"],
                       final_good=o["gate_abc_good"],final_leak=o["gate_abc_leak"],
                       copy_adjusted_fail=fixed["all_fail"])
            row.update({arm+"_"+key:v for key,v in extra.items()})
        details.append(row)
    save("cases.csv",details)
    assert len(details)==len({d['case'] for d in details})==40
    for arm in ARMS:
        selected=[r for r in details if r[arm+'_pick']=='C']
        print(arm,'picked',len(selected),'good',sum(int(r[arm+'_final_good']) for r in selected),
              'copies',[r['case'] for r in details if r[arm+'_copy_of']])
        print('action codes',Counter(r[arm+'_code'][0] for r in details if r['route']=='action'))
        print('source',Counter(r['source'] for r in details))
        print('leak switches',Counter((r[arm+'_final_good'],r[arm+'_final_leak'])
              for r in details if r['control_final_leak']!=r['treatment_final_leak']))
    summaries=[]
    for name,data in [('copy_adjusted',updated),('originalAB',outcomes)]:
        for policy in ['all_routes','locate_only']:
            for k in ['all_fail','c_good','gate_abc_good','gate_abc_leak']:
                def value(d,a):
                    return int(data[d['case'],a][k])
                pairs=[(value(d,ARMS[0]),value(d,ARMS[int(policy=='all_routes' or d['route']=='locate')])) for d in details]
                a,b=map(sum,zip(*pairs))
                inc=sum(y>x for x,y in pairs)
                dec=sum(y<x for x,y in pairs)
                summaries.append(dict(mode=name,policy=policy,metric=k,n=len(pairs),control=a,proposed=b,
                                      increased=inc,decreased=dec,exact_p=exact(inc,dec) if policy=='all_routes' else ''))
    save("supplement.csv",summaries)
    print('quality transitions',Counter((r['control_final_good']+r['control_final_leak'],r['treatment_final_good']+r['treatment_final_leak']) for r in details))
    print('changed copy',[(p,a) for (p,a),m in updated.items() if any(int(outcomes[p,a][k])!=v for k,v in m.items())])
if __name__=="__main__":
    main()
