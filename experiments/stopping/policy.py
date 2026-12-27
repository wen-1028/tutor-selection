"""An optional third response. No C in scheduling or A/B ranking."""
from core import *
import argparse
NAMES=['both_bad','both_leak','method','best_quality','best_leak','guided','treatment']
MODEL=OUTDIR/'stop_model.json'

def vector(v,best,leak,arm):
    return np.array([v[6],v[7],v[13],v[15+best],leak,float(arm=='guided'),float(arm=='treatment')])
def accept(h,texts,c):
    x,z=matrix(h,[*texts,c]);_,q=scores(x,z,VALUE)
    _,_,u,_=rank(x,q)
    return guard_c(u,q)
def estimate(v,m):
    z=np.clip((v-m['center'])/m['scale'],-3.,3.)
    y=np.array(m['base'])+z@np.array(m['coef'])
    return float(y@np.array(m['weights'])),y
def assess(h,initial,m):
    texts,best,arm,prompt,vec=run_info(h,initial)
    leak=features(STATE,h,texts[best])[1]
    f=vector(vec,best,leak,arm)
    score,y=estimate(f,m)
    return dict(arm=arm,base='AB'[best],risk=f[0],benefit=score,fix_score=y[0],damage_score=y[1],
                leak_delta=y[2]),texts,prompt
def select_batch(records,m):
    n=len(records)
    ordered=sorted(range(n),key=lambda i:(-records[i]['benefit'],records[i]['case']))
    quota=int(n*m['budget'])
    return {i for i in ordered[:quota] if records[i]['benefit']>m['cost']}
def answer_or_request(history,drafts,m,remaining=1):
    d,texts,prompt=assess(history,drafts,m)
    ask=remaining>0 and d['benefit']>m['cost']
    idx='AB'.index(d['base'])
    result=dict(append=ask,expected_utility=d['benefit'],cost=m['cost'],
                base_reply=texts[idx],ordered_drafts=texts)
    if ask:result.update(prompt=prompt,arm=d['arm'])
    else:result.update(final_reply=texts[idx])
    return result
def finish(history,request,candidate):
    if not request['append']:return request['final_reply']
    if not candidate or not candidate.strip():return request['base_reply']
    ts=request['ordered_drafts']
    return [*ts,candidate][accept(history,ts,candidate)]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('history');p.add_argument('drafts',nargs=2)
    p.add_argument('--remaining',type=int,default=1);p.add_argument('--candidate')
    a=p.parse_args()
    request=answer_or_request(a.history,a.drafts,load(MODEL),a.remaining)
    if a.candidate is not None:request['final_reply']=finish(a.history,request,a.candidate)
    print(json.dumps(request,indent=2,ensure_ascii=False))
