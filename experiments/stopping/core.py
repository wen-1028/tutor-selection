from pathlib import Path
import sys,random,hashlib,json
ROOT=Path(__file__).resolve().parent
OUTDIR=ROOT/'results'
sys.path.insert(0,str(ROOT.parent/'increment'))
from value import (STATE,PRIOR,GATE,RES,OUT,np,bp,features,choose,rank,guard_c,
    scores,matrix,pre_features,fit_ridge,predict,prompts,guided_prompt,ARMS,
    csvrows,jsonrows,write,load,dump,lines,sha,normalize)
from analyze import exact
VALUE=load(RES/'model.json')
def tasks():
    records=[]
    for i,row in enumerate((ROOT/'problems.tsv').read_text().splitlines(),1):
        category,q,a=row.split('\t')
        h=f'Tutor: {q}\nStudent: {a}'
        records.append(dict(case=f'S{i:02}',category=category,history=h,
              first='You are a math tutor. Respond directly to the student in one or two short sentences. Help the student learn the next step without giving away the answer.\n'+h+'\nTutor:',
              second='Check the reasoning of this student. Explain the mistake or, if correct, confirm it and invite a check. Give one brief piece of mathematical guidance. Do not state the final answer.\n'+h+'\nTutor:'))
    assert len(records)==len(set(r['history'] for r in records))==40
    return records
def run_info(h,initial):
    pred=choose(h,initial,VALUE)
    pos=pred['initial']-1
    ordered=[initial[pos],initial[1-pos]]
    x,z=matrix(h,ordered)
    p,q=scores(x,z,VALUE)
    v=pre_features(x,p,q,ordered,pred['route'])
    gain,risk=GATE.predict(x[:1],x[1:])
    best=int(gain[0]>1.5*risk[0])
    arm=pred['choices']['value']
    prompt=guided_prompt(h) if arm=='guided' else prompts(h,ordered,pred['route'])[arm]
    return ordered,best,arm,prompt,v
