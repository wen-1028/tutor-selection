from common import *
import re,random,secrets

def prepare():
    for k,v in load(OUT/'freeze.json').items():assert sha(OUT/k)==v
    data=jsonrows(OUT/'prompts.jsonl')
    outputs=jsonrows(OUT/'generated.jsonl')
    gen={(r['case'],r['arm']):r for r in outputs}
    assert len(gen)==len(outputs)==96
    path=OUT/'key.json'
    seed=load(path)['seed'] if path.exists() else int((Path(__file__).resolve().parent/'results'/'seed.txt').read_text())
    rng=random.Random(seed)
    rng.shuffle(data)
    key={};rows=[]
    for i,d in enumerate(data,1):
        ctx=json.loads(d['control'].split('\n',1)[1])
        p=d['case']
        texts=dict(zip('AB',ctx['previous_drafts']))
        for a in ARMS:
            row=gen[p,a]
            assert row['prompt_sha']==hashlib.sha256(d[a].encode()).hexdigest()
            texts[a]=row['reply']
        order=list(texts)
        rng.shuffle(order)
        mid=f'R{i:02}'
        key[mid]=dict(case=p,order=order)
        rows.append(dict(id=mid,history=ctx['dialogue'],replies=[texts[k] for k in order]))
    if path.exists():
        assert load(path)['items']==key and jsonrows(OUT/'masked.jsonl')==rows
    else:
        dump(path,dict(seed=seed,items=key))
        lines(OUT/'masked.jsonl',rows)
def show(start,end):
    for d in jsonrows(OUT/'masked.jsonl')[start-1:end]:
        def short(x):
            return ' '.join(x.replace('Tutor: Hi, could you please provide a step-by-step solution for the question below? The question is:','Q:').replace('Tutor:','T:').replace('Student:','S:').split())
        print(d['id'],short(d['history']))
        for i,t in enumerate(d['replies'],1):print(i,short(t))
if __name__=='__main__':
    if len(sys.argv)==1:prepare()
    else:show(*map(int,sys.argv[1:]))
