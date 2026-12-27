from shared import *
import secrets

def mask():
    for name,digest in load(RES/'freeze.json').items():assert sha(RES/name)==digest
    generated=jsonrows(RES/'generated.jsonl')
    runs={(d['case'],d['arm']):d for d in generated}
    assert len(runs)==len(generated)==84
    assert load(RES/'config.json')['prompts']==sha(RES/'prompts.jsonl')
    keypath=RES/'key.json'
    seed=load(keypath)['seed'] if keypath.exists() else int((Path(__file__).resolve().parent/'results'/'seed.txt').read_text())
    rng=random.Random(seed)
    jobs=jsonrows(RES/'prompts.jsonl')
    rng.shuffle(jobs)
    cards=[];key={}
    for i,d in enumerate(jobs,1):
        p=d['case'];mid=f'J{i:02d}'
        ctx=json.loads(d['control'].split('\n',1)[1])
        texts=dict(zip('AB',ctx['previous_drafts']))
        for a in ARMS:
            assert runs[p,a]['prompt_sha']==hashlib.sha256(d[a].encode()).hexdigest()
            texts[a]=runs[p,a]['reply']
        order=list(KEYS);rng.shuffle(order)
        key[mid]=dict(case=p,order=order)
        cards.append(dict(id=mid,history=ctx['dialogue'],replies=[texts[k] for k in order]))
    if keypath.exists():
        assert load(keypath)['items']==key and jsonrows(RES/'masked.jsonl')==cards
    else:
        dump(keypath,dict(seed=seed,items=key))
        lines(RES/'masked.jsonl',cards)
    return key,cards
def read():
    k,c=mask();by={r['id']:r for r in c}
    out={}
    for line in (RES/'ratings.txt').read_text().splitlines():
        mid,*codes=line.split()
        assert len(codes)==5 and all(re.fullmatch('[GPVMU]L?[012][012345]',s) for s in codes),line
        seen={}
        for j,(key,code,t) in enumerate(zip(k[mid]['order'],codes,by[mid]['replies']),1):
            assert seen.setdefault(normalize(t),code)==code,(mid,j)
            p=k[mid]['case']
            out[p,key]=dict(case=p,key=key,id=mid,position=j,code=code[:-1],tag=int(code[-1]),reply=t)
    assert len(out)==140
    write(RES/'reviews.csv',list(out.values()))
    return out
if __name__=='__main__':
    _,cards=mask()
    if len(sys.argv)>1:
        def short(s):
            return normalize(s.replace('Tutor: Hi, could you please provide a step-by-step solution for the question below? The question is:','Q:').replace('Tutor:','T:').replace('Student:','S:'))
        for d in cards[int(sys.argv[1])-1:int(sys.argv[2])]:
            print(d['id'],short(d['history']))
            for j,t in enumerate(d['replies'],1):print(j,short(t))
