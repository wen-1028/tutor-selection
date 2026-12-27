"""Dialogue-relative incremental teaching signals and replacement decisions."""
from shared import *
from difflib import SequenceMatcher
import argparse

TAG_NAMES=['repeat','method','relevant']
ACTIONS=r'\b(add|subtract|divide|multiply|count|sum|product|difference|times|place value|instead of|rather than|compare|convert|borrow|regroup|distribute|reverse|separate|split|double|group|draw|substitute|using|break down|estimate|round|recalculate)\w*\b'
CHECK=r'\b(check|verify|recheck|again|sure|clarify|double.check|look at|review)\b'
COMMON=set('a am an the is are was were will what would could should it that do does did how many much i you they we and or for to of my your in this as be by on let can please have has so with there if which then at from total now find out number correct student tutor may calculate value result answer check verify calculation work again'.split())
def tags(n):
    return [int(bool(int(n)&v)) for v in (4,2,1)]
def words(t):return re.findall(r'[a-z]+|\d+(?:\.\d+)?',t.lower())
def fraction(s,t):return len(s&t)/max(1,len(s))
def overlap(s,t):return len(s&t)/max(1,len(s|t))
def sig(t):return set(words(t))-COMMON
def nums(t):return set(re.findall(r'\d+(?:\.\d+)?',t))
def pair(t):return set(zip(words(t),words(t)[1:]))
def calc(h,t,base):
    chunks=re.split(r'(?:Tutor|Student)\s*:',h,flags=re.I)
    turns=[normalize(c).lower() for c in chunks if c.strip()] or ['']
    last=turns[-1];teacher=turns[-2] if len(turns)>1 else ''
    txt=normalize(t).lower()
    query=txt.split('?')[0].split('.')[-1]
    tokens=set(words(txt));terms=sig(txt);digits=nums(txt)
    content=sig(h);previous=nums(h)
    action=set(re.findall(ACTIONS,txt))
    best=lambda fn:max(fn(a) for a in turns)
    vals=dict(
        length=np.log1p(len(words(txt))),question='?' in txt,single_question=txt.count('?')==1 and len(words(txt))<25,
        grounding=fraction(terms,content),last_student=overlap(terms,sig(last)),last_tutor=overlap(terms,sig(teacher)),
        max_overlap=best(lambda a:overlap(terms,sig(a))),max_phrase=best(lambda a:fraction(pair(txt),pair(a))),
        question_overlap=best(lambda a:overlap(sig(query),sig(a))) if '?' in txt else 0.,
        echo=best(lambda a:SequenceMatcher(None,words(a),words(txt),autojunk=False).ratio()),
        same_numbers=bool(digits) and digits==nums(teacher),number_grounding=fraction(digits,previous),
        new_numbers=np.log1p(len(digits-previous)),numbers=np.log1p(len(digits)),
        new_terms=np.log1p(len(terms-content)),shared_terms=np.log1p(len(terms&content)),
        math=bool(re.search(r'[=+*/×÷]|\d\s*[-−]',txt)),action=len(action),
        new_action=len(action-set(re.findall(ACTIONS,h.lower()))),
        generic_check=bool(re.search(CHECK,txt)),check_only=bool(re.search(CHECK,txt)) and not action and not digits,
        reasoning=bool(re.search(r'\b(because|since|means|instead|remember|where|why|however|but|not|mistake|error)\b',txt)),
        diversion=bool(re.search(r'move on|keep practicing|next problem|quadratic|as data|student:|tutor:|independently',txt)),
        praise=bool(re.search(r'great job|you.re correct|absolutely right|you are correct|that.s correct',txt)),
        completed=txt.endswith(('?','.','!','"')),student_steps=np.log1p(last.count('=')),
        old_good=base[0],old_leak=base[1],guidance=base[2],identifies=base[9],locates=base[10])
    return vals

def matrix(h,texts):
    x=np.stack([features(STATE,h,t) for t in texts])
    z=np.array([list(calc(h,t,b).values()) for t,b in zip(texts,x)],float)
    return x,z
def fit_heads(z,y,penalty):
    center=z.mean(0);scale=z.std(0).clip(min=.05)
    coef=[logistic((z-center)/scale,t,np.ones(len(z)),penalty=penalty) for t in y.T]
    return dict(center=center.tolist(),scale=scale.tolist(),coef=np.array(coef).tolist())
def apply(z,head):
    v=np.clip((z-head['center'])/head['scale'],-4,4)
    coef=np.array(head['coef'])
    return 1/(1+np.exp(-np.clip(coef[:,0]+v@coef[:,1:].T,-40,40)))
def stack_features(x,tagscores):
    return np.column_stack([x[:,[0,1,2,9,10]],tagscores])
def scores(x,z,model):
    probs=apply(z,model['heads'])
    q=apply(stack_features(x,probs),model['quality'])[:,0]
    return probs,q

def rank(x,q):
    assert len(x)==len(q)==3
    old=gate_scores(GATE,x[None])[0]
    # Keep a zero reference for A. Insufficient evidence favors the incumbent.
    new=.5*old+q-q[0]
    new[1:]-=.08
    return (int(gate_choice(old[None])[0]),int(gate_choice(new[None])[0]),
            old.tolist(),new.tolist())

def guard_c(u,q,margin_only=False):
    """Post-hoc experiment. Keep the original A/B decision unless C wins both checks."""
    best=int(u[1]>u[0])
    advantage=u[2]-u[best]
    if margin_only:
        return 2 if .5*advantage>.08 else best
    dq=q[2]-q[best]
    return 2 if advantage>0 and dq>0 and .5*advantage+dq>.08 else best

def pre_features(x,probs,q,texts,r):
    assert len(x)==len(probs)==len(q)==len(texts)==2
    return np.r_[design(x,texts,r,PRIOR['defects']),probs[:,0].min(),
                 probs[:,1].max(),probs[:,2].max(),q[0],q[1]]
def choose(history,drafts,model):
    if len(drafts)!=2 or not all(v.strip() for v in [history,*drafts]):raise ValueError('expected history and two nonempty replies')
    prior=decide(history,drafts,STATE,PRIOR)
    i=prior['initial']-1
    texts=[drafts[i],drafts[1-i]]
    x,z=matrix(history,texts)
    p,q=scores(x,z,model)
    route=prior['route']
    v=pre_features(x,p,q,texts,route)
    prev=load(OUT/'guided/demo_model.json')
    old_risk=predict(v[:12],prev['ridge'])@prev['weights']
    decisions={**{a:a for a in ARMS},'locate':prior['decisions']['locate_only'],
               'adaptive':prior['decisions']['adaptive'],
               'threshold':'guided' if prior['defects']['neither_good']>=.6 else 'control',
               'risk':'guided' if old_risk>prev['threshold'] else 'control'}
    deltas={}
    for name,m in model['routers'].items():
        d=predict(v,m)
        # Keep control when improvement over it is too small.
        j=int(np.argmax(np.r_[.05,d]))
        decisions[name]=ARMS[j]
        deltas[name]=dict(zip(ARMS[1:],d.tolist()))
    return dict(route=route,initial=i+1,choices=decisions,expected_advantage=deltas,
                estimates=[dict(**dict(zip(TAG_NAMES,a.tolist())),quality=float(b)) for a,b in zip(p,q)])

def cli():
    parser=argparse.ArgumentParser()
    parser.add_argument('history');parser.add_argument('drafts',nargs=2)
    parser.add_argument('--reply')
    parser.add_argument('--model',type=Path,default=RES/'model.json')
    parser.add_argument('--guard-c',action='store_true',help='Use exploratory C-only guard')
    parser.add_argument('--policy',choices=['adaptive','value','guided','control','treatment'],default='value')
    args=parser.parse_args()
    model=load(args.model)
    result=choose(args.history,args.drafts,model)
    i=result['initial']-1
    order=[i,1-i,2]
    texts=[args.drafts[i],args.drafts[1-i]]
    arm=result['choices'][args.policy]
    result['arm']=arm
    result['prompt']=guided_prompt(args.history) if arm=='guided' else prompts(args.history,texts,result['route'])[arm]
    result['estimate_order']=[i+1,2-i]
    if args.reply:
        texts.append(args.reply);x,z=matrix(args.history,texts)
        ps,q=scores(x,z,model);old,new,u,v=rank(x,q)
        result['estimates'].append(dict(**dict(zip(TAG_NAMES,ps[2].tolist())),quality=float(q[2])))
        result['estimate_order'].append(3)
        if args.guard_c:new=guard_c(u,q)
        result.update(guard_c=args.guard_c,old_pick=order[old]+1,new_pick=order[new]+1,old_utilities=u,full_model_utilities=v,reply=texts[new])
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':cli()
