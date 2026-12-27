"""Decide before generation. Only dialogue and A/B are visible at inference."""
from common import *
import argparse
DEFECTS=('neither_id','neither_loc','neither_good','both_leak')
CONTEXT=('max_good','max_guidance','min_leak','jaccard')
NAMES=ROUTES+DEFECTS+CONTEXT
TARGETS=('coverage','final_good','c_good','final_leak')
WEIGHTS=np.array([1.,1.,.5,-.5])
COLUMNS={'route_only':list(range(4)), 'no_defects':[0,1,2,3,8,9,10,11],
         'adaptive':list(range(12))}
POLICIES=('ordinary','all','locate_only',*COLUMNS)

def pair_design(ab):
    z=ab[:,:,[0,1,2,9,10]]
    return np.column_stack([z.max(1),z.min(1)])

def fit_defects(X,ids,labels):
    i,j=pair_indices(ids,X)
    z=pair_design(np.stack([X[i],X[j]],axis=1))
    target=np.column_stack([np.maximum(labels[i,k],labels[j,k])==0 for k in [3,4,0]]+
                           [np.minimum(labels[i,1],labels[j,1])==1]).astype(float)
    center=z.mean(0);scale=z.std(0).clip(min=1e-6)
    coef=[logistic((z-center)/scale,y,np.full(len(z),1/21),penalty=2).tolist() for y in target.T]
    return dict(center=center.tolist(),scale=scale.tolist(),coef=coef)

def design(ab,texts,route,head):
    assert ab.shape==(2,11) and len(texts)==2 and route in ROUTES
    z=(pair_design(ab[None])[0]-head['center'])/head['scale']
    risk=1/(1+np.exp(-np.clip(np.array(head['coef'])@np.r_[1.,z],-40,40)))
    s,t=[set(bp.tokens(text)) for text in texts]
    return np.r_[[float(r==route) for r in ROUTES],risk,ab[:,0].max(),ab[:,2].max(),
                 ab[:,1].min(),len(s&t)/max(1,len(s|t))]

def fit_ridge(X,Y,cols):
    x=X[:,cols]
    center=x.mean(0);scale=x.std(0).clip(min=.001)
    z=(x-center)/scale
    intercept=Y.mean(0)
    coef=np.linalg.solve(z.T@z+40*np.eye(len(cols)),z.T@(Y-intercept))
    return dict(cols=cols,center=center.tolist(),scale=scale.tolist(),
                base=intercept.tolist(),coef=coef.tolist())

def predict(v,m):
    z=(v[m['cols']]-m['center'])/m['scale']
    return np.asarray(m['base'])+z@np.asarray(m['coef'])

def decide(history,drafts,scorer,model):
    if len(drafts)!=2 or not all(t.strip() for t in [history,*drafts]):raise ValueError('Expected history and two drafts')
    x=np.stack([features(scorer,history,t) for t in drafts])
    order=np.argsort(-x[:,0],kind='stable')
    texts=[drafts[i] for i in order]
    route=str(routes(x[None],scorer['cut'])[0])
    v=design(x[order],texts,route,model['defects'])
    delta={k:predict(v,m) for k,m in model['ridge'].items()}
    utility={k:float(w@model['weights']) for k,w in delta.items()}
    flags=dict(ordinary=False,all=True,locate_only=route=='locate')
    flags.update({k:u>model['threshold'] for k,u in utility.items()})
    return dict(route=route,initial=int(order[0])+1,defects=dict(zip(DEFECTS,v[4:8].tolist())),
                delta=dict(zip(TARGETS,delta['adaptive'].tolist())),utilities=utility,
                decisions={k:ARMS[int(use)] for k,use in flags.items()},
                prompt=prompts(history,texts,route)[ARMS[int(flags['adaptive'])]])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('history')
    parser.add_argument('drafts',nargs=2)
    parser.add_argument('--reply',help='Optional C, used only after the prompt decision')
    parser.add_argument('--policy',choices=['ordinary','locate_only','adaptive','guided_select','guided_all','guided_risk'],default='adaptive')
    args=parser.parse_args()
    state=load(OUT/'scorer.json');model=load(OUT/'selector.json')
    result=decide(args.history,args.drafts,state,model)
    if args.policy in ('guided_select','guided_all','guided_risk'):
        from guided import guided_prompt
        guided=args.policy=='guided_all' or result['defects']['neither_good']>=.60
        if args.policy=='guided_risk':
            risk=load(OUT/'guided/demo_model.json')
            v=design(np.stack([features(state,args.history,t) for t in args.drafts]),
                     args.drafts,result['route'],model['defects'])
            result['guided_utility']=float(predict(v,risk['ridge'])@risk['weights'])
            guided=result['guided_utility']>risk['threshold']
        arm='guided' if guided else 'control'
    else:
        arm=result['decisions'][args.policy]
    ordered=[args.drafts[i] for i in [result['initial']-1,2-result['initial']]]
    result['policy']=args.policy
    result['arm']=arm
    result['prompt']=guided_prompt(args.history) if arm=='guided' else prompts(args.history,ordered,result['route'])[arm]
    if args.reply:
        i=result['initial']-1
        order=[i,1-i,2]
        texts=[*args.drafts,args.reply]
        x=np.stack([features(state,args.history,texts[j]) for j in order])
        j,_=pick(restore(model['gate']),x)
        result.update(final=order[j]+1,reply=texts[order[j]])
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
