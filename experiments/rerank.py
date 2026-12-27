"""Listwise selection of one of three English tutoring replies. NumPy only."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from replacement import FEATURES, Replacement, saved_features

TRIPLES = np.array(list(combinations(range(7),3)))
DEFAULT_MODEL = Path(__file__).parent/"rerank_results"/"model.json"
PROTECTION = 1.5


def protect_first(scores, factor=PROTECTION):
    """Give incumbent A a multiplicative advantage on the softmax weight scale."""
    adjusted = scores.copy()
    adjusted[:,0] += np.log(factor)
    return adjusted


def gate_scores(gate,triples):
    """Compare B and C with the same incumbent A using the original risk rule."""
    a,b,c = triples.transpose(1,0,2)
    gb,rb = gate.predict(a,b)
    gc,rc = gate.predict(a,c)
    return np.column_stack([np.zeros(len(a)),gb-1.5*rb,gc-1.5*rc])


def gate_choice(scores):
    # Tie order A, C, B preserves the original A/C decision on a B tie.
    order = np.array([0,2,1])
    return order[scores[:,order].argmax(axis=1)]


def softmax(scores):
    p = np.exp(scores-scores.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def design(x, contextual):
    """x: [lists, 3, features]. Use the same feature map for every slot."""
    if not contextual:
        return x
    q = x[:,:,:3]
    deviation = np.abs(q-q.mean(axis=1,keepdims=True))
    return np.concatenate([x,deviation],axis=2)


class ListRanker:
    """Ridge-regularized multinomial choice with shared per-reply coefficients."""
    def __init__(self,contextual=True,prefer_nonleak=False):
        self.contextual = contextual
        self.prefer_nonleak = prefer_nonleak

    def fit(self,features,docs,labels):
        # A set occurs only once, regardless of which candidate was added last.
        idx = (docs[:,None,None]*7+TRIPLES).reshape(-1,3)
        target = labels[idx,0].copy()
        if self.prefer_nonleak:
            empty = target.sum(axis=1)==0
            target[empty] = 1-labels[idx[empty],1]
        mixed = (target.min(axis=1)!=target.max(axis=1))
        groups = idx[mixed,0]//7
        weights = 1/np.bincount(groups)[groups]
        target = target[mixed]
        target /= target.sum(axis=1,keepdims=True)
        x = design(features[idx[mixed]],self.contextual)
        assert np.isfinite(x).all()
        # Listwise softmax is invariant to a common shift within the set.
        x -= x.mean(axis=1,keepdims=True)
        self.scale = np.maximum(1e-7,np.sqrt(np.average((x*x).mean(axis=1),axis=0,weights=weights)))
        x /= self.scale
        self.coef = np.zeros(x.shape[-1])
        identity = np.eye(len(self.coef))
        for _ in range(40):
            p = softmax(x@self.coef)
            grad = ((p-target)[:,:,None]*x*weights[:,None,None]).sum(axis=(0,1))+self.coef
            if np.max(np.abs(grad))<1e-7:
                return self
            centered = x-(p[:,:,None]*x).sum(axis=1,keepdims=True)
            z = (centered*np.sqrt(weights[:,None,None]*p[:,:,None])).reshape(-1,len(self.coef))
            self.coef -= np.linalg.solve(z.T@z+identity,grad)
        raise ArithmeticError("Listwise optimization did not converge")

    def scores(self,features):
        return design(features,self.contextual)@(self.coef/self.scale)

    def state(self):
        return dict(contextual=self.contextual,prefer_nonleak=self.prefer_nonleak,
                    coef=self.coef.tolist(),scale=self.scale.tolist())

    @classmethod
    def restore(cls,state):
        model = cls(state["contextual"],state["prefer_nonleak"])
        model.scale = np.array(state["scale"])
        model.coef = np.array(state["coef"])
        return model


def choose_three(history,replies,model_path=DEFAULT_MODEL,method="list"):
    """Use the exported full-data model. Requires three already available replies."""
    if len(replies)!=3 or not all(s.strip() for s in replies):
        raise ValueError("需要三条非空英文回复")
    state = json.loads(Path(model_path).read_text(encoding="utf8"))
    if tuple(state["features"])!=FEATURES:
        raise ValueError("特征版本不匹配")
    x = np.vstack([saved_features(state,history,t) for t in replies])
    if method=="gate_abc":
        gate = Replacement()
        for key in ("center","scale","coef"):
            setattr(gate,key,np.array(state["gate"][key]))
        scores = gate_scores(gate,x[None,:,:])
        best = int(gate_choice(scores)[0])
        return dict(method=method,choice=best+1,reply=replies[best],utilities=scores[0].tolist())
    ranker = ListRanker.restore(state["models"]["list" if method=="protected" else method])
    scores = ranker.scores(x[None,:,:])
    if method=="protected":
        scores = protect_first(scores)
    relative = softmax(scores)[0]
    best = int(relative.argmax())
    return dict(method=method,choice=best+1,reply=replies[best],relative_weights=relative.tolist())


if __name__=="__main__":
    p = argparse.ArgumentParser(description="从三条已有的英文数学辅导回复中选一条")
    p.add_argument("history")
    p.add_argument("replies",nargs=3)
    p.add_argument("--method",choices=["list","linear","safe","protected","gate_abc"],default="list",
                   help="protected 和 gate_abc 模式按初选 A、初选落败 B、追加 C 的顺序传入")
    p.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    a = p.parse_args()
    print(json.dumps(choose_three(a.history,a.replies,a.model,a.method),indent=2,ensure_ascii=False))
