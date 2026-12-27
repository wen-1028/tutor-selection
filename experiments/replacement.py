"""Two binary heads for P(bad -> good) and P(good -> bad). NumPy only."""
import json
import math
import re
from pathlib import Path

import numpy as np
import budget_pilot as pilot

FEATURES = ("good", "leak", "guidance_action", "question", "log_length", "equation",
            "new_numbers", "student_overlap", "history_overlap")


def context_features(history, reply):
    def words(s):
        return set(re.findall(r"[a-z]+|[0-9]+", s.lower()))
    h = words(history)
    student = words(history.rsplit("Student:", 1)[-1])
    r = words(reply)
    return [float("?" in reply), math.log1p(len(reply)), float("=" in reply),
            math.log1p(sum(x.isdigit() for x in r-h)),
            len(r & student)/max(1, len(r)), len(r & h)/max(1, len(r))]


def stage_one(train, test, words, targets, context, seed, export=None):
    # Only training labels are indexed. Output rows outside 'test' remain NaN.
    preds = np.full((len(words), len(FEATURES)), np.nan)
    for k in range(3):
        out = {} if export is not None else None
        pred = pilot.fit_score(train, test, words, targets[:, k:k+1].tolist(), seed, out)
        preds[test,k] = [pred[j] for j in test]
        if export is not None:
            export.append(out)
    preds[test,3:] = context[test]
    return preds


def pair_features(old, new):
    # Difference and midpoint span the same linear space as the two raw vectors.
    return np.column_stack((new-old, (new+old)*.5))


def logistic(x, y, weight, penalty=1.0):
    """Ridge logistic regression with unpenalized intercept, fitted by Newton steps."""
    z = np.column_stack((np.ones(len(x)), x))
    reg = np.eye(z.shape[1])*penalty
    reg[0,0] = 0
    beta = np.zeros(z.shape[1])
    for _ in range(50):
        p = 1/(1+np.exp(-np.clip(z@beta,-40,40)))
        grad = z.T@(weight*(p-y)) + reg@beta
        if np.max(np.abs(grad)) < 1e-7:
            return beta
        hess = z.T@((weight*p*(1-p))[:,None]*z) + reg
        beta -= np.linalg.solve(hess,grad)
    raise RuntimeError("logistic regression failed to converge")


class Replacement:
    """fit() takes cross-fitted candidate features, never in-sample scores."""
    def fit(self, old, new, delta, weight):
        x = pair_features(old,new)
        self.center = np.average(x,axis=0,weights=weight)
        self.scale = np.sqrt(np.average((x-self.center)**2, axis=0,weights=weight))
        self.scale[self.scale < 1e-8] = 1
        x = (x-self.center)/self.scale
        self.coef = np.array([logistic(x,delta==k,weight) for k in (1,-1)])
        return self

    def predict(self, old, new):
        x = (pair_features(old,new)-self.center)/self.scale
        logits = self.coef[:,0] + x@self.coef[:,1:].T
        return (1/(1+np.exp(-np.clip(logits,-40,40)))).T

    def save(self, path, scorers):
        Path(path).write_text(json.dumps(dict(features=FEATURES,scorers=scorers,
            center=self.center.tolist(),scale=self.scale.tolist(),coef=self.coef.tolist()),
            ensure_ascii=False), encoding="utf8")


def saved_scores(scorers, counts):
    """Apply an exported bank of TF-IDF classifiers to a token counter."""
    probs = []
    for s in scorers:
        terms = s["terms"]
        vec = [((1+math.log(n))*terms[t][0],terms[t][1]) for t,n in counts.items() if t in terms]
        norm = math.sqrt(sum(v*v for v,_ in vec)) or 1
        logit = s["bias"] + sum(w*(v/norm) for v,w in vec)
        probs.append(1/(1+math.exp(-logit)))
    return probs


def saved_features(state, history, text):
    """Extract the same features as stage_one using an exported model."""
    probs = saved_scores(state["scorers"], pilot.tokens(text))
    return np.array([probs + context_features(history,text)])


def evaluate_saved(path, history, old, new, alpha=1.0):
    """Score a supplied old/new pair using the full-data demo model."""
    state = json.loads(Path(path).read_text(encoding="utf8"))
    assert tuple(state["features"])==FEATURES
    model = Replacement()
    for k in ("center","scale","coef"):
        setattr(model,k,np.array(state[k]))
    a,b = saved_features(state,history,old),saved_features(state,history,new)
    gain,risk = model.predict(a,b)
    return dict(old_score=float(a[0,0]), new_score=float(b[0,0]), gain=float(gain[0]),
                risk=float(risk[0]),alpha=alpha,swap=bool(gain[0]>alpha*risk[0]))


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="比较两条英文辅导提示，第一条为原回复。")
    parser.add_argument("history")
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--alpha",type=float,default=1.0)
    parser.add_argument("--model",default=Path(__file__).parent/"results"/"demo_model.json")
    a = parser.parse_args()
    print(json.dumps(evaluate_saved(a.model,a.history,a.old,a.new,a.alpha),indent=2))
