"""Offline MRBench V2 pilot. Python 3.9+, standard library only.
Usage: python3 budget_pilot.py [path/to/MRBench_V2.json] [seed] [--drop-duplicates]
No path: download public JSON from the authors. Prints exploratory estimates only.
"""
import hashlib
import itertools
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/kaushal0494/UnifyingAITutorEvaluation/main/MRBench/MRBench_V2.json"
HASH = "a8792225075533d15c23e1c903d0c649f19708ee93f5c3d8267eaa6ab623aac1"
NAMES = ("Gemini","Phi3","Llama318B","Llama31405B","Mistral","GPT4","Sonnet")
SEED = 42
FRAC = .30
K = 5


def load(path=None, drop_duplicates=False):
    raw = Path(path).read_bytes() if path else urlopen(URL, timeout=40).read()
    if hashlib.sha256(raw).hexdigest()!=HASH:
        print("Data differs from the pilot snapshot.")
    rows = json.loads(raw)
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["conversation_id"]].append(r)
    return [g[0] for g in by_id.values() if len(g)==1 or not drop_duplicates]


def group(row):
    if row["Data"]=="Bridge":
        return "Bridge/" + row["Topic"]
    return "MathDial/" + " ".join(row["conversation_history"].split("Student:")[0].lower().split())


def split(rows, seed=None):
    # Balance counts within each source. No labels are used.
    rng = random.Random(SEED if seed is None else seed)
    fold = {}
    for source in sorted({r["Data"] for r in rows}):
        counts = Counter(group(r) for r in rows if r["Data"]==source)
        keys = sorted(counts)
        rng.shuffle(keys)
        sizes = [0]*K
        for g in sorted(keys,key=counts.get,reverse=True):
            f = sizes.index(min(sizes))
            sizes[f] += counts[g]
            fold[g] = f
        print(source, "groups",len(keys),"fold sizes",sizes)
    return [fold[group(r)] for r in rows]


def label(y):
    a = y["annotation"]
    leak = a["Revealing_of_the_Answer"]!="No"
    good = not leak and a["Providing_Guidance"]=="Yes" and a["Actionability"]=="Yes"
    return (int(good), int(leak))


def tokens(text):
    return Counter(re.findall(r"[a-z]+|[0-9]+|[?!=]", text.lower()))


def fit_score(train,test,words,labels,seed=None,export=None):
    # L2-normalized unigram TF-IDF. Fit document frequencies on training replies only.
    df = Counter(t for i in train for t in words[i])
    idx = {t:(k,1+math.log((1+len(train))/(n+1))) for k,(t,n) in enumerate((t,n) for t,n in df.items() if n>=2)}
    def vector(i):
        a = [(idx[t][0],idx[t][1]*(1+math.log(n))) for t,n in words[i].items() if t in idx]
        norm = math.sqrt(sum(v*v for _,v in a)) or 1
        return [(j,v/norm) for j,v in a]
    features = {i:vector(i) for i in train+test}
    w = [0.0]*len(idx)
    b = 0.0
    rng = random.Random(SEED if seed is None else seed)
    def pred(i):
        return 1/(1+math.exp(-b-sum(w[j]*v for j,v in features[i])))
    # Binary logistic regression with a fixed 16-epoch SGD schedule.
    order = train.copy()
    for epoch in range(16):
        rng.shuffle(order)
        rate = .45/(1+.28*epoch)
        for i in order:
            step = rate*(labels[i][0]-pred(i))
            b += .1*step
            for j,v in features[i]:
                w[j] += step*v
    if export is not None:
        export.update(bias=b, terms={t:(idf,w[k]) for t,(k,idf) in idx.items()})
    return {i:pred(i) for i in test}


def run(path=None, drop_duplicates=False):
    rows = load(path, drop_duplicates)
    folds = split(rows)
    replies = [r["anno_llm_responses"][name] for r in rows for name in NAMES]
    labels = list(map(label,replies))
    words = [tokens(y["response"]) for y in replies]
    print("seed",SEED,"dialogues",len(rows),"candidates",len(labels))
    print("question mark vs no question mark: (count, good, leak)")
    for src in ("MathDial","Bridge","all"):
        out = []
        for q in (True,False):
            z = [v for i,v in enumerate(labels) if (src=="all" or rows[i//7]["Data"]==src) and ("?" in words[i])==q]
            out.append((len(z),*map(sum,zip(*z))))
        print(src,out)
    for n in (2,3,5,7):
        total = len(rows)*math.comb(7,n)
        failed = sum(math.comb(sum(1-v[0] for v in labels[j:j+7]),n) for j in range(0,len(labels),7))
        print(n,"no good",failed,"/",total,f"{failed/total:.2%}")
    # Each case represents two observed replies. Only after the scheduling
    # decision do we reveal one uniformly drawn unseen reply (exact expectation).
    cases = []
    fixed = []
    ask = []
    unrestricted = []
    cautious = []
    for f in range(K):
        tr = [i for i in range(len(labels)) if folds[i//7]!=f]
        te = [i for i in range(len(labels)) if folds[i//7]==f]
        assert not {group(rows[i//7]) for i in tr} & {group(rows[i//7]) for i in te}
        p = fit_score(tr,te,words,labels)
        rank = [mean(labels[i][0] for i in tr if i%7==j) for j in range(7)]
        risk = [mean(labels[i][1] for i in tr if i%7==j) for j in range(7)]
        for d,fold in enumerate(folds):
            if f!=fold:
                continue
            ids = list(range(7*d,7*d+7))
            unrestricted.append(labels[ids[max(range(7),key=rank.__getitem__)]])
            cautious.append(labels[ids[max(range(7),key=lambda j:rank[j]-risk[j])]])
            for pair in itertools.combinations(ids,2):
                fixed.append(labels[max(pair,key=lambda i:rank[i%7])])
                q = [i for i in pair if "?" in words[i]] or pair
                ask.append(tuple(mean(col) for col in zip(*(labels[i] for i in q))))
                a,b = sorted(pair,key=p.get,reverse=True)
                cases.append((d,a,b,p[a],p[b],[(j,p[j]) for j in ids if j not in pair]))
    assert len(cases)==len(rows)*21
    for name,z in (("prefer question mark",ask),("prefer stronger source in training",fixed),
                   ("free source choice: train good",unrestricted),
                   ("free source choice: train good minus leak",cautious)):
        print(name,"(good, leak)",*(f"{mean(col):.4%}" for col in zip(*z)))
    print("method, extra, good, leak, fixed, broken, swapped")
    def show(name, weights, margin=0.0):
        total = [0.0]*6
        per_group = defaultdict(list)
        for (d,a,b,top,second,others),u in zip(cases,weights):
            old,leak = labels[a]
            good_prob = old
            total[0]+=u
            total[1]+=old
            total[2]+=leak
            for j,score in others:
                if score<=top+margin:
                    continue
                good2,leak2 = labels[j]
                delta = good2-old
                good_prob += u*delta/len(others)
                for k,v in enumerate((delta,leak2-leak,max(delta,0),max(-delta,0),1),1):
                    total[k]+=u*v/len(others)
            per_group[group(rows[d])].append(good_prob)
        assert abs(total[0]-sum(weights))<1e-6
        assert abs(total[1]-total[3]+total[4]-sum(labels[c[1]][0] for c in cases))<1e-6
        print(name, *(f"{x/len(cases):.4%}" for x in total),sep=", ")
        return per_group
    def priority(fn):
        # Each held-out fold has its own batch budget. No held-out labels used.
        vals = [fn(top,second) for _,_,_,top,second,_ in cases]
        w = [0.0]*len(vals)
        for f in range(K):
            idx = [i for i,c in enumerate(cases) if folds[c[0]]==f]
            sub = sorted((vals[i] for i in idx),reverse=True)
            cut = sub[int(FRAC*len(sub))]
            part = (FRAC*len(sub)-sum(x>cut for x in sub))/sub.count(cut)
            for i in idx:
                w[i] = float(vals[i]>cut) if vals[i]!=cut else part
        assert abs(mean(w)-FRAC)<1e-8
        return w
    show("two",[0]*len(cases))
    base = show("random 30%",[FRAC]*len(cases))
    show("small gap 30%",priority(lambda a,b:b-a))
    low = priority(lambda a,b:-a)
    best = show("low top 30%",low)
    show("low top 30% + margin .10",low,.10)
    show("three",[1]*len(cases))
    # Paired cluster bootstrap of fixed out-of-fold predictions. This does
    # not include refitting uncertainty or changing the batch cutoff.
    diff = [(sum(best[g])-sum(base[g]),len(base[g])) for g in base]
    rng = random.Random(2026)
    def delta(sample):
        return 100*sum(v for v,n in sample)/sum(n for v,n in sample)
    boot = sorted(delta(rng.choices(diff,k=len(diff))) for _ in range(2000))
    print("low top minus random (pp), fixed-prediction cluster bootstrap:",
          *(round(v,2) for v in (delta(diff),boot[49],boot[1949])))


if __name__=="__main__":
    args = [s for s in sys.argv[1:] if not s.startswith("--")]
    SEED = int(args[1]) if len(args)>1 else 42
    run(args[0] if args else None, "--drop-duplicates" in sys.argv)
