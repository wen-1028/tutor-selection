"""Prepare a masked review sheet. Keep the mapping out of review batches."""
import argparse, csv, json, random, secrets
from pathlib import Path
from generate import DIR,PROMPTS

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=DIR/"results")
    p.add_argument("--seed",type=int)
    args=p.parse_args()
    seed=args.seed if args.seed is not None else secrets.randbits(64)
    out=args.out
    for filename in ("key.json","masked.jsonl"):
        if (out/filename).exists(): raise FileExistsError("Use a fresh output directory.")
    rng=random.Random(seed)
    items=[json.loads(x) for x in PROMPTS.read_text().splitlines()]
    runs=[json.loads(x) for x in (out/"generated.jsonl").read_text().splitlines()]
    outputs={(x["case"],x["arm"]):x["reply"] for x in runs}
    assert len(outputs)==len(runs)==80
    rng.shuffle(items)
    key={}
    with (out/"masked.jsonl").open("w") as f:
        for i,r in enumerate(items,1):
            data=json.loads(r["control"].split("\n",1)[1])
            mid=f"R{i:02d}"
            texts=dict(zip(["A","B"],data['previous_drafts']))
            texts.update({a:outputs[r["case"],a] for a in ["control","treatment"]})
            order=list(texts)
            rng.shuffle(order)
            key[mid]=dict(case=r["case"],order=order)
            f.write(json.dumps(dict(id=mid,history=data["dialogue"],replies=[texts[k] for k in order]),ensure_ascii=False)+"\n")
    (out/"key.json").write_text(json.dumps(dict(seed=seed,items=key),indent=2))
    with (out/"review_template.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(["id","slot","quality","diagnosis","note"])
        for mid in key:
            for k in range(1,5):writer.writerow([mid,k,"","",""])
if __name__=="__main__":main()
