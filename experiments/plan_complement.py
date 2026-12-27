"""Build a paired, offline generation pilot. Makes no API calls and reads no grades for selection."""
import csv
import json
import random
import sys
from collections import Counter,defaultdict
from auxiliary import OUT, INSTRUCTIONS, suggest
import budget_pilot as bp
from experiment import write_csv


def main():
    rows = {r["conversation_id"]:r for r in bp.load(sys.argv[1] if len(sys.argv)>1 else None)}
    pools = defaultdict(list)
    with (OUT/"pairs.csv").open() as f:
        for r in csv.DictReader(f):
            if r["seed"]=="42" and float(r["leak"])==1:
                pools[r["route"]].append((r["conversation_id"],r["A"],r["B"],r["fold"]))
    rng = random.Random(2026)
    seen = set()
    selected = []
    for route in sorted(INSTRUCTIONS,key=lambda k:len(pools[k])):
        candidates = pools[route]
        rng.shuffle(candidates)
        count = 0
        for cid,a,b,fold in candidates:
            group = bp.group(rows[cid])
            if group in seen:
                continue
            seen.add(group)
            selected.append((cid,a,b,fold,route))
            count += 1
            if count==10:
                break
    assert Counter(r[-1] for r in selected)=={k:10 for k in INSTRUCTIONS}
    rng.shuffle(selected)
    manifest = []
    with (OUT/"paired_prompts.jsonl").open("w",encoding="utf8",newline="") as f:
        for i,(cid,a,b,fold,route) in enumerate(selected,1):
            row = rows[cid]
            replies = [row["anno_llm_responses"][name]["response"] for name in (a,b)]
            treatment = suggest(row["conversation_history"],replies,route)
            control = treatment.replace(INSTRUCTIONS[route],"Offer a helpful next step that lets the student continue independently.",1)
            assert treatment!=control and control.split("\n",1)[1]==treatment.split("\n",1)[1]
            case = f"P{i:02d}"
            manifest.append([case,cid,fold,row["Data"],a,b,route])
            f.write(json.dumps(dict(case=case,control=control,treatment=treatment),ensure_ascii=False)+"\n")
    write_csv(OUT/"pilot_cases.csv",["case","conversation_id","fold","source","A","B","route"],manifest)
    print(len(manifest),"distinct groups; prompts only, no generated responses")


if __name__=="__main__":
    main()
