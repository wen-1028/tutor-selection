"""Show a range of review cards without any arm assignment or scores."""
import json,sys,re
from pathlib import Path
def norm(s):
    s=s.replace("Tutor: Hi, could you please provide a step-by-step solution for the question below? The question is:","Q:").replace('Student:','S:').replace('Tutor:','T:')
    return re.sub(r'\s+',' ',s).strip()
for row in (Path(__file__).parent/"results"/"masked.jsonl").read_text().splitlines()[int(sys.argv[1])-1:int(sys.argv[2])]:
    d=json.loads(row)
    print(d['id'],norm(d['history']))
    for i,r in enumerate(d['replies'],1):print(i,norm(r))
