"""Reconstruct the third query from the two frozen initial responses."""
from core import OUTDIR, tasks, run_info, lines, jsonrows

for directory in (OUTDIR, OUTDIR/'long'):
    replies={(r['case'],r['arm']):r['reply'] for r in jsonrows(directory/'generated.jsonl')}
    records=[]
    for row in tasks():
        case=row['case']
        initial=[replies[case,k] for k in ('first','second')]
        _,_,arm,prompt,_=run_info(row['history'],initial)
        records.append(dict(case=case,arm=arm,prompt=prompt))
    lines(directory/'prompts.jsonl',records)
