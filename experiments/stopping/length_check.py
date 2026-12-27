"""Sensitivity run only. Hold task/policy/decoding constant except output limit."""
import generate_fresh as base
from core import *
if __name__=='__main__':
    longer=OUTDIR/'long'
    longer.mkdir(exist_ok=True)
    if len(sys.argv)!=3:raise SystemExit('length_check.py SERVER MODEL')
    if not (longer/'generated.jsonl').exists():
        # The 40 first prompts all ended naturally. Reuse the identical prefix stage.
        old=[d for d in jsonrows(OUTDIR/'generated.jsonl') if d['arm']=='first']
        assert len(old)==40 and all(d['stop']=='eos' for d in old)
        lines(longer/'generated.jsonl',old)
    base.GEN['n_predict']=256
    sys.argv.extend(['--out',str(longer),'--port','19749'])
    base.main()
