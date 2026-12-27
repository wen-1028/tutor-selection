"""Produce the full-information replay log. Deployment would request only selected Cs."""
from core import *
import argparse,subprocess,time,http.client,concurrent.futures
from generate import MODEL_SHA,GEN,request

def exercise(out,port):
    cfg=dict(sha256=MODEL_SHA,runtime='llama.cpp b13683',name='Qwen2.5-1.5B-Instruct-Q4_K_M',
             generation=GEN,questions=sha(ROOT/'problems.tsv'),model=sha(RES/'model.json'))
    if (out/'config.json').exists():assert load(out/'config.json')==cfg
    dump(out/'config.json',cfg)
    log=out/'generated.jsonl'
    prev=jsonrows(log) if log.exists() else []
    seen={(d['case'],d['arm']):d for d in prev}
    assert len(seen)==len(prev)
    def stage(jobs):
        for p,k,s in jobs:
            if (p,k) in seen:assert seen[p,k]['prompt_sha']==hashlib.sha256(s.encode()).hexdigest()
        random.Random(427).shuffle(jobs)
        with concurrent.futures.ThreadPoolExecutor(4) as pool,log.open('a') as f:
            fs=[pool.submit(request,row,port) for row in jobs if row[:2] not in seen]
            for future in concurrent.futures.as_completed(fs):
                d=future.result()
                f.write(json.dumps(d,ensure_ascii=False)+'\n');f.flush()
                seen[d['case'],d['arm']]=d
                print(len(seen),d['stop'],flush=True)
    stage([(r['case'],k,r[k]) for r in tasks() for k in ['first','second']])
    inputs=[]
    for r in tasks():
        p=r['case']
        ordered,best,arm,prompt,_=run_info(r['history'],[seen[p,k]['reply'] for k in ('first','second')])
        inputs.append(dict(case=p,arm=arm,prompt=prompt))
    lines(out/'prompts.jsonl',inputs)
    stage([(r['case'],'third',r['prompt']) for r in inputs])
    assert len(seen)==120

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('server',type=Path)
    ap.add_argument('model',type=Path)
    ap.add_argument('--out',type=Path,default=OUTDIR)
    ap.add_argument('--port',type=int,default=19748)
    args=ap.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert sha(args.model)==MODEL_SHA
    command=[str(args.server.resolve()),'--offline','-m',str(args.model.resolve()),'--no-webui',
             '--no-slots','--host','127.0.0.1','--port',str(args.port),'--device','none',
             '-ngl','0','--fit','off','-t','6','-tb','8','-c','16384','-np','4','--cache-ram','0']
    with (out/'server.log').open('w') as log:
        proc=subprocess.Popen(command,stdout=log,stderr=log)
        try:
            for _ in range(180):
                if proc.poll() is not None:raise RuntimeError('see server.log')
                con=http.client.HTTPConnection('127.0.0.1',args.port,timeout=2)
                try:
                    con.request('GET','/health')
                    if con.getresponse().status==200:break
                except (OSError,http.client.HTTPException):pass
                finally:con.close()
                time.sleep(.5)
            else:raise RuntimeError('server not ready')
            exercise(out,args.port)
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=25)
if __name__=='__main__':main()
