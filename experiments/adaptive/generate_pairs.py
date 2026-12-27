"""Same engine and parameters as the pilot, with a different prompt file."""
import argparse,concurrent.futures,random,subprocess,time,http.client
from common import *
from generate import GEN,MODEL_SHA,request

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('server',type=Path)
    parser.add_argument('model',type=Path)
    parser.add_argument('--guided',action='store_true')
    parser.add_argument('--port',type=int,default=19747)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    out=args.out if not args.guided else args.out/"guided"
    out.mkdir(exist_ok=True,parents=True)
    path=out/'generated.jsonl'
    config=out/'config.json'
    prompts_path=(OUT/'guided' if args.guided else OUT)/'prompts.jsonl'
    arms=('guided',) if args.guided else ARMS
    meta=dict(model='Qwen2.5-1.5B-Instruct-Q4_K_M',sha256=MODEL_SHA,generation=GEN,
              runtime='llama.cpp b13683',prompts=sha(prompts_path),format='ChatML')
    if config.exists():assert meta==load(config)
    else:assert not path.exists()
    dump(config,meta)
    done=jsonrows(path) if path.exists() else []
    seen={(d['case'],d['arm']) for d in done}
    batch=[(d['case'],a,d[a]) for d in jsonrows(prompts_path) for a in arms]
    assert len(batch)==48*len(arms) and len(seen)==len(done) and seen<=set(x[:2] for x in batch)
    random.Random(8403).shuffle(batch)
    if len(done)==len(batch):return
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
            with concurrent.futures.ThreadPoolExecutor(4) as pool,path.open('a') as f:
                fs=[pool.submit(request,x,args.port) for x in batch if x[:2] not in seen]
                for fut in concurrent.futures.as_completed(fs):
                    r=fut.result()
                    f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush()
                    seen.add((r['case'],r['arm']))
                    print(len(seen),r['stop'],flush=True)
            assert len(seen)==len(batch)
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=25)
if __name__=='__main__':main()
