"""Run the frozen 40 pairs against a local llama.cpp server. No remote API."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, http.client, json, random, time
from contextlib import closing

DIR = Path(__file__).resolve().parent
PROMPTS = DIR.parent/'aux_results'/'paired_prompts.jsonl'
MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
GEN = {"n_predict":96, "temperature":0, "seed":42, "cache_prompt":False,
       "stop":["<|im_end|>", "<|im_start|>"],"stream":False}
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def request(job,port):
    case,arm,text = job
    prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\n"+text+"<|im_end|>\n<|im_start|>assistant\n")
    body = json.dumps(dict(GEN,prompt=prompt)).encode()
    for attempt in range(3):
        try:
            with closing(http.client.HTTPConnection("127.0.0.1",port,timeout=240)) as c:
                c.request("POST","/completion",body,{"Content-Type":"application/json"})
                resp = c.getresponse()
                data = json.loads(resp.read())
                if resp.status != 200:
                    raise RuntimeError((resp.status,str(data)[:400]))
            break
        except (OSError,http.client.HTTPException):
            if attempt==2: raise
            time.sleep(2)
    assert not data.get("truncated"), case
    return dict(case=case,arm=arm,reply=data["content"].strip(),
                input_tokens=data["tokens_evaluated"],output_tokens=data["tokens_predicted"],
                stop=data.get("stop_type"),prompt_sha=hashlib.sha256(text.encode()).hexdigest())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=19746)
    p.add_argument("--out",type=Path,default=DIR/"results")
    p.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    runs=args.out/'generated.jsonl'
    meta=dict(model="Qwen2.5-1.5B-Instruct-Q4_K_M",sha256=MODEL_SHA,
              prompts=sha(PROMPTS),runtime="llama.cpp b13683",format="ChatML",generation=GEN)
    meta_path=args.out/'config.json'
    if meta_path.exists():
        assert meta==json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps(meta,indent=2))
    prev=[json.loads(s) for s in runs.read_text().splitlines()] if runs.exists() else []
    done={(r['case'],r['arm']) for r in prev}
    inputs=[json.loads(s) for s in PROMPTS.read_text().splitlines()]
    jobs=[(r["case"],arm,r[arm]) for r in inputs for arm in ("control","treatment")]
    assert len(inputs)==40 and len(set(j[0] for j in jobs))==40 and len(done)==len(prev)
    assert all(r["control"].split("\n",1)[1]==r["treatment"].split("\n",1)[1] for r in inputs)
    random.Random(8403).shuffle(jobs)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool,runs.open("a") as f:
        futures=[pool.submit(request,j,args.port) for j in jobs if j[:2] not in done]
        for future in concurrent.futures.as_completed(futures):
            r=future.result()
            done.add((r["case"],r["arm"]))
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
            f.flush()
            print(len(done),r["input_tokens"],r["output_tokens"],r["stop"],flush=True)
    assert len(done)==80

if __name__=="__main__":
    main()
