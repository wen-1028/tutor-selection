"""Check the pinned quantization, start a CPU-only loopback server, stop on exit."""
import argparse, http.client, subprocess, sys, time
from pathlib import Path
from generate import MODEL_SHA, DIR, sha
def main():
    p=argparse.ArgumentParser()
    p.add_argument('server',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('--out',type=Path,default=DIR/'results')
    p.add_argument('--port',type=int,default=19746)
    args=p.parse_args()
    if sha(args.model)!=MODEL_SHA:
        raise ValueError("GGUF hash mismatch")
    print("GGUF hash verified",flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    command=[str(args.server.resolve()),"--offline","-m",str(args.model.resolve()),"--no-webui",
             "--no-slots","--host","127.0.0.1","--port",str(args.port),"--device","none",
             "-ngl","0","--fit","off","-t","6","-tb","8","-c","16384","-np","4","--cache-ram","0"]
    with (args.out/"server.log").open("w") as log:
        proc=subprocess.Popen(command,stdout=log,stderr=log)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("server exited, see server.log")
                conn=http.client.HTTPConnection("127.0.0.1",args.port,timeout=2)
                try:
                    conn.request("GET","/health")
                    response=conn.getresponse()
                    if response.status==200:
                        break
                except (OSError,http.client.HTTPException):
                    pass
                finally:
                    conn.close()
                time.sleep(.5)
            else:
                raise RuntimeError("server readiness timeout")
            subprocess.run([sys.executable,str(DIR/"generate.py"),"--port",str(args.port),
                            "--out",str(args.out)],check=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=25)
if __name__=="__main__":
    main()
