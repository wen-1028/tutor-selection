"""Re-run on a temporary copy. No network, no inference server, no new labels."""
from pathlib import Path
import argparse, hashlib, json, os, platform, shutil, subprocess, sys, tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'experiments'
DATA=ROOT/'data/MRBench_V2.json'
SHA='a8792225075533d15c23e1c903d0c649f19708ee93f5c3d8267eaa6ab623aac1'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check_inputs():
    manifest=json.loads((ROOT/'tools/inputs.json').read_text(encoding='utf-8'))
    inputs={}
    for name,digest in manifest.items():
        path=ROOT/'data'/name
        if not path.is_file() or sha(path)!=digest:
            raise SystemExit(f'Missing or modified input: data/{name}')
        inputs.setdefault(Path(name).parts[0],[]).append(path)
    return inputs

def restore(work,stage,inputs):
    for source in inputs[stage]:
        target=work/stage
        if source.name not in ('problems.tsv','training_tags.txt'):
            target=target/'results'/source.relative_to(ROOT/'data'/stage).parent
        target.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target/('generated.jsonl' if source.name=='responses.jsonl' else source.name))

def run(output):
    if not DATA.exists():raise SystemExit('Run python tools/fetch_data.py first')
    inputs=check_inputs()
    expected=json.loads((ROOT/'tools/expected.json').read_text())
    if not __debug__ or sha(DATA)!=SHA:
        raise ValueError('Run without -O and with the frozen MRBench V2 data')
    output.mkdir(exist_ok=True,parents=True)
    env={**os.environ,'PYTHONUTF8':'1','PYTHONOPTIMIZE':'','PYTHONDONTWRITEBYTECODE':'1'}
    report={'python':platform.python_version(),'numpy':np.__version__,'data_sha256':SHA,
            'mode':'full','input_files':sum(map(len,inputs.values())),'tables':{},'steps':[],'compared':{}}
    with tempfile.TemporaryDirectory(prefix='tutor-replay-') as tmp:
        work=Path(tmp)/'work'
        shutil.copytree(SRC,work,ignore=shutil.ignore_patterns('__pycache__','.DS_Store'))
        def execute(path,*args):
            f=work/path
            cmd=[sys.executable,f.name,*[str(v) for v in args]]
            step=' '.join([path,*[str(v).replace(str(DATA),'DATA').replace(tmp,'TEMP') for v in args]])
            print(step,flush=True)
            proc=subprocess.run(cmd,cwd=f.parent,env=env,encoding="utf-8",capture_output=True)
            log=(proc.stdout+proc.stderr).replace(str(work),'WORK').replace(str(DATA),'DATA')
            report['steps'].append(dict(command=step,returncode=proc.returncode,output=log))
            if proc.returncode:
                raise RuntimeError(step+'\n'+log[-1800:])
        def compare(path):
            a,b=expected[path],sha(work/path)
            report['compared'][path]={'expected':a,'actual':b}
            if a!=b: print('DIFFERENCE',path,flush=True)
        try:
            for script,folder,check in [('experiment','results','check_experiment'),
                                        ('rerank_experiment','rerank_results','check_rerank'),
                                        ('aux_experiment','aux_results','check_aux')]:
                for strict in [False,True]:
                    dest='strict' if strict else 'standard'
                    # Build from empty result directories so archived tables cannot mask a failure.
                    loc=Path(tmp)/(script+dest)
                    execute(script+'.py',DATA,'--out',loc, *(['--drop-duplicates'] if strict else []))
                    if strict:
                        shutil.copyfile(loc/'metrics.csv',work/folder/'deduplicated.csv')
                    else:
                        shutil.copytree(loc,work/folder,dirs_exist_ok=True)
                for name in ('metrics.csv','decisions.csv','paired.csv','deduplicated.csv'):
                    compare(folder+'/'+name)
                execute(check+'.py',*([DATA] if script=='aux_experiment' else []))
            execute('plan_complement.py',DATA)
            for name in ['results/errors.csv','rerank_results/diagnostics.csv','aux_results/pilot_cases.csv',
                         'aux_results/paired_prompts.jsonl','aux_results/classifier_means.csv']:
                compare(name)
            phases=[
              ('complement','replay+ analyze check audit','choices scores reviews outcomes paired sensitivity'),
              ('adaptive','split+ train+ evaluate+ check guided compare_guided+ guided_cv',
               'manifest training decisions outcomes totals paired guided/totals guided/cv_totals'),
              ('increment','shared+ train_value evaluate_value+ validate ab_reference+',
               'manifest training decisions diagnostics outcomes totals paired ab_reference'),
              ('stopping','fit_stop+ review_long+ verify',
               'training cases schedule totals paired budget_curve audit coverage sources long/cases long/schedule')]
            for stage,seq,checks in phases:
                (work/stage/"results").mkdir(exist_ok=True)
                if stage!='adaptive':restore(work,stage,inputs)
                if stage=='complement':
                    execute('complement/blind.py','--seed',(ROOT/'data/complement/seed.txt').read_text().strip())
                if stage=='stopping':execute('stopping/queries.py')
                for tag in seq.split():
                    if tag=='train+':restore(work,'adaptive',inputs)
                    execute(stage+'/'+tag.rstrip('+')+'.py',*([DATA] if tag.endswith('+') else []))
                for name in checks.split():
                    compare(stage+'/results/'+name+'.csv')
            bad=[f for f,x in report['compared'].items() if x['expected']!=x['actual']]
            if bad:raise ValueError(f'Byte mismatch: {bad}')
            assert set(expected)==set(report['compared'])
            tables=Path(tmp)/'tables'
            subprocess.run([sys.executable,ROOT/'tools/summarize.py',work,tables],check=True,env=env)
            for name in ('library','comparisons','generation','stopping'):
                table=tables/(name+'.csv')
                report['tables'][table.name]=dict(expected=sha(ROOT/'results'/table.name),actual=sha(table))
                if report['tables'][table.name]['expected']!=report['tables'][table.name]['actual']:
                    raise ValueError(f'Summary mismatch: {table.name}')
            for table in tables.glob('*.csv'):
                shutil.copyfile(table,output/table.name)
            report['passed']=True
        except Exception as exc:
            report['error']=str(exc)
            raise
        finally:
            report.setdefault('passed',False)
            (output/(report['mode']+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(report['steps']),'steps,',len(report['compared']),'matched files')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-inputs',action='store_true',help='Check archived inputs without training or downloading MRBench')
    if p.parse_args().check_inputs:
        print('Verified',sum(map(len,check_inputs().values())),'input files')
    else:
        run(ROOT/'runs')
