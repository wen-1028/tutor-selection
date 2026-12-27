"""Build four summary tables from a completed run."""
import csv, sys
from pathlib import Path
SRC,T=map(Path,sys.argv[1:])
T.mkdir(exist_ok=True)
def rows(path):
    with (SRC/path).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(path,items):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)
def close(a,b,tol=2e-7):
    assert abs(float(a)-float(b))<tol,(a,b)
def select(path,**query):
    d,=[r for r in rows(path) if all(r[k]==v for k,v in query.items())]
    return d

def library():
    result=[]
    def add(code,title,method,source='all',file='results/metrics.csv',**query):
        d=select(file,seed='mean',source=source,method=method,**query)
        pct=lambda k:round(100*float(d[k]),6) if d[k] else ''
        result.append(dict(id=code,title=title,source=source,method=method,filter=' '.join(k+'='+v for k,v in query.items()),
                    candidates=d['candidates'],good_pct=pct('good'),leak_pct=pct('leak'),fixed_pct=pct('fixed'),
                    broken_pct=pct('broken'),swapped_pct=pct('swapped'),file='experiments/'+file))
    for key,title,method in [('A1','随机选一','pair_random'),('A2','问号优先','pair_question'),('A3','按来源历史合格率','pair_source'),
        ('A4','回复合格分','two'),('B1','随机分配追加','random30'),('B2','低分优先，分高就换','low30'),
        ('B3','低分优先，固定门槛','margin10'),('B4','低分优先，动态替换','dynamic_1.5'),('B5','匹配替换量的批量排序','dynamic_matched'),
        ('B6','泄题风险优先，动态替换','leak_priority_1'),('R1','每题三条','three'),
        ('R2','可指定来源，合格优先','free_good'),('R3','可指定来源，合格减泄题','free_cautious')]:
        add(key,title,method)
    for code,method,title in [('C1','gate_abc','三候选风险比较'),('C2','list','列表重排')]:
        add(code,title,method,file='rerank_results/metrics.csv',scheduler='low')
    for code,feature,title in [('C3','base','泄题风险优先，三候选比较'),('C4','both','同 C3，加两项辅助分'),('C5','id','同 C3，仅加识别分')]:
        add(code,title,'gate_abc',file='aux_results/metrics.csv',scheduler='leak',features=feature)
    for code,source in [('D1','MathDial'),('D2','Bridge'),('D3','all')]:
        for tag,title,m in [('a','固定门槛','margin10'),('b','动态替换','dynamic_1.5')]:
            add(code+tag,title,m,source,'results/deduplicated.csv' if code=='D3' else 'results/metrics.csv')
    save(T/'library.csv',result)
    effects=[]
    for path,ref,method,filters in [
        ('results','B3','B4',dict(ref='margin10',method='dynamic_1.5')),
        ('results','B2','B4',dict(ref='low30',method='dynamic_1.5')),
        ('results','B3','B5',dict(ref='margin10',method='dynamic_matched')),
        ('rerank_results','B4','C1',dict(ref='dynamic',method='gate_abc',scheduler='low')),
        ('aux_results','C3','C4',dict(features='both',method='gate_abc',scheduler='leak'))]:
        file=path+'/paired.csv'
        for k in ('good','leak','fixed','broken','swapped'):
            d=select(file,metric=k,**filters)
            change=d.get('delta_pp',d.get('diff_pp'))
            rates={r['id']:r[k+'_pct'] for r in result if r[k+'_pct']!=''}
            close(rates[method]-rates[ref],change,2e-6)
            effects.append(dict(method=method,reference=ref,metric=k,change_pp=change,lower_pp=d['lower'],upper_pp=d['upper'],file='experiments/'+file))
    save(T/'comparisons.csv',effects)

def generation():
    records=[]
    def collect(stage,path,fields,**filters):
        r=select(path,**filters)
        records.append(dict(stage=stage,filters=' '.join(k+'='+v for k,v in filters.items()),n=r['n'],
                  **{k:r[v] if v else '' for k,v in zip(['all_fail','final_good','final_leak','lost_vs_A','rescued_AB','used_C'],fields)},
                  file='experiments/'+path))
    for arm in ('control','treatment'):
        f='complement/results/outcomes.csv'
        a=[r for r in rows(f) if r['arm']==arm and r['mode']=='originalAB']
        assert len(a)==len({r['case'] for r in a})==40
        count=lambda k:sum(int(r[k]) for r in a)
        records.append(dict(stage='P40',filters='originalAB gate_abc '+arm,n=40,all_fail=count('all_fail'),final_good=count('gate_abc_good'),
                    final_leak=count('gate_abc_leak'),lost_vs_A=count('gate_abc_lost'),rescued_AB=count('gate_abc_rescue'),
                    used_C=count('gate_abc_use_c'),file='experiments/'+f))
    fields=['all_fail','final_good','final_leak','lost','rescue','use_c']
    for policy in ['ordinary','all','adaptive','locate_only']:
        collect('N48','adaptive/results/totals.csv',fields,scope='primary',policy=policy)
    for policy in ['guided_all','guided_select']:
        collect('N48','adaptive/results/guided/totals.csv',fields,mode='primary',policy=policy)
    for scope in ['primary','uniform','relaxed']:
        for policy,ranker in [('adaptive','old'),('value','old'),('value','value'),('value','guard_c')]:
            collect('T28','increment/results/totals.csv',['all_fail','good','leak','lost','rescue','use_c'],scope=scope,policy=policy,ranker=ranker)
    for r in records:assert int(r['final_good'])+int(r['all_fail'])<=int(r['n'])
    save(T/'generation.csv',records)
    records=[]
    for d in rows('stopping/results/totals.csv'):
        if d['policy'] not in ['stop','always','adaptive','risk','random_expected']:continue
        n=int(d['n']);k=int(float(d['extra']))
        records.append(dict(scope=d['scope'],policy=d['policy'],n=n,extra=k,calls=2*n+k if d['scope']!='prior28' else '',
                            accepted=d['selected_c'],good=d['good'],leak=d['leak'],fixed_vs_AB=d['fixed'],lost_vs_AB=d['lost'],
                            extra_tokens=d['extra_tokens'],total_tokens=d['total_tokens'] if d['scope']!='prior28' else ''))
    save(T/'stopping.csv',records)

library()
generation()
