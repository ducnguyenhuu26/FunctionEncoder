"""Fixed task design and global DEV decision. Requires only Python stdlib.
Use 'python checks/protocol.py gate DEV.csv' on the dedicated DEV export.
"""
import csv, hashlib, itertools, json, math, statistics, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'spec/plan.json').read_text())
path=root/'spec/main_new.csv'
def generate():
    for env,names in cfg['factor_order'].items():
        k=len(names)
        for c in cfg['edits']:
            strata={s:[] for s in cfg['strata']}
            for mask in itertools.combinations(range(k),c):
                for vals in itertools.product(cfg['new'],repeat=c):
                    l=[0.]*k
                    for i,v in zip(mask,vals):
                        l[i]=v
                    ne=sum(abs(v)>.5 for v in vals)
                    name='interp' if ne==0 else 'extra' if ne==c else 'mixed'
                    key=f"{cfg['manifest_rng']}|{env}|"+','.join(f'{v:.2f}' for v in l)
                    strata[name].append((hashlib.sha256(key.encode()).hexdigest(),l))
            total=sum(map(len,strata.values()))
            for name,pool in strata.items():
                n=cfg['strata'][name]
                if len(pool)<2*n:
                    raise ValueError('cannot form disjoint strata')
                pool.sort()
                for a,split in enumerate(('dev','test')):
                    for uid,l in pool[a*n:(a+1)*n]:
                        yield dict(split=split,env=env,task_id=uid[:20],edits=c,stratum=name,
                                   weight=len(pool)/total/n/len(cfg['edits']),lam=json.dumps(l,separators=(',',':')))
def manifest():
    rows=list(generate())
    with path.open() as f:
        loaded=list(csv.DictReader(f))
    if loaded!=[{k:str(v) for k,v in x.items()} for x in rows]:
        raise ValueError('manifest does not match plan')
    return rows

def paired(diffs):
    # Enumerate the ordinary nonparametric paired seed bootstrap, all 5^5 resamples.
    n=len(diffs)
    draws=sorted(sum(x)/n for x in itertools.product(diffs,repeat=n))
    def q(p):
        h=(len(draws)-1)*p
        i=int(h)
        return draws[i]+(h-i)*(draws[i+1]-draws[i])
    return dict(seed_deltas=diffs,mean=statistics.mean(diffs),lo=q(.025),hi=q(.975))

def decide(rows):
    dev=[x for x in manifest() if x['split']=='dev']
    seeds=cfg['seeds']
    methods=cfg['heads']
    expected={(x['env'],s,m,x['task_id']) for x in dev for s in seeds for m in methods}
    got={}
    for r in rows:
        key=(r['env'],int(r['seed']),r['method'],r['task_id'])
        if r['split']!='dev' or r['mode']!='zero' or r['status']!='ok' or int(r['n_query'])!=cfg['queries_per_task']:
            raise ValueError('invalid DEV row or failed run')
        if key not in expected or key in got:
            raise ValueError('unexpected or duplicate cell '+str(key))
        val=float(r['rmse'])
        if not math.isfinite(val) or val<0:
            raise ValueError('invalid RMSE')
        got[key]=val
    if set(got)!=expected:
        raise ValueError(f'missing {len(expected-set(got))} cells')
    def score(e,s,m):
        return math.fsum(x['weight']*got[e,s,m,x['task_id']] for x in dev if x['env']==e)
    alt=cfg['alternate']
    out={}
    def duel(m,rival):
        ci={e:paired([score(e,s,m)-score(e,s,rival) for s in seeds]) for e in cfg['factor_order']}
        return dict(by_env=ci,losses=sum(x['lo']>0 for x in ci.values()))
    cand,rival=cfg['primary_candidate'],cfg['first_stage_rival']
    # Stage 1: psd_v2 against psd_v1. Stage 2: the survivor against free A.
    out['stage1_'+cand+'_vs_'+rival]=duel(cand,rival)
    m=rival if out['stage1_'+cand+'_vs_'+rival]['losses']>=cfg['switch_at'] else cand
    for q in (cand,rival):
        out[q+'_vs_'+alt]=duel(q,alt)
    out['survivor']=m
    out['selected']=alt if out[m+'_vs_'+alt]['losses']>=cfg['switch_at'] else m
    out['manifest_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    out['plan_sha256']=hashlib.sha256((root/'spec/plan.json').read_bytes()).hexdigest()
    return out

def check():
    rows=manifest()
    assert len({x['task_id'] for x in rows})==len(rows)==512
    assert len({(x['env'],x['lam']) for x in rows})==len(rows)
    for e in cfg['factor_order']:
        for split in ['dev','test']:
            group=[x for x in rows if x['env']==e and x['split']==split]
            assert len(group)==64 and abs(sum(x['weight'] for x in group)-1)<1e-12
    fake=[dict(split='dev',mode='zero',status='ok',n_query=500,env=x['env'],task_id=x['task_id'],
               method=m,seed=s,rmse=.2) for x in rows if x['split']=='dev' for s in cfg['seeds'] for m in cfg['heads']]
    assert decide(fake)['selected']=='psd_v2'
    for r in fake:
        if r['method']=='psd_v2' and r['env'] in ('Arm7','AUV'):
            r['rmse']=.3
    assert decide(fake)['selected']=='psd_v1'      # stage 1 replaces v2
    for r in fake:
        if r['method']=='psd_v1' and r['env'] in ('Arm7','AUV'):
            r['rmse']=.3
    assert decide(fake)['selected']=='lft'         # both PSD heads lose to free A
    one=[dict(r,rmse=.3 if r['method']=='psd_v2' and r['env']=='Arm7' else .2) for r in fake]
    assert decide(one)['selected']=='psd_v2'       # a single loss does not switch
    for bad in [fake[:-1],fake+[fake[0]]]+[[dict(fake[0],**changes)]+fake[1:] for changes in
              [dict(split='test'),dict(rmse='nan'),dict(n_query=499),dict(status='failed')]]:
        try:
            decide(bad)
        except ValueError:
            continue
        raise AssertionError('invalid data accepted')
    print('PASS 512 distinct descriptors within environments, weights, all gate branches and six rejection tests. Synthetic scores only.')
if __name__=='__main__':
    if sys.argv[1:]==['build']:
        rows=list(generate())
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    elif len(sys.argv)==3 and sys.argv[1]=='gate':
        with open(sys.argv[2]) as f:
            result=decide(csv.DictReader(f))
        result['dev_sha256']=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
        print(json.dumps(result,indent=2))
    elif sys.argv[1:]:
        raise SystemExit('expected build, gate DEV.csv, or no arguments for checks')
    else:
        check()
