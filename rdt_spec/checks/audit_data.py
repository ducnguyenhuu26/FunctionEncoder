"""Reproduce two protocol issues without training. Original simulator and sampling."""
from pathlib import Path
import sys, os, tempfile
os.environ['CUDA_VISIBLE_DEVICES']=''
root=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'starter'),str(root/'archive/code')]
src=(root/'archive/code/gpu_suite.py').read_text()
prefix=src.split('# ---------- data:')[0]
tracking='def track('+src.split('def track(')[1].split('    def dotrack')[0]
with tempfile.TemporaryDirectory() as out:
    for env in ('Quad3D_fixg','ArmPayload_fixg','AUV','Arm7'):
        sys.argv=['audit','--env',env,'--seeds','0','1','2','3','4','--threads','1','--out',out]
        exec(compile(prefix,'gpu_suite_prefix','exec'),globals())
        if env in ('ArmPayload_fixg','Arm7'):
            sc=np.ones((E,1,d))
            exec(compile(tracking,'gpu_suite_screen','exec'),globals())
            chosen=pick!=np.arange(o.track)
            print(env,'candidate id != replay id',chosen.sum(),'/',pick.size,
                  'per seed',chosen.sum(1).tolist(), 'screened above threshold',int((np.take_along_axis(sa,pick,1)>=.02).sum()))
        # Independent stress probe of the old outcome mask, NOT the original Kaggle split.
        a=0
        b=0
        changed=[]
        for s in range(5):
            r=np.random.default_rng(3200+s)
            train_y=f(*sample(r,4096),np.zeros(k))
            sd=train_y.std(0)+1e-6
            X=sample(r,500)
            for c in [3,4]:
                for i in range(30):
                    L=np.zeros(k)
                    L[r.choice(k,c,replace=False)]=r.choice(NEW,c)
                    y=f(*X,L)
                    assert np.isfinite(y).all()
                    valid=np.abs((y-train_y.mean(0))/sd).max(-1)<10
                    a+=int((~valid).sum())
                    b+=len(valid)
                    changed.append(int((~valid).sum()))
        print(env,'old 10-sigma rule would drop',a,'/',b,'queries in',np.count_nonzero(changed),'/ 300 tasks, max excluded per task',max(changed))
    sys.argv=['audit','--env','Quad3D','--out',out]
    exec(compile(prefix,'gpu_suite_prefix','exec'),globals())
    import itertools
    for c in [3,4]:
        combos=list(itertools.combinations(range(k),c))
        wrong=[js for js in combos if (g_ in js and (0 in js or 1 in js)) != (g_ in js and e.params.index('mass_only') in js)]
        print('Quad3D',c,'edits. False mass x gravity tags',len(wrong),'/',len(combos),[[e.params[i] for i in js] for js in wrong])
