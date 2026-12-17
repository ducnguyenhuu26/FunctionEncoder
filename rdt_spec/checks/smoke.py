"""Short integration smoke only. Adapts the original batched driver in memory.
Run from any directory with python checks/smoke.py. No full training."""
from pathlib import Path
import os, sys, tempfile
os.environ["CUDA_VISIBLE_DEVICES"] = ""
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'starter'),str(root/'archive/code')]
import numpy as np, torch, mujoco, gymnasium
from rdt_core import partition, penalty, predict, RIDGE
print('Versions',sys.version.split()[0],torch.__version__,np.__version__,mujoco.__version__,gymnasium.__version__)
src = (root/'archive/code/gpu_suite.py').read_text()
# Load only dataset, model and training definitions, never the old report or launcher.
src = src.split('# ---------- batched task inference')[0]
src = src.replace('type(S) in(Sym,Psd)', 'isinstance(S,(Sym,Psd))')
src = src.replace("'psd':Psd,", "'psd':Psd,'psd_v2':Guarded,")
with tempfile.TemporaryDirectory() as out:
    for env in ('Quad3D_fixg','ArmPayload_fixg','AUV','Arm7'):
        sys.argv = ['smoke','--env',env,'--seeds','61','62','--steps','60','--N','192',
                    '--width','64','--batch','128','--threads','1','--track','0',
                    '--methods','psd_v2','psd','lft','--out',out]
        exec(compile(src, 'gpu_suite_prefix', 'exec'), globals())
        class Guarded(Psd):
            def parts(self,x,xq,u):
                h,_ = LFT.parts(self,x,xq,u)
                return h, partition(self.A(xq).reshape(E,-1,k+1,d,d))
            def apply(self,p,lam):
                return predict(*p,lam)
            def reg(self,p):
                return penalty(p[1]).mean(1).sum()
        batch = [sample(np.random.default_rng(7000+s),128) for s in o.seeds]
        q,v,u = [np.stack(b) for b in zip(*batch)]
        with torch.no_grad():
            inputs = fx(q,v),fq(q),T(u)
            lv = np.zeros(k)
            lv[:4] = [-.6,.75,-.4,.4]
            truth = T(np.stack([f(*b, lv) for b in batch])/sc)
            desc = T(lv).expand(E,128,k)
        for name in o.methods:
            net = train(name)
            with torch.no_grad():
                p = net.parts(*inputs)
                z = net.apply(p,desc)
                assert z.shape == truth.shape and torch.isfinite(z).all()
                assert all(torch.isfinite(a).all() for a in net.parameters())
                if name == 'psd_v2':
                    z2, jac = predict(*p, desc, True)
                    torch.testing.assert_close(z,z2)
                    assert torch.isfinite(jac).all()
                    assert torch.linalg.cond(p[1].sum(2)).max() <= 1 + d/RIDGE + 1.
                print(env, name, 'PASS 2 seeds, 1 descriptor, finite RMSE', float((z-truth).square().mean().sqrt()))
