"""Reference robust Gauss-Newton. Context axis is penultimate in y.
The callback receives [...,k] and returns (prediction [...,n,d], Jacobian [...,n,d,k]).
Use the same objective for all descriptor-conditioned heads. No access to query labels.
"""
import torch

@torch.no_grad()
def infer(callback, y, mask, k, steps=12, sigma=.05, threshold=3.):
    if y.dtype not in (torch.float32,torch.float64) or mask.shape != y.shape[:-1]:
        raise ValueError('check dtype or mask')
    if not mask.bool().any(-1).all() or not torch.isfinite(y).all():
        raise ValueError('require at least one observation, finite zero padding')
    valid=mask.bool().unsqueeze(-1)
    var=sigma**2+.02**2
    prior=4.
    eye=torch.eye(k,dtype=y.dtype,device=y.device)
    def evaluate(l):
        z,J=callback(l)
        r=torch.where(valid,y-z,0.)
        a=r.abs()
        rho=torch.where(a<=threshold,.5*r.square(),threshold*(a-.5*threshold))
        loss=rho.sum((-1,-2))/var+.5*prior*l.square().sum(-1)
        return loss,r,J
    def run(init):
        l=y.new_full((*y.shape[:-2],k),init)
        damping=torch.full_like(l[...,0],.01)
        loss,r,J=evaluate(l)
        for _ in range(steps):
            w=valid.to(y.dtype)*(threshold/r.abs().clamp_min(threshold))
            B=J.flatten(-3,-2)
            WT=B.mT*w.flatten(-2).unsqueeze(-2)
            H=WT@B/var+prior*eye
            g=(WT@r.flatten(-2).unsqueeze(-1)).squeeze(-1)/var-prior*l
            system=H+damping[...,None,None]*torch.diag_embed(H.diagonal(dim1=-2,dim2=-1))
            delta=torch.linalg.solve(system,g.unsqueeze(-1)).squeeze(-1)
            cand=(l+delta).clamp(-.85,1.5)
            new,nr,nJ=evaluate(cand)
            ok=new<loss
            l=torch.where(ok[...,None],cand,l)
            r=torch.where(ok[...,None,None],nr,r)
            J=torch.where(ok[...,None,None,None],nJ,J)
            loss=torch.where(ok,new,loss)
            damping=torch.where(ok,damping/3,damping*10).clamp(1e-6,1e8)
        return l,loss
    a,ca=run(0.)
    b,cb=run(-.15)
    l=torch.where((ca<=cb)[...,None],a,b)
    if not torch.isfinite(l).all() or not torch.isfinite(torch.minimum(ca,cb)).all():
        raise ArithmeticError('nonfinite estimate')
    return l,torch.minimum(ca,cb)
