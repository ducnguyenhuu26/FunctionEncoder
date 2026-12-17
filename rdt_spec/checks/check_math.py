from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'starter'))
from rdt_core import partition, predict, penalty, compose, witness, pencil, chain, RIDGE
import torch as t

t.set_num_threads(1)
t.manual_seed(712)
t.set_default_dtype(t.float64)
close=lambda a,b:t.testing.assert_close(a,b,atol=1e-10,rtol=1e-10)
mx=0.
for d in (2,4,6,7):
    k=5
    raw=t.randn(2,96,k+1,d,d,requires_grad=True)
    h=t.randn(2,96,k+1,d,requires_grad=True)
    blocks=partition(raw)
    lam=2.35*t.rand(2,96,k)-.85
    D,M=pencil(blocks,lam)
    lo=(1+lam).amin(-1).clamp_max(1)
    hi=(1+lam).amax(-1).clamp_min(1)
    assert (t.linalg.cond(D)<=1+d/RIDGE+1e-7).all()
    assert (t.linalg.cond(M)<=hi/lo*(1+d/RIDGE)+1e-6).all()
    close(predict(h,blocks,lam*0),h[...,0,:])
    z,J=predict(h,blocks,lam,True)
    singles=t.stack([predict(h,blocks,lam*e) for e in t.eye(k)],-2)
    close(compose(h[...,0,:],singles-h[...,0:1,:],blocks,lam),z)
    for j,e in enumerate(t.eye(k)):
        col=(predict(h,blocks,lam+1e-5*e)-predict(h,blocks,lam-1e-5*e))/2e-5
        mx=max(mx,float((J[...,j]-col).abs().max().detach()))
    # Only a common positive scale on the OFFSET factors is a gauge.
    W=t.tensor([1.]+[.3]*k)[:,None,None]*t.eye(d)
    close(partition((raw+W)*100-W),blocks)
    (z.square().mean()+.001*penalty(blocks).mean()).backward()
    assert t.isfinite(raw.grad).all() and t.isfinite(h.grad).all()
    close(partition(raw[0]),blocks[0])
    close(partition(raw[:,3:4]),blocks[:,3:4])
assert mx < 1e-7
print('PASS 768 batch points. Conditioning, scaling, nominal, interaction, isolation, backward. Max |Jac - central FD|',mx)
# Noncommuting example with a non-identity common metric. Vary inputs.
# Conjugate symmetric hidden-space operators into reported coordinates.
B1=t.diag(t.tensor([.25,0.,.1]))
B2=t.tensor([[.2,.11,.05],[.11,.3,.07],[.05,.07,.15]])
C=t.tensor([[2.,-.5,.4],[.5,1.,.3],[.1,.2,.8]])
blocks=C.T@t.stack([t.eye(3)-B1-B2,B1,B2])@C
D=blocks.sum(0)
A=t.linalg.solve(D,blocks[1:])
f0=t.randn(31,3)
b1=f0@A[0].T + t.randn(31,1)*t.linalg.solve(C,t.tensor([1.,0.,0.]))
h=t.stack([f0,b1,t.randn_like(f0)],1)
v=C.T@t.tensor([0.,1.,0.])
anchor=predict(h,blocks,t.tensor([-.5,0.]))
lam=t.tensor([-.6,.75])
h2,alt,shift=witness(h,blocks,lam,0,v,anchor)
assert t.linalg.eigvalsh(alt[0]).min()>0
close(alt.sum(0),D)
for direction in t.eye(2):
    for level in [-.6,-.5,-.25,.25,.5,.75]:
        close(predict(h2,alt,level*direction),predict(h,blocks,level*direction))
close(predict(h2,alt,lam)-predict(h,blocks,lam),shift)
assert shift.norm()>.05
print('PASS 12 axis tasks x 31 inputs unchanged. Max mixed displacement',float(shift.norm(dim=-1).max()))
# Approximate witness must not be reported as exact.
h[:,1] += .001 * t.randn_like(f0)
anchor=predict(h,blocks,t.tensor([-.5,0.]))
h2,alt,_=witness(h,blocks,lam,0,v,anchor)
q=t.tensor([.5,0.])
axis_delta=predict(h2,alt,q)-predict(h,blocks,q)
assert axis_delta.norm()>1e-7
print('PASS near-null control. Perturbed b changes axes by max',float(axis_delta.norm(dim=-1).max()))
# Normalized interior example. D=(1+RIDGE)I, c=0 or .8, D0 strictly above ridge.
h=t.cat([t.zeros(1,2),t.eye(2)])
def family(c):
    E=t.diag(t.tensor([0.,c]))
    return (1+RIDGE)*t.stack([t.eye(2)-E,E,t.zeros_like(E)])
a,b=family(0),family(.8)
for l in [-.5,-.25,.25,.5]:
    for e in t.eye(2):
        close(predict(h,a,l*e),predict(h,b,l*e))
gap=(predict(h,a,t.tensor([.5,.5]))-predict(h,b,t.tensor([.5,.5]))).norm()
close(gap,t.tensor(1/7))
print('PASS guarded PSD two-world minimax lower bound',float(gap/2))
# Sequential chaining of two edits misses the exact solve by lam1 lam2 P^-1 A1 (b2 - A2 z).
raw=t.randn(64,3,4,4);h=t.randn(64,3,4);p=partition(raw);l=2.35*t.rand(64,2)-.85
D,M=pencil(p,l);A=t.linalg.solve(D.unsqueeze(-3),p[...,1:,:,:]);z=chain(h,p,l,(0,1))
res=(l[:,:1]*l[:,1:])*(A[:,0]@(h[:,2]-(A[:,1]@z.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1)).squeeze(-1)
close(z-predict(h,p,l),t.linalg.solve(M,D@res.unsqueeze(-1)).squeeze(-1))
assert (z-chain(h,p,l,(1,0))).norm()>.1
close(chain(h,p,l*t.tensor([1.,0.]),(0,1)),predict(h,p,l*t.tensor([1.,0.])))
print('PASS chaining identity, order dependence, single-edit agreement')
# Historical head admits arbitrary scale along one coordinate with a fixed absolute ridge.
# Construct L factors. The limiting perturbation is visible in the Euclidean inverse norm.
print('scale,head,kappa_D,inverse_gain_at_minus_0.6')
for scale in [1.,1e2,1e4,1e6]:
    L=t.diag(t.tensor([1.,scale]))
    v=t.ones(2)/2**.5
    B=.8*t.outer(v,v)
    factors=L@t.stack([t.linalg.cholesky(t.eye(2)-B),.8**.5*t.outer(v,v)])
    old=factors@factors.mT
    old[0]+=.001*t.eye(2)
    new=partition(factors-t.tensor([1.,.3])[:,None,None]*t.eye(2))
    for name,p in [('psd_v1',old),('psd_v2',new)]:
        D,M=pencil(p,t.tensor([-.6]))
        gain=t.linalg.matrix_norm(t.linalg.solve(M,D),ord=2)
        print(scale,name,'%.6g'%t.linalg.cond(D),'%.6g'%gain)
        if name=='psd_v2':
            assert t.linalg.cond(D)<=1+2/RIDGE+1e-6 and gain <= (1+2/RIDGE)**.5/.4
        elif scale==1e6:
            assert gain>1e5
