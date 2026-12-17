"""E5 premise: with exact operators, one bilinear numerator term fitted on ONE mass x gravity pair repairs all other pairs. Quad3D, instantaneous dynamics."""
import numpy as np,mujoco
from mujoco_envs import MJ
from cover import parts

e=MJ('Quad3D',1);k=len(e.params);m,g=e.params.index('mass_only'),e.params.index('gravity');r=np.random.default_rng(0)
Q,V,U=[np.asarray(z) for z in e.sample(r,200)][:3];no=yes=den=0.
for i in range(12):
    vv,uu=V[r.integers(200,size=16)],U[r.integers(200,size=16)]
    def sys(l):
        a=np.zeros(k);a[[m,g]]=l;return parts(e.model(1+a),Q[i],vv,uu)
    f=lambda l:(lambda M,F:np.linalg.solve(M,F.T).T)(*sys(l))
    M0=sys((0,0))[0];A=np.linalg.solve(M0,sys((1,0))[0]-M0);I=np.eye(e.nv);f0=f((0,0))
    bm=(f((.5,0))@(I+.5*A).T-f0)/.5;bg=(f((0,.5))-f0)/.5
    pr=lambda l,b:np.linalg.solve(I+l[0]*A,(f0+l[0]*bm+l[1]*bg+l[0]*l[1]*b).T).T
    bmg=(f((.5,.5))@(I+.5*A).T-f0-.5*bm-.5*bg)/.25
    for l in [(-.6,.75),(.75,.75),(.4,-.6),(-.4,-.4)]:
        t=f(l);no+=((pr(l,0*bmg)-t)**2).sum();yes+=((pr(l,bmg)-t)**2).sum();den+=((t-f0)**2).sum()
print('relative error on 4 unseen pairs: no pair term %.3f, pair term fitted on one pair %.1e'%((no/den)**.5,(yes/den)**.5))
