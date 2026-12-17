"""Learned task transformation, no mechanics given:  (I + lam A_j(q)) f_lam = f_0 + lam b_j  for every single change j at level lam.
A_j is estimated from >=2 levels of the SAME single change:  D_lam := (f_lam-f_0)/lam = b_j - A_j f_lam  =>  differences between levels give A_j on span{f_lam - f_lam'}.
Composition: f_S = (I+sum lam_i A_i)^-1 (f_0 + sum lam_i b_i).   A_j = 0 recovers adding accelerations."""
import numpy as np
LV=np.array([-.5,-.25,.25,.5])
def fit(f0,F,rc=1e-8,ridge=0.):
    """f0 (K,d), F (4,K,d): K points sharing one configuration q. Returns A (d,d), b (K,d)"""
    D=(F-f0)/LV[:,None,None];X=(F-F.mean(0)).reshape(-1,F.shape[2]);Y=-(D-D.mean(0)).reshape(-1,F.shape[2])
    if ridge:G=X.T@X;A=np.linalg.solve(G+ridge*np.eye(len(G)),X.T@Y).T
    else:A=np.linalg.lstsq(X,Y,rcond=rc)[0].T
    return A,(D+F@A.T).mean(0)
def comp(f0,par,lam):
    d=f0.shape[1];return np.linalg.solve(np.eye(d)+sum(l*A for l,(A,_) in zip(lam,par)),(f0+sum(l*b for l,(_,b) in zip(lam,par))).T).T
if __name__=='__main__':
    import analysis as An
    from mujoco_envs import SPEC
    for nm in('Quad3D','Swimmer','ArmPayload','InvertedDoublePendulum','Reacher','HalfCheetah','Hopper','Walker2d','Ant'):
      for grav in(0,1):
        SP=SPEC[nm];
        r=np.random.default_rng(5);S=An.Sys(nm,30,r);par=S.e.params;js=[j for j in range(S.k) if grav or par[j]!='gravity'];one=np.ones(S.k);Kp=24
        if grav and 'gravity' not in par:continue
        # K points per configuration: keep q, resample v and u across the data set
        Q=np.repeat(S.Q,Kp,0);V=S.V[r.integers(30,size=30*Kp)]*r.uniform(.3,1.5,(30*Kp,1));U=S.U[r.integers(30,size=30*Kp)];S.Q,S.V,S.U=Q,V,U;z=S.terms(one);f0=S.acc(z);sc=f0.std(0)+1e-6;f0=f0/sc
        F={j:np.array([S.acc(S.terms(one+v*np.eye(S.k)[j]))/sc for v in LV]) for j in js};P=[{j:fit(f0[g*Kp:(g+1)*Kp],F[j][:,g*Kp:(g+1)*Kp]) for j in js} for g in range(30)]
        ea,el,ni,eo=[],[],[],[]
        for t in range(16):
            c=r.choice(js,min(len(js),r.integers(3,5)),replace=False);out=t%2;ii=r.integers(4,size=len(c));lam=LV[ii] if not out else np.where(r.random(len(c))<.5,-.65,.9);p=one.copy();p[c]+=lam
            y=S.acc(S.terms(p))/sc;yl=np.concatenate([comp(f0[g*Kp:(g+1)*Kp],[P[g][j] for j in c],lam) for g in range(30)]);m=np.sqrt(((y-f0)**2).mean())
            if not out:ya=f0+sum(F[j][i]-f0 for j,i in zip(c,ii));ea.append(np.sqrt(((ya-y)**2).mean())/m);el.append(np.sqrt(((yl-y)**2).mean())/m)
            else:
                q=[np.linalg.solve(np.stack([LV,LV**2],1).T@np.stack([LV,LV**2],1),np.stack([LV,LV**2],1).T@(F[j]-f0).reshape(4,-1)) for j in c];ya=f0+sum((w[0]*l+w[1]*l*l).reshape(f0.shape) for w,l in zip(q,lam));ni.append(np.sqrt(((ya-y)**2).mean())/m);eo.append(np.sqrt(((yl-y)**2).mean())/m)
        print('%-23s grav %d | seen levels: add accel %.3f  learned LFT %.1e | unseen levels: add accel (quadratic) %.3f  LFT %.1e'%(nm,grav,np.median(ea),np.median(el),np.median(ni),np.median(eo)),flush=True)
