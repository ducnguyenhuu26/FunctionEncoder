"""Exact composition error of the minimum-norm transformation:  fhat_S - f_S = + Phat^-1 sum_j lam_j A_j (I-Pi_j) (f_S - f_j),  A_j true (M0^-1 dM_j/dlam), Pi_j projector on U_j(q)."""
import numpy as np,analysis as An
from lft_test import fit,comp,LV
for nm in('Quad3D','AUV','ArmPayload','Arm7','Reacher','Ant','InvertedDoublePendulum','HalfCheetah','Swimmer','Hopper','Walker2d'):
    r=np.random.default_rng(5);S=An.Sys(nm,12,r);js=[j for j in range(S.k) if S.e.params[j]!='gravity'];one=np.ones(S.k);K=24
    Q=np.repeat(S.Q,K,0);V=S.V[r.integers(12,size=12*K)]*r.uniform(.3,1.5,(12*K,1));U=S.U[r.integers(12,size=12*K)];S.Q,S.V,S.U=Q,V,U;z=S.terms(one);f0=S.acc(z);sc=f0.std(0)+1e-6;f0=f0/sc;X={j:[S.terms(one+v*np.eye(S.k)[j]) for v in LV] for j in js};F={j:np.array([S.acc(t)/sc for t in X[j]]) for j in js}
    num=den=tot=dfc=0.
    for g in range(12):
        s=slice(g*K,(g+1)*K);A={j:np.linalg.solve(z[0][g*K],(X[j][3][0][g*K]-z[0][g*K])/.5)*sc[None]/sc[:,None] for j in js};P={j:fit(f0[s],F[j][:,s]) for j in js};Pi={}
        for j in js:
            D=(F[j][:,s]-F[j][:,s].mean(0)).reshape(-1,f0.shape[1]);_,w,vt=np.linalg.svd(D,full_matrices=False);vt=vt[w>1e-8*w[0]] if w[0]>1e-10 else vt[:0];Pi[j]=vt.T@vt
        for t in range(10):
            c=r.choice(js,min(len(js),3),replace=False);i=r.integers(4,size=len(c));p=one.copy();p[c]+=LV[i];y=S.acc(S.terms(p))[s]/sc;e=comp(f0[s],[P[j] for j in c],LV[i])-y;d=len(sc);Ph=np.eye(d)+sum(l*P[j][0] for j,l in zip(c,LV[i]));rhs=sum(l*(y-F[j][ii][s])@(np.eye(d)-Pi[j]).T@A[j].T for j,l,ii in zip(c,LV[i],i));pr=np.linalg.solve(Ph,rhs.T).T;num+=((e-pr)**2).sum();den+=(e**2).sum();tot+=((y-f0[s])**2).sum()
    print('%-23s actual error / change %.1e | formula mismatch / change %.1e'%(nm,np.sqrt(den/tot),np.sqrt(num/tot)),flush=True)
