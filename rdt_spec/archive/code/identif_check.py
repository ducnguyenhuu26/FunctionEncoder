"""(1) the 2-D counterexample vs the exact error formula. (2) when is the extension of A_j outside U_j determined?
Claim: if A_j is self-adjoint in the metric M0 (A_j = M0^-1 M_j', M_j' symmetric) and U_j contains range(A_j), then A_j = 0 on the M0-complement of U_j, so the M0-minimum-norm solution is exact."""
import numpy as np
from lft_test import fit,comp,LV
for c in(0.,1.):
    A1=np.diag([0,c]);f=lambda l1,l2:np.linalg.solve(np.eye(2)+l1*A1,[l1,l2]);tr=[f(t,0) for t in LV]+[f(0,t) for t in LV];S=f(.5,.5);print('c =',c,'training',np.round(tr,3).ravel()[[0,1,-2,-1]],'test',S.round(4))
    Ahat=np.zeros((2,2));Pi=np.diag([1.,0]);e=np.array([.5,.5])-S;print('   min-norm error',e.round(4),' formula',(np.linalg.inv(np.eye(2)+.5*Ahat)@(.5*A1@(np.eye(2)-Pi)@(S-f(.5,0)))).round(4))
def fitM(f0,F,M):
    L=np.linalg.cholesky(M);D=(F-f0)/LV[:,None,None];X=(F-F.mean(0)).reshape(-1,len(M));Y=-(D-D.mean(0)).reshape(-1,len(M));At=np.linalg.lstsq(X@L,Y,rcond=1e-8)[0].T;A=At@L.T;s=np.linalg.svd(X,compute_uv=False);return (A,(D+F@A.T).mean(0)),int((s>1e-7*max(s[0],1e-12)).sum())
import analysis as An,ext_envs
print('%-12s %9s %9s %9s   coverage rank(U_j)/d per change'%('system','add','min-norm','M0-norm'))
for nm in('Quad3D','ArmPayload','AUV','Arm7','Reacher_free','IDP_free','Swimmer','Hopper','Walker2d','HalfCheetah','Circuit','Satellite','CartPole','Acrobot'):
    ext=nm in ext_envs.FN;r=np.random.default_rng(5);K=24;G=12;n=G*K
    if ext:
        e=ext_envs.Ext(nm);par=e.params;k=len(par);q,v,u=e.sample(r,n);q=np.repeat(q[::K],K,0);fn=lambda l:e.f(q,v,u,l)
        if nm in('Circuit','Satellite'):
            M=np.array([[1.,.2*.9,.09],[.18,.8,.126],[.09,.126,.6]]) if nm=='Circuit' else ext_envs.J0+ext_envs.J1;M0=np.repeat(M[None],G,0)
        else:
            t=q[::K];M0=np.empty((G,2,2))
            if nm=='CartPole':s=.4*.5*np.cos(t[:,1]);M0[:,0,0]=1.4;M0[:,0,1]=M0[:,1,0]=s;M0[:,1,1]=4/3*.4*.25
            else:c2=np.cos(t[:,1]);M0[:,0,0]=.25+1.25+c2+.6;M0[:,0,1]=M0[:,1,0]=.25+.5*c2+.3;M0[:,1,1]=.55
        js=list(range(k))
    else:
        S=An.Sys(nm,G,r);par=S.e.params;k=S.k;js=[j for j in range(k) if par[j]!='gravity'];S.Q=np.repeat(S.Q,K,0);S.V=S.V[r.integers(G,size=n)]*r.uniform(.3,1.5,(n,1));S.U=S.U[r.integers(G,size=n)];M0=S.terms(np.ones(k))[0][::K];fn=lambda l:S.acc(S.terms(1+l))
    f0=fn(np.zeros(k));sc=f0.std(0)+1e-6;f0=f0/sc;F={j:np.array([fn(l*np.eye(k)[j])/sc for l in LV]) for j in js};E=np.zeros(3);den=0.;rk={j:[] for j in js};P1=[];P2=[]
    for g in range(G):
        s=slice(g*K,(g+1)*K);W=M0[g]*sc[:,None]*sc[None];W=W/np.trace(W)*len(W);P1.append({j:fit(f0[s],F[j][:,s]) for j in js});d={}
        for j in js:d[j],c=fitM(f0[s],F[j][:,s],W);rk[j].append(c)
        P2.append(d)
    for t in range(12):
        c=r.choice(js,min(3,len(js)),replace=False);i=r.integers(4,size=len(c));lam=np.zeros(k);lam[c]=LV[i];y=fn(lam)/sc;a=f0+sum(F[j][h]-f0 for j,h in zip(c,i))
        for g in range(G):s=slice(g*K,(g+1)*K);E+=[((a[s]-y[s])**2).sum()]+[((comp(f0[s],[P[g][j] for j in c],LV[i])-y[s])**2).sum() for P in(P1,P2)]
        den+=((y-f0)**2).sum()
    print('%-12s %9.1e %9.1e %9.1e   %s'%((nm,)+tuple(np.sqrt(E/den))+({par[j]:f'{np.median(rk[j]):.0f}/{len(sc)}' for j in js},)),flush=True)
