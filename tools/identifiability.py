"""Which joint responses do single changes determine on the simulators (paper, Appendix B)?

    python tools/identifiability.py SYSTEM         ranks of U_j, Proposition 4.2, singular-remainder proposition
    python tools/identifiability.py SYSTEM --law   residual of the affine law, matrix taken at the same (q, v)

Exact simulator responses only, CPU, about a minute per system. No learned model is read.
"""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, mujoco
from rdt.envs import make_env, marine
def meff(e,lam,q,v,u):
    "effective matrix of one step, black box: response to unit generalized forces"
    if e.name=='BlueROV2': return marine.mass_matrix(1+np.asarray(lam,float))
    m=e.model(1+np.asarray(lam,float)); d=mujoco.MjData(m); n=m.nv; R=[]
    for i in range(-1,n):
        mujoco.mj_resetData(m,d); d.qpos[:]=q; d.qvel[:]=v; d.ctrl[:]=u
        if i>=0: d.qfrc_applied[i]=1
        mujoco.mj_step(m,d); R.append((d.qvel-v)/e.dt)
    R=np.array(R); return np.linalg.inv((R[1:]-R[0]).T)


def law(nm):
    e=make_env(nm); r=np.random.default_rng(3); Q,V,U=e.sample(r,400); k=e.k; S=e.f(Q,V,U,np.zeros(k)).std(0); o=[]
    for i in range(20):
        q,v,u=Q[i],V[i],U[i]; G=lambda l,vv=v:S[:,None]*meff(e,l,q,vv,u)*S
        f=lambda l:e.f(q[None],v[None],u[None],l)[0]/S
        D=G(np.zeros(k)); Dj=[G(np.eye(k)[j])-D for j in range(k)]; f0=f(np.zeros(k)); b=[(np.linalg.solve(D,(D+.5*Dj[j])@f(.5*np.eye(k)[j]))-f0)/.5 for j in range(k)]
        sc=np.trace(D)/e.d; w0=min(np.linalg.eigvalsh((B+B.T)/2)[0] for B in Dj)/sc; vd=np.linalg.norm(G(np.zeros(k),V[i+50])-D)/np.linalg.norm(D)
        for _ in range(4):
            l=r.choice([-.6,-.4,.4,.75],k); M=D+sum(x*B for x,B in zip(l,Dj)); p=np.linalg.solve(M,D@(f0+sum(x*y for x,y in zip(l,b)))); t=f(l); o.append((np.linalg.norm(p-t)/np.linalg.norm(t),w0,vd))
    o=np.array(o); print(nm,'max rel resid %.1e min eig Dj %.1e vel-dep med %.1e max %.1e'%(o[:,0].max(),o[:,1].min(),np.median(o[:,2]),o[:,2].max()))


def ident(nm):
    from rdt.config import plan
    P=plan(); TR=sorted(P['train']); NEW=P['new']
    e=make_env(nm); k,d=e.k,e.d; r=np.random.default_rng(0); Q,V,U=e.sample(r,2000); S=e.f(Q,V,U,np.zeros(k)).std(0)
    NW,NQ=30,10; tol=1e-7; expl=nm in('Quad3D_fixg','AUV')
    LV={1:[.5],2:[-.5,.5],4:TR}
    c5=[.5*np.array(c,float) for c in itertools.product([0,1],repeat=k) if sum(c)>=2]
    alln=[np.array(c) for c in itertools.product([0.]+list(NEW),repeat=k) if np.count_nonzero(c)>=2]
    cn=[alln[i] for i in r.choice(len(alln),40,replace=False)]
    def rigid(l,q):
        m=e.model(1+np.asarray(l,float)); dd=mujoco.MjData(m); dd.qpos[:]=q; mujoco.mj_forward(m,dd); M=np.zeros((d,d)); mujoco.mj_fullM(m,M,dd.qM); return M+m.opt.timestep*np.diag(m.dof_damping)
    def orth(C):
        if C.shape[1]==0: return np.zeros((d,0))
        u,s,_=np.linalg.svd(C,full_matrices=False); return u[:,s>tol*max(s[0],1e-300)] if s[0]>1e-9 else np.zeros((d,0))
    def null(C):
        u,s,vt=np.linalg.svd(C); s=np.r_[s,np.zeros(C.shape[1]-len(s))]; return vt[s<1e-6].T
    Js=[J for n in range(1,k+1) for J in itertools.combinations(range(1,k+1),n)]
    def closure(Us,A):
        Us=list(Us)
        while True:
            old=[u.shape[1] for u in Us]
            for J in Js:
                # x in all U_j (j in J) and sum A_j x = x
                C=np.concatenate([np.eye(d)-Us[j]@Us[j].T for j in J]+[np.eye(d)-sum(A[j] for j in J)])
                X=null(C)
                if X.shape[1]:
                    for i in range(1,k+1):
                        if i not in J: Us[i]=orth(np.c_[Us[i],X])
            if old==[u.shape[1] for u in Us]: return Us
    ranks={}; cnt={}; dif=[]
    for i0 in range(NQ):
        q=Q[i0]; idx=r.integers(0,2000,NW); VV,UU,QQ=V[idx],U[idx],np.repeat(q[None],NW,0)
        def f(l,n=NW):
            y=e.f(QQ[:n],VV[:n],UU[:n],l)
            if expl:
                R=rigid(l,q); y2=np.array([np.linalg.solve(R,meff(e,l,q,VV[w],UU[w])@y[w]) for w in range(n)]); dif.append((((y2-y)/S)**2).mean()/((y/S)**2).mean()); y=y2
            return y/S
        G=(lambda l:S[:,None]*rigid(l,q)*S) if expl else (lambda l:S[:,None]*meff(e,l,q,VV[0],UU[0])*S)
        D=G(np.zeros(k)); Bl=[G(np.eye(k)[j])-D for j in range(k)]; sc=np.trace(D)/d; D/=sc
        cl=lambda B:(B+B.T)/2 if np.linalg.norm(B)>1e-8 else 0*B
        Bl=[cl(B/sc) for B in Bl]; Bl=[cl(D-sum(Bl))]+Bl; A=[np.linalg.solve(D,B) for B in Bl]
        single={(j,t):f(t*np.eye(k)[j]) for j in range(k) for t in set(TR)|{.5}}
        tgt=[(tag,l,f(l,1)[0]) for tag,tg in(('c+.5',c5),('new',cn)) for l in tg]
        for L,T in LV.items():
            a=.5
            Us=[np.zeros((d,0))]+[orth(np.concatenate([(single[j,t]-single[j,a]).T for t in T if t!=a]+[np.zeros((d,0))],1)) for j in range(k)]
            Uc=closure(Us,A); ranks.setdefault(L,[]).append([u.shape[1] for u in Us[1:]]+[u.shape[1] for u in Uc[1:]])
            kers=[]
            for i in range(k+1): w_,E_=np.linalg.eigh(Bl[i]); kers.append(E_[:,w_<1e-6])
            for tag,lam,z in tgt:
                X=[np.zeros(d)]+[z-single[j,a][0] for j in range(k)]; Lm=np.r_[0,lam]
                rs=lambda UU_:max(np.linalg.norm(X[j]-UU_[j]@(UU_[j].T@X[j]))/(np.linalg.norm(X[j])+1e-300) for j in range(1,k+1) if Lm[j])<1e-5
                amb=False
                for i in range(k+1):
                    if kers[i].shape[1]==d: continue
                    for j in range(1,k+1):
                        if i==j: continue
                        N=orth(np.c_[Us[i],Us[j],kers[i]]); y=Lm[j]*X[j]-Lm[i]*X[i]; x=y-N@(N.T@y)
                        if np.linalg.norm(x)>1e-5*np.linalg.norm(y)+1e-9: amb=True
                s1,s2=rs(Us),rs(Uc); cnt.setdefault((L,tag),[]).append([s1,s2,amb,not(s2 or amb),s2 and amb])
    print(nm,'d',d,'explicit-drag rel diff %.1e'%(np.mean(dif)**.5 if dif else 0),'rank D_i',[d-x.shape[1] for x in kers])
    for L in LV: v=np.array(ranks[L]); print('  levels',L,'rank U',v[:,:k].min(0),v[:,:k].max(0),'closure',v[:,k:].min(0))
    for kk,v in cnt.items(): print('  ',kk,'Prop %.3f closure %.3f ambiguous %.3f undecided %.3f CONTRADICTION %d'%(*np.mean(v,0)[:4],np.sum(v,0)[4]))


if __name__ == '__main__':
    (law if '--law' in sys.argv else ident)(sys.argv[1])
