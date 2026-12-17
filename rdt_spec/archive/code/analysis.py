"""Analysis paper, TRUE smooth dynamics (constraints disabled). Same physics in two coordinates:
 acceleration: a = f_theta(s,u)          force: R_theta(s,u,a) = M_theta(q) a + h_theta(q,v) - g_theta(u) = 0
A = per-task table (escape, law, n-shot errors), B = escape vs number of extra multi-change environments, C = learning curves."""
import sys,csv,numpy as np,mujoco
from mujoco_envs import *
LV=(-.5,-.25,.25,.5);NS=(1,2,3,5,10,20,50,100,200);SIG=.05
class Sys:
    def __init__(S,name,n,r):
        e=S.e=MJ(name,1);e.m0.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT);S.Q,S.V,S.U=e.sample(r,n);S.k=len(e.params);S.z=S.terms(np.ones(S.k));S.f0=S.acc(S.z);S.sc=S.f0.std(0)+1e-6;S.M0=S.z[0]
    def terms(S,p):
        m=S.e.model(p);d=mujoco.MjData(m);n,v=len(S.Q),m.nv;M=np.empty((n,v,v));h=np.empty((n,v));g=np.empty((n,v));B=np.zeros((v,v))
        for i in range(n):d.qpos[:]=S.Q[i];d.qvel[:]=S.V[i];d.ctrl[:]=S.U[i];mujoco.mj_forward(m,d);mujoco.mj_fullM(m,B,d.qM) if hasattr(d,'qM') else fullM(m,d,B);M[i]=B;h[i]=d.qfrc_bias-d.qfrc_passive;g[i]=d.qfrc_actuator
        return M,h,g
    def acc(S,t):return np.linalg.solve(t[0],(t[2]-t[1])[...,None])[...,0]
def fullM(m,d,B):
    I=np.eye(m.nv)
    for j in range(m.nv):
        r=np.zeros(m.nv);mujoco.mj_mulM(m,d,r,I[j]);B[:,j]=r
def ls(A,y):return np.linalg.lstsq(A,y,rcond=1e-7)[0]
def ridge(A,y,v,s2):return np.linalg.solve(A.T@A+np.eye(A.shape[1])*s2/v,A.T@y)
def run(name,seed=0,n=1000,nt=12,extra=48,curves=False):
    r=np.random.default_rng(seed);S=Sys(name,n,r);k=S.k;one=np.ones(k);sc=S.sc;f0=S.f0;tr=np.arange(0,n,2);te=np.arange(1,n,2)
    P=[one+v*np.eye(k)[j] for j in range(k) for v in LV];fac=[j for j in range(k) for _ in LV];L=[S.terms(p) for p in P]
    keep=np.abs((f0-f0.mean(0))/sc).max(1)<6;D=np.array([(S.acc(t)-f0)/sc for t in L]);c=((f0-f0.mean(0))/sc)[keep];K=c.T@c;MM=[np.linalg.solve(K+1e-3*np.diag(np.diag(K))+1e-6*np.eye(len(K)),c.T@(d[keep]-d[keep].mean(0))) for d in D]
    W0=np.linalg.inv(S.M0)/sc[None,:,None]   # converts generalized force to normalised acceleration units
    rn=np.random.default_rng(seed+9);Px=[one+rn.choice(LV,k)*(rn.random(k)<.6) for _ in range(extra)];Lx=[S.terms(p) for p in Px];Dx=np.array([(S.acc(t)-f0)/sc for t in Lx])
    def rcol(T,idx,a):  # force-coordinate columns at observed acceleration a
        return np.array([np.einsum('nij,nj->ni',W0[idx],np.einsum('nij,nj->ni',t[0][idx]-S.z[0][idx],a)+t[1][idx]-S.z[1][idx]-t[2][idx]+S.z[2][idx]) for t in T])
    def rpred(T,co,idx):
        z=[S.z[q][idx]+sum(w*(t[q][idx]-S.z[q][idx]) for w,t in zip(co,T)) for q in(0,1,2)];return S.acc(z)
    def rfit(T,idx,a,v=None,s2=None):
        A=rcol(T,idx,a).reshape(len(T),-1).T;y=-np.einsum('nij,nj->ni',W0[idx],np.einsum('nij,nj->ni',S.z[0][idx],a)+S.z[1][idx]-S.z[2][idx]).ravel();return ls(A,y) if v is None else ridge(A,y,v,s2)
    rows=[];B=[]
    for s in(2,3,4):
        if s>k:continue
        for t in range(nt):
            js=r.choice(k,s,replace=False);ids=[int(r.choice([i for i in range(len(P)) if fac[i]==j])) for j in js];p=one.copy()
            for j,i in zip(js,ids):p[j]=P[i][j]
            fS=S.acc(S.terms(p));y=(fS-f0)/sc;I=y-D[ids].sum(0);ok=lambda q:q[np.abs(y[q]).max(1)<12];a,b=ok(tr),ok(te);nI=np.sqrt((I[b]**2).mean());nT=np.sqrt((y[b]**2).mean());rm=lambda x:np.sqrt((x**2).mean())/nI
            T=np.array([D[j]@MM[i] for i in ids for j in ids if i!=j]);h=np.full(len(T),.5);flat=lambda X,q:X[:,q].reshape(len(X),-1).T;tt_=lambda w,X:np.tensordot(w,X[:,b],1)
            row=dict(env=name,seed=seed,S=s,task=t,absI=nI,share=nI/nT,esc=rm(I[b]-tt_(ls(flat(D,a),I[a].ravel()),D)),law=rm(I[b]-tt_(ls(flat(T,a),I[a].ravel()),T)),half=rm(I[b]-tt_(h,T)))
            co=rfit(L,a,fS[a]);row['esc_force']=rm(y[b]-(rpred(L,co,b)-f0[b])/sc)
            for n_ in NS:
                q=r.choice(a,n_,replace=False);e=SIG*r.normal(size=I[q].shape);Y=(I[q]+e).ravel();s2=SIG**2
                row[f'add_{n_}']=rm(I[b]-tt_(ridge(flat(D,q),Y,.01,s2),D));w=ridge(flat(D,q),Y-flat(T,q)@h,.01,s2);row[f'half_{n_}']=rm(I[b]-tt_(h,T)-tt_(w,D));w=h+ridge(flat(T,q),Y-flat(T,q)@h,.16,s2);row[f'law_{n_}']=rm(I[b]-tt_(w,T))
                w0=np.zeros(len(L));w0[ids]=1;co=w0;obs=(fS[q]-f0[q])/sc+e
                try:
                    for _ in range(3):   # Gauss-Newton on the forward prediction; regressors use the predicted acceleration (avoids errors-in-variables)
                        ah=rpred(L,co,q);Mc=S.z[0][q]+sum(w*(t_[0][q]-S.z[0][q]) for w,t_ in zip(co,L));J=np.array([-np.linalg.solve(Mc,(np.einsum('nij,nj->ni',t_[0][q]-S.z[0][q],ah)+t_[1][q]-S.z[1][q]-t_[2][q]+S.z[2][q])[...,None])[...,0]/sc for t_ in L]).reshape(len(L),-1).T
                        co=w0+ridge(J,(obs-(ah-f0[q])/sc).ravel()+J@(co-w0),.01,s2)
                    row[f'force_{n_}']=rm(np.clip(y[b]-(rpred(L,co,b)-f0[b])/sc,-50,50))
                except np.linalg.LinAlgError:row[f'force_{n_}']=np.nan
            try:row['force_0']=rm(np.clip(y[b]-(rpred(L,w0,b)-f0[b])/sc,-50,50))
            except np.linalg.LinAlgError:row['force_0']=np.nan
            rows.append(row)
            if s>=3 and t<6:
                for m in(0,1,2,4,8,16,32,48):
                    X=np.concatenate([D,Dx[:m]]);LL=L+Lx[:m];co=rfit(LL,a,fS[a]);B.append((name,s,t,m,nI,nI*rm(I[b]-tt_(ls(flat(X,a),I[a].ravel()),X)),nI*rm(y[b]-(rpred(LL,co,b)-f0[b])/sc)))
    return rows,B
if __name__=='__main__':
    import time;R=[];BB=[]
    NOG='--nograv' in sys.argv;args=[x for x in sys.argv[1:] if x[0]!='-'];suf='_nograv' if NOG else ''
    if NOG:
        for q in list(SPEC):SPEC[q]=SPEC[q][:3]+([a for a in SPEC[q][3] if a!='gravity'],)
    for nm in(args or ['Quad3D','Swimmer','ArmPayload','InvertedDoublePendulum','Reacher','HalfCheetah','Hopper','Walker2d','Ant']):
        t0=time.time();a,b=run(nm);R+=a;BB+=b;z=[x for x in a if x['S']>=3];I=np.array([x['absI'] for x in z]);ag=lambda q:np.sqrt(np.nansum((np.array([x[q] for x in z])*I)**2)/(I**2).sum())
        print('%-23s share %.2f | esc %.3f law %.3f half %.3f | force esc %.4f f0 %.2f | n=20 add %.3f half %.3f law %.3f force %.3f | n=5 add %.3f half %.3f law %.3f force %.3f  %.0fs'%((nm,ag('share') if 0 else np.mean([x['share'] for x in z]))+tuple(ag(q) for q in('esc','law','half','esc_force','force_0','add_20','half_20','law_20','force_20','add_5','half_5','law_5','force_5'))+(time.time()-t0,)),flush=True)
        g={m:np.sqrt(np.mean([[x[5]**2,x[6]**2] for x in b if x[3]==m],0)/np.mean([x[4]**2 for x in b if x[3]==m])) for m in(0,1,2,4,8,16,32,48)};print('     extra envs acc  ',' '.join('%.3f'%g[m][0] for m in g));print('     extra envs force',' '.join('%.4f'%g[m][1] for m in g),flush=True)
        w=csv.DictWriter(open('results_cpu/analysis_tasks'+suf+'.csv','w'),list(R[0]));w.writeheader();w.writerows(R);csv.writer(open('results_cpu/analysis_extra'+suf+'.csv','w')).writerows([('env','S','task','extra','absI','acc','force')]+BB)
