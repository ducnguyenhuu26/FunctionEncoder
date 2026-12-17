import numpy as np,mujoco
from mujoco_envs import MJ
LV=[-.5,-.25,.25,.5];NEW=[-.6,-.4,.4,.75]
def meff(m,q):
    d=mujoco.MjData(m);d.qpos[:]=q;mujoco.mj_forward(m,d);M=np.zeros((m.nv,m.nv));mujoco.mj_fullM(m,d,M) if mujoco.__version__>='4' else mujoco.mj_fullM(m,M,d.qM);return M+m.opt.timestep*np.diag(m.dof_damping)
print('%-16s %9s %12s %12s | RMSE on combos at new levels, floor on true blocks, b_j refit on singles'%('system','kappa(D)','min eig D0','max eig D0'))
for nm in('Quad3D_fixg','ArmPayload_fixg','AUV','Arm7','Swimmer'):
    e=MJ(nm,1);k=len(e.params);r=np.random.default_rng(0);Q,V,U=[np.asarray(z) for z in e.sample(r,1500)][:3];f=lambda l,q=Q,v=V,u=U:e.f(q,v,u,1+np.asarray(l));y0=f(np.zeros(k));S=y0.std(0)+1e-6;I=np.eye(k);n=60;c=[];mn=[];mx=[];err={.0:[],.001:[],.01:[],.03:[]};tasks=[]
    for _ in range(40):
        l=np.zeros(k);js=r.choice(k,min(r.integers(3,5),k),replace=False);l[js]=r.choice(NEW,len(js));tasks.append(l)
    q,v,u=Q[:n],V[:n],U[:n];F0=f(0*I[0],q,v,u)/S;F={(j,t):f(t*I[j],q,v,u)/S for j in range(k) for t in LV};Yt=[f(l,q,v,u)/S for l in tasks]
    for i in range(n):
        M0=meff(e.m0,q[i]);D=S[:,None]*M0*S;Dj=np.array([S[:,None]*(meff(e.model(1+I[j]),q[i])-M0)*S for j in range(k)]);sc=np.trace(D)/len(S);D/=sc;Dj/=sc;D0=D-Dj.sum(0);w=np.linalg.eigvalsh(D0);c.append(np.linalg.cond(D));mn.append(w[0]);mx.append(w[-1])
        for fl in err:
            DD=D+fl*np.eye(len(S));A=np.linalg.solve(DD,Dj);b=[]
            for j in range(k):   # least-squares numerator for fixed blocks: f_t=(I+tA)^-1(f0+t b)
                X=np.concatenate([t*np.linalg.inv(np.eye(len(S))+t*A[j]) for t in LV]);z=np.concatenate([F[j,t][i]-np.linalg.solve(np.eye(len(S))+t*A[j],F0[i]) for t in LV]);b.append(np.linalg.lstsq(X,z,rcond=None)[0])
            err[fl]+=[((np.linalg.solve(np.eye(len(S))+np.tensordot(l,A,1),F0[i]+l@np.array(b))-Yt[a][i])**2).mean() for a,l in enumerate(tasks)]
    print('%-16s %9.1f %12.1e %12.1e | '%(nm,np.median(c),np.median(mn),np.median(mx))+'  '.join(f'floor {a}: {np.sqrt(np.mean(b)):.4f}' for a,b in err.items()),e.params,'frac D0<0.01 slack %.2f'%np.mean(np.array(mn)<.01),flush=True)
