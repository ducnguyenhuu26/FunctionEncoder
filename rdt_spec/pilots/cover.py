# How much of the response space single changes reveal, as probing gets poorer. Exact instantaneous accelerations, minimum-norm operators, no learning.
import numpy as np,mujoco
from mujoco_envs import MJ
NEW=[-.6,-.4,.4,.75]
def parts(m,q,V,U):
    d=mujoco.MjData(m);M=np.zeros((m.nv,m.nv));F=[]
    for v,u in zip(V,U):
        d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=u;mujoco.mj_forward(m,d);F.append(d.qfrc_smooth.copy())
    mujoco.mj_fullM(m,d,M);return M,np.array(F)
if __name__=='__main__':
  for nm in('Quad3D_fixg','ArmPayload_fixg','Arm7'):
      e=MJ(nm,1);k,n=len(e.params),e.nv;r=np.random.default_rng(0);Q,V,U=[np.asarray(z) for z in e.sample(r,400)][:3];y=np.array(e.f(Q,V,U,np.ones(k)));S=y.std(0)+1e-6;print(nm)
      for mode in('none','levels','act'):
          for val in({'none':[0],'levels':[1,2],'act':[0,1,2]}[mode]):
              LV=[-.5,-.25,.25,.5] if mode!='levels' else [.5,-.5][:val];num=den=sh=0;rk=[]
              for i in range(12):
                  q=Q[i];W=24;vv=V[r.integers(400,size=W)];uu=U[r.integers(400,size=W)].copy()
                  if mode=='act':uu[:,val:]=0;vv=np.repeat(vv[:1],W,0)      # one velocity, only `val` actuators move
                  f=lambda l,a=vv,b=uu:(lambda M,F:np.linalg.solve(M,F.T).T/S)(*parts(e.model(1+np.asarray(l)),q,a,b));f0=f(np.zeros(k));I=np.eye(k);A=[];b=[]
                  for j in range(k):
                      Fs=[f(t*I[j]) for t in LV];Df=[(x-f0)/t for x,t in zip(Fs,LV)]
                      X=np.concatenate([Fs[a]-Fs[0] for a in range(1,len(LV))]) if len(LV)>1 else np.zeros((1,n));Yy=np.concatenate([Df[0]-Df[a] for a in range(1,len(LV))]) if len(LV)>1 else np.zeros((1,n))
                      Aj=(np.linalg.pinv(X,rcond=1e-7)@Yy).T if np.abs(X).max()>1e-9 else np.zeros((n,n));rk.append(np.linalg.matrix_rank(X,tol=1e-7*max(1,np.abs(X).max())));A.append(Aj);b.append(Df[0]+Fs[0]@Aj.T)
                  for _ in range(16):
                      l=np.zeros(k);js=r.choice(k,3,replace=False);l[js]=r.choice(NEW,3);t=f(l);z=np.linalg.solve(np.eye(n)+np.tensordot(l,np.array(A),1),(f0+np.tensordot(l,np.array(b),1)).T).T;num+=((z-t)**2).sum();den+=((t-f0)**2).sum()
              print(f'   {mode} {val}: rank of contrasts per factor {np.round(np.reshape(rk,(-1,k)).mean(0),1)}  relative error {np.sqrt(num/den):.2e}',flush=True)
