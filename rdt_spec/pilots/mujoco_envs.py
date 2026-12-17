"""MuJoCo dynamics as f_S(x): mean generalized acceleration over one env step, (v' - v)/dt. Model edits are aspect-wise multipliers."""
import numpy as np,mujoco,gymnasium,os,copy
XML=os.path.join(os.path.dirname(gymnasium.__file__),'envs/mujoco/assets');HERE=os.path.join(os.path.dirname(os.path.abspath(__file__)),'assets')
# name -> (xml, frame_skip, torso/root body, aspects)
SPEC={'InvertedDoublePendulum':('inverted_double_pendulum.xml',5,'cart',['root_mass','limb_mass','gear','damping','gravity']),
 'ArmPayload':('arm4.xml',4,'payload',['root_mass','limb_mass','gear','damping','gravity']),
 'Quad3D':('quad3d.xml',4,'hull',['mass_only','inertia_only','gear','gravity','density']),
 'Reacher':('reacher.xml',2,None,['limb_mass','gear','damping','armature']),
 'Swimmer':('swimmer.xml',4,'torso',['root_mass','limb_mass','gear','viscosity']),
 'Hopper':('hopper.xml',4,'torso',['root_mass','limb_mass','gear','damping','gravity','friction']),
 'Walker2d':('walker2d_v5.xml',4,'torso',['root_mass','limb_mass','gear','damping','gravity','friction']),
 'HalfCheetah':('half_cheetah.xml',5,'torso',['root_mass','limb_mass','gear','damping','gravity','friction']),
 'Ant':('ant.xml',5,'torso',['root_mass','limb_mass','gear','damping','gravity','friction'])}
SPEC['Arm7']=('arm7.xml',4,'payload',['root_mass','limb_mass','gear','damping','armature']);SPEC['AUV']=('auv.xml',4,'hull',['mass_only','inertia_only','gear','density','viscosity'])
for _n in('Quad3D','ArmPayload'):SPEC[_n+'_fixg']=SPEC[_n][:3]+([a for a in SPEC[_n][3] if a!='gravity'],)   # gravity held fixed: the theory applies
# Gymnasium models with contacts and joint limits switched off and gravity fixed; pendulum states cover all angles
SPEC['Reacher_free']=('reacher_free.xml',2,None,['limb_mass','gear','damping','armature']);SPEC['IDP_free']=('inverted_double_pendulum.xml',5,'cart',['root_mass','limb_mass','gear','damping'])
class MJ:
    def __init__(S,name,fs=None):
        x,S.fs,S.root,S.params=SPEC[name];S.fs=fs or S.fs;S.name=name.split('_')[0];S.m0=mujoco.MjModel.from_xml_path(os.path.join(HERE if os.path.exists(os.path.join(HERE,x)) else XML,x));S.free=name.endswith('_free');S.m0.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT) if S.free else 0;S.nq,S.nv,S.nu=S.m0.nq,S.m0.nv,S.m0.nu;S.dt=S.m0.opt.timestep*S.fs;S.cr=S.m0.actuator_ctrlrange.copy();S.data=mujoco.MjData(S.m0);S.cache={}
    def model(S,p):
        key=tuple(np.round(p,6))
        if key in S.cache:return S.cache[key]
        m=copy.deepcopy(S.m0);r=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,S.root) if S.root else -1
        for a,v in zip(S.params,p):
            if a=='root_mass':m.body_mass[r]*=v;m.body_inertia[r]*=v
            elif a=='mass_only':m.body_mass[r]*=v
            elif a=='inertia_only':m.body_inertia[r]*=v
            elif a=='density':m.opt.density*=v
            elif a=='limb_mass':
                q=np.array([i for i in range(1,m.nbody) if i!=r]);m.body_mass[q]*=v;m.body_inertia[q]*=v
            elif a=='gear':m.actuator_gear[:]*=v
            elif a=='damping':m.dof_damping[:]*=v
            elif a=='armature':m.dof_armature[:]*=v
            elif a=='gravity':m.opt.gravity[:]*=v
            elif a=='friction':m.geom_friction[:]*=v
            elif a=='viscosity':m.opt.viscosity*=v
        mujoco.mj_setConst(m,mujoco.MjData(m));S.cache[key]=m;return m
    def f(S,Q,V,U,p,contact=False):
        m=S.model(p);d=mujoco.MjData(m);O=np.empty((len(Q),S.nv));C=np.zeros(len(Q),bool)
        for i in range(len(Q)):
            d.qpos[:]=Q[i];d.qvel[:]=V[i];d.ctrl[:]=U[i];d.qacc_warmstart[:]=0;d.time=0
            for _ in range(S.fs):mujoco.mj_step(m,d);C[i]|=d.nefc>0   # any active constraint: contact OR joint limit OR dry friction
            O[i]=(d.qvel-V[i])/S.dt
        return (O,C) if contact else O
    def sample(S,r,n,T=40):
        if S.name in('Quad3D','ArmPayload','Arm7','AUV'):T=10
        """states along random-action rollouts of the reference, reset often, with velocity/pose jitter"""
        if S.free:T=10
        m=S.m0;d=mujoco.MjData(m);Q=[];V=[];U=[]
        while len(Q)<n:
            mujoco.mj_resetData(m,d);lim=.1 if S.name!='Reacher' else 1.5;
            if S.name in('Quad3D','AUV'):
                q=r.normal(size=4)*[1,.35,.35,.5]+[1,0,0,0];d.qpos[3:7]=q/np.linalg.norm(q);d.qvel[:]=r.normal(size=6)*[2,2,2,1.5,1.5,1.]
            elif S.name in('ArmPayload','Arm7') or S.free:d.qpos[:]=r.uniform(-np.pi,np.pi,m.nq);d.qvel[:]=r.normal(size=m.nv)*1.5
            else:d.qpos[-min(S.nu,m.nq):]+=r.uniform(-lim,lim,min(S.nu,m.nq));d.qvel[:]+=.5*r.normal(size=m.nv)
            u=r.uniform(S.cr[:,0],S.cr[:,1]);k=r.integers(3,9)
            for t in range(T):
                if t%k==0:u=r.uniform(S.cr[:,0],S.cr[:,1])
                if r.random()<.5:Q.append(d.qpos.copy());V.append(d.qvel.copy());U.append(u.copy())
                d.ctrl[:]=u
                for _ in range(S.fs):mujoco.mj_step(m,d)
                if not np.isfinite(d.qacc).all() or np.abs(d.qvel).max()>60:break
        return np.array(Q[:n]),np.array(V[:n]),np.array(U[:n])
