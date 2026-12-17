"""Systems outside MuJoCo, vectorised. Interface: f(Q,V,U,lam) -> derivative (n,d); sample(r,n) -> q,v,u; feats(Q,V). q = part of the state the operator A_j may depend on."""
import numpy as np
S_,C_=np.sin,np.cos;sol=lambda M,h:np.linalg.solve(M,h[...,None])[...,0]
class Ext:
    free=True
    def __init__(S,name):S.name=name;S.params,S.nq,S.nv,S.nu,S.ang,S.info=SP[name];
    def feats(S,Q,V):return np.concatenate([S_(Q),C_(Q),V] if S.ang else [Q,V],-1)
    def f(S,Q,V,U,lam):return FN[S.name](Q,V,U,1+np.asarray(lam,float))
    def sample(S,r,n):return SA[S.name](r,n)
def cartpole(q,v,u,p):   # full-angle cart-pole, uniform pole, half length .5
    mc,mp,g,c=1.*p[0],.4*p[1],10*p[2],p[3];l=.5;s,k=S_(q[:,1]),C_(q[:,1]);M=np.empty((len(q),2,2));M[:,0,0]=mc+mp;M[:,0,1]=M[:,1,0]=mp*l*k;M[:,1,1]=4/3*mp*l*l;return sol(M,np.stack([g*u[:,0]+mp*l*v[:,1]**2*s-.3*c*v[:,0],mp*9.81*l*s-.05*c*v[:,1]],1))
def acrobot(q,v,u,p):   # Gym Acrobot (book) with joint damping
    m1,m2,g,c=p[0],p[1],3*p[2],.2*p[3];l1,c1,c2=1.,.5,.5;I1,I2=m1*.3,m2*.3;t1,t2=q.T;w1,w2=v.T;M=np.empty((len(q),2,2));M[:,0,0]=m1*c1**2+m2*(l1**2+c2**2+2*l1*c2*C_(t2))+I1+I2;M[:,0,1]=M[:,1,0]=m2*(c2**2+l1*c2*C_(t2))+I2;M[:,1,1]=m2*c2**2+I2;p2=m2*c2*9.8*S_(t1+t2);h1=-m2*l1*c2*S_(t2)*(w2**2+2*w1*w2)+(m1*c1+m2*l1)*9.8*S_(t1)+p2;h2=m2*l1*c2*w1**2*S_(t2)+p2;return sol(M,np.stack([-h1-c*w1,g*u[:,0]-h2-c*w2],1))
def vehicle(q,v,u,p):   # lateral bicycle model, linear tyres; q = forward speed
    m,I,cf,cr=1500*p[0],2500*p[1],8e4*p[2],9e4*p[3];a,b=1.2,1.5;vx=q[:,0];vy,r=v.T;Ff=cf*(u[:,0]-(vy+a*r)/vx);Fr=-cr*(vy-b*r)/vx;return np.stack([(Ff+Fr)/m-vx*r,(a*Ff-b*Fr)/I],1)
B4=np.array([[0,1.2,.5,.8],[1.2,0,1.,.3],[.5,1.,0,.9],[.8,.3,.9,0]])
def grid(q,v,u,p):   # swing equation, 4 generators
    M=np.array([.4,.6,.5,.3])*np.array([p[0],p[0],p[1],p[1]]);dl=q[:,:,None]-q[:,None,:];return (u-.3*p[2]*v-p[3]*(B4*S_(dl)).sum(2))/M
def enzyme(q,v,u,p):   # chain of 3 Michaelis-Menten reactions, competitive inhibitor q[3]
    V=np.array([1.5*p[0],1.2*p[1],1.*p[1]]);K=np.array([.5,.8,.4])*p[2];R=V*q[:,:3]/(K+np.array([.6,.3,.5])*p[3]*q[:,3:4]+q[:,:3]);return u-R+np.concatenate([0*R[:,:1],R[:,:2]],1)
def circuit(q,v,u,p):   # 3 inductively coupled loops; q = capacitor charge
    L=np.diag([1.*p[0],.8*p[1],.6*p[1]])+p[2]*np.array([[0,.2,.1],[.2,0,.14],[.1,.14,0]])*.9;return sol(np.repeat(L[None],len(q),0),u-.4*p[3]*v-1.5*q)
J0,J1=np.diag([.9,1.1,.7]),np.array([[.5,.15,.05],[.15,.4,-.1],[.05,-.1,.6]])
def satellite(q,v,u,p):   # rigid body with attached payload
    J=p[0]*J0+p[1]*J1;return sol(np.repeat(J[None],len(v),0),p[2]*u-.15*p[3]*v*np.abs(v)-np.cross(v,v@J.T))
FN=dict(CartPole=cartpole,Acrobot=acrobot,Vehicle=vehicle,PowerGrid=grid,Enzyme=enzyme,Circuit=circuit,Satellite=satellite);un=lambda r,n,d,s=1.:r.uniform(-s,s,(n,d))
SP=dict(CartPole=(['root_mass','limb_mass','gear','damping'],2,2,1,True,'classic control'),Acrobot=(['root_mass','limb_mass','gear','damping'],2,2,1,True,'classic control'),Vehicle=(['mass','inertia','tyre_front','tyre_rear'],1,2,1,False,'automotive'),PowerGrid=(['inertia_A','inertia_B','damping','line'],4,4,4,True,'power systems'),Enzyme=(['vmax_1','vmax_23','km','inhibition'],4,3,3,False,'biochemistry'),Circuit=(['L_1','L_23','mutual','resistance'],3,3,3,False,'electronics'),Satellite=(['body','payload','gear','drag'],1,3,3,True,'aerospace'))
SA=dict(CartPole=lambda r,n:(un(r,n,2,np.pi),2*r.normal(size=(n,2)),un(r,n,1)),Acrobot=lambda r,n:(un(r,n,2,np.pi),2*r.normal(size=(n,2)),un(r,n,1)),Vehicle=lambda r,n:(r.uniform(8,30,(n,1)),r.normal(size=(n,2))*[1.,.4],un(r,n,1,.2)),PowerGrid=lambda r,n:(un(r,n,4,1.2),r.normal(size=(n,4)),un(r,n,4)),Enzyme=lambda r,n:(r.uniform(.05,2.,(n,4)),np.zeros((n,3)),r.uniform(0,1,(n,3))),Circuit=lambda r,n:(r.normal(size=(n,3)),r.normal(size=(n,3)),un(r,n,3,2.)),Satellite=lambda r,n:(un(r,n,1,np.pi),1.2*r.normal(size=(n,3)),un(r,n,3,1.5)))
if __name__=='__main__':   # theoretical criterion: composition error with exact functions
    from lft_test import fit,comp,LV
    for nm in FN:
        e=Ext(nm);r=np.random.default_rng(0);k=len(e.params);num=den=ad=0.
        for g in range(40):
            q,v,u=e.sample(r,24);q=np.repeat(q[:1],24,0);f0=e.f(q,v,u,np.zeros(k));sc=f0.std(0)+1e-9;F=[np.array([e.f(q,v,u,l*np.eye(k)[j]) for l in LV])/sc for j in range(k)];P=[fit(f0/sc,x) for x in F]
            for t in range(8):js=r.choice(k,3,replace=False);i=r.integers(4,size=3);lam=np.zeros(k);lam[js]=LV[i];y=e.f(q,v,u,lam)/sc;num+=((comp(f0/sc,[P[j] for j in js],LV[i])-y)**2).sum();ad+=((f0/sc+sum(F[j][a]-f0/sc for j,a in zip(js,i))-y)**2).sum();den+=((y-f0/sc)**2).sum()
        print(f'{nm:10s} {e.info:16s} ours {np.sqrt(num/den):.1e} | adding accelerations {np.sqrt(ad/den):.3f}',flush=True)
