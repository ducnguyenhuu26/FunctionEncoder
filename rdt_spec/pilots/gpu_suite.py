"""Reusable dynamics transformations: all experiments of one environment, vectorised.
* all seeds are trained at once as one batched network (leading dimension E = number of seeds)
* task inference: hundreds of Gauss-Newton problems solved together on the GPU
* torque tracking: all episodes advance in lock-step; MuJoCo runs in multi-threaded C (mujoco.rollout)
methods: psd  OURS (main): A_j = D^-1 D_j, D_j PSD       lft  ablation: free A_j      add  same network with A=0 (+ quadratic level terms)
         ctx  context network f(x,lam)                rte  bilinear relational operator (our re-implementation, gets the TRUE anchor output)
         lftx ablation: A may depend on velocity too  span free linear combination of learned contrasts (function-encoder style, n-shot only)"""
import csv,argparse,time,os,numpy as np,torch,torch.nn as nn,torch.nn.functional as Fn,mujoco
from mujoco import rollout
from mujoco_envs import MJ
ap=argparse.ArgumentParser();A_=ap.add_argument
A_('--env',required=True);A_('--seeds',type=int,nargs='+',default=[0,1,2,3,4]);A_('--steps',type=int,default=16000);A_('--N',type=int,default=16000);A_('--width',type=int,default=256);A_('--batch',type=int,default=2048);A_('--mu',type=float,default=1e-3);A_('--tasks',type=int,default=30);A_('--track',type=int,default=12);A_('--track_len',type=int,default=400);A_('--threads',type=int,default=2);A_('--methods',nargs='+',default=['lft','add','ctx','rte','lftx']);A_('--out',default='results');o=ap.parse_args()
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(1);os.makedirs(o.out,exist_ok=True);LV=np.array(eval(os.environ.get('LVS','[-.5,-.25,.25,.5]')));NEW=np.array([-.6,-.4,.4,.75]);SIG=.05;KS=(3,5,10,20)
import ext_envs
EX=o.env in ext_envs.FN
e=ext_envs.Ext(o.env) if EX else MJ(o.env,1);k,d,m=len(e.params),e.nv or e.nu,e.nu;nq=e.nq;base=o.env.split('_')[0];E=len(o.seeds);T=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float32,device=dev)
g_=e.params.index('gravity') if 'gravity' in e.params else -1;pool=None if EX else [mujoco.MjData(e.m0) for _ in range(o.threads)];DT=None if EX else e.m0.opt.timestep
# ---------- physics (multi-threaded C) ----------
def roll(models,Q,V,U,n=1):
    """U: (batch,n,m). returns states after every step: q (batch,n,nq), v (batch,n,nv)"""
    s0=np.zeros((len(Q),1+nq+d));s0[:,1:1+nq]=Q;s0[:,1+nq:]=V;s,_=rollout.rollout(models,pool,s0,U.reshape(len(Q),n,m).astype(float));return s[...,1:1+nq],s[...,1+nq:1+nq+d]
def f(Q,V,U,lam):return (roll(e.model(1+np.asarray(lam)),Q,V,U[:,None])[1][:,0]-V)/DT
def sample(r,n):
    """states visited by short random-control rollouts of the reference system"""
    H=10 if base in('Quad3D','AUV','ArmPayload','Arm7') or e.free else 40;B=int(np.ceil(n*2/H))+8;Q=np.repeat(e.m0.qpos0[None],B,0);V=np.zeros((B,d))
    if base in('Quad3D','AUV'):q=r.normal(size=(B,4))*[1,.35,.35,.5]+[1,0,0,0];Q[:,3:7]=q/np.linalg.norm(q,axis=1,keepdims=True);V=r.normal(size=(B,6))*[2,2,2,1.5,1.5,1.]
    elif base in('ArmPayload','Arm7') or e.free:Q=r.uniform(-np.pi,np.pi,(B,nq));V=r.normal(size=(B,d))*1.5
    else:c=min(m,nq);Q[:,-c:]+=r.uniform(-.1,.1,(B,c));V=.5*r.normal(size=(B,d))
    hold=r.integers(3,9,B);seg=np.arange(H)[None]//hold[:,None];U=r.uniform(e.cr[:,0],e.cr[:,1],(B,H,m));U=np.take_along_axis(U,seg[...,None],1);q,v=roll(e.m0,Q,V,U,H)
    q=np.concatenate([Q[:,None],q[:,:-1]],1).reshape(-1,nq);v=np.concatenate([V[:,None],v[:,:-1]],1).reshape(-1,d);U=U.reshape(-1,m);ok=np.flatnonzero(np.isfinite(q).all(1)&np.isfinite(v).all(1)&(np.abs(v).max(1)<60));i=r.permutation(ok)[:n]
    while len(i)<n:i=np.concatenate([i,r.choice(ok,n-len(i))])
    return q[i],v[i],U[i]
def feats(Q,V):
    out=[]
    for j in range(e.m0.njnt):
        t,a=e.m0.jnt_type[j],e.m0.jnt_qposadr[j]
        if t==0:w,x,y,z=np.moveaxis(Q[...,a+3:a+7],-1,0);out+=[Q[...,a+2],1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]
        elif t==3:out+=[np.sin(Q[...,a]),np.cos(Q[...,a])]
        elif t==2:out+=[Q[...,a]]
    return np.concatenate([np.stack(out,-1),V],-1)
if EX:sample,feats,f=e.sample,e.feats,e.f
# ---------- data: every array has leading dimension E (seed) ----------
t0=time.time();tasks=np.array([np.zeros(k)]+[l*np.eye(k)[j] for j in range(k) for l in LV]);nt=len(tasks);D=[[] for _ in range(3)]+[[]];PP=[];lam_rows=np.concatenate([np.repeat(tasks[:1],o.N,0)]+[np.repeat(t[None],o.N,0) for t in tasks])
for s in o.seeds:
    r=np.random.default_rng(s);q,v,u=sample(r,o.N*(nt+1));y=np.concatenate([f(q[i*o.N:(i+1)*o.N],v[i*o.N:(i+1)*o.N],u[i*o.N:(i+1)*o.N],t) for i,t in enumerate(np.concatenate([tasks[:1],tasks]))])
    for z,w in zip(D,(q,v,u,y)):z.append(w)
    if 0:q,v,u=sample(r,o.N);PP.append((q,v,u,np.stack([f(q,v,u,t) for t in tasks])))
MIX=int(os.environ.get('MIX','0'))
if MIX:   # 4N additional labelled transitions spread over MIX random multi-edit tasks at training levels
    rm=np.random.default_rng(77);mt=[]
    for _ in range(MIX):l=np.zeros(k);c=rm.integers(2,k+1);l[rm.choice(k,c,replace=False)]=rm.choice([-.5,-.25,.25,.5],c);mt.append(l)
    n1=4*o.N//MIX
    for a_,s_ in enumerate(o.seeds):
        q,v,u=sample(np.random.default_rng(500+s_),4*o.N);y=np.concatenate([f(q[i*n1:(i+1)*n1],v[i*n1:(i+1)*n1],u[i*n1:(i+1)*n1],l) for i,l in enumerate(mt)])
        for z,w in zip(D,(q,v,u,y)):z[a_]=np.concatenate([z[a_],w])
    lam_rows=np.concatenate([lam_rows]+[np.repeat(l[None],n1,0) for l in mt])
Q,V,U,Y=map(np.stack,D);sc=Y[:,:o.N].std(1,keepdims=True)+1e-6;ym=Y[:,:o.N].mean(1,keepdims=True)/sc;X=feats(Q,V);XQ=feats(Q,V*0);mx,sx=X.mean(1,keepdims=True),X.std(1,keepdims=True)+1e-3;mq,sq=XQ.mean(1,keepdims=True),XQ.std(1,keepdims=True)+1e-3
fx=lambda q,v:T((feats(q,v)-mx)/sx);fq=lambda q:T((feats(q,np.zeros(q.shape[:-1]+(e.nv,)))-mq)/sq);Xt,Qt,Ut,Lt=T((X-mx)/sx),T((XQ-mq)/sq),T(U),T(lam_rows);gen=torch.Generator(device=dev).manual_seed(int(o.seeds[0])+123);Yt=T(Y/sc);Yt=Yt+SIG*torch.randn(Yt.shape,device=dev,generator=gen);nx=X.shape[-1];NT=X.shape[1]
if PP:PX=fx(np.stack([p[0] for p in PP]),np.stack([p[1] for p in PP]));PU=T(np.stack([p[2] for p in PP]));PY=T(np.stack([p[3] for p in PP])/sc[:,None]);PL=T(tasks)
del D,X,XQ,Q,V,U,Y,PP;print(o.env,'seeds',o.seeds,'device',dev,'data %.0fs'%(time.time()-t0),flush=True)
# ---------- batched networks ----------
class Lin(nn.Module):
    def __init__(S,i,n,scale=1.):super().__init__();c=1/i**.5;S.W=nn.Parameter(torch.empty(E,i,n).uniform_(-c,c)*scale);S.b=nn.Parameter(torch.empty(E,1,n).uniform_(-c,c)*(scale if scale<1 else 1.))
    def forward(S,x):return torch.baddbmm(S.b,x,S.W)
def ml(i,h,w,n,scale=1.):return nn.Sequential(Lin(i,w),nn.SiLU(),*[z for _ in range(h) for z in(Lin(w,w),nn.SiLU())],Lin(w,n,scale))
class LFT(nn.Module):
    """parts(): everything that does not depend on lam (computed once).  apply(): prediction for any lam (E,N,k)"""
    def __init__(S,noA=False,vel=False):super().__init__();S.noA,S.vel=noA,vel;S.nb=1+(2 if noA else 1)*k;S.B=ml(nx,2,o.width,S.nb*d*(1+m),.1);S.A=None if noA else ml(nx,1,64,k*d*d,.01)
    def parts(S,x,xq,u):
        B=S.B(x).view(E,-1,S.nb,d,1+m);h=B[...,0]+torch.einsum('enjdm,enm->enjd',B[...,1:],u);return (h,None if S.noA else (None if isinstance(S,(Sym,Psd)) else S.A(x if S.vel else xq).view(E,-1,k,d,d)))
    def apply(S,p,lam):
        h,A=p
        if S.noA:return h[:,:,0]+torch.einsum('enj,enjd->end',torch.cat([lam,lam**2],-1),h[:,:,1:])
        return torch.linalg.solve(torch.eye(d,device=lam.device)+torch.einsum('enj,enjab->enab',lam,A),(h[:,:,0]+torch.einsum('enj,enjd->end',lam,h[:,:,1:])).unsqueeze(-1)).squeeze(-1)
    def reg(S,p):return 0. if S.noA else (p[1]**2).mean((1,2,3,4)).sum()
    def ops(S,p):return p[1]
class Sym(LFT):
    """A_j(q) = G(q) S_j(q), one shared positive-definite G and symmetric S_j (mechanical reciprocity); G and S_j are learned"""
    def __init__(S):super().__init__();S.A=ml(nx,1,64,(k+1)*d*d,.01)
    def parts(S,x,xq,u):
        h,_=LFT.parts(S,x,xq,u);Z=S.A(xq).view(E,-1,k+1,d,d);L=torch.tril(Z[:,:,0])+torch.eye(d,device=x.device);s=Z[:,:,1:];return h,(L@L.mT).unsqueeze(2)@(s+s.mT)/2
class Psd(LFT):
    """Partition head:  (D_0 + sum_j (1+lam_j) D_j) f = D (f_0 + sum_j lam_j b_j),  D_i = L_i L_i^T, D = sum_i D_i.
    Same law with A_j = D^-1 D_j: all A_j self-adjoint in one shared metric, positive, summing to at most I, so the solve is stable for every lam_j > -1"""
    def __init__(S):super().__init__();S.A=ml(nx,1,64,(k+1)*d*d,.01)
    def parts(S,x,xq,u):
        h,_=LFT.parts(S,x,xq,u);I=torch.eye(d,device=x.device);w=torch.full((k+1,1,1),.3,device=x.device);w[0]=1.;L=S.A(xq).view(E,-1,k+1,d,d)+w*I;Di=L@L.mT;Di=torch.cat([Di[:,:,:1]+1e-3*I,Di[:,:,1:]],2);return h,Di
    def apply(S,p,lam):
        h,Di=p;D=Di.sum(2);r=h[:,:,0]+torch.einsum('enj,enjd->end',lam,h[:,:,1:]);return torch.linalg.solve(D+torch.einsum('enj,enjab->enab',lam,Di[:,:,1:]),D@r.unsqueeze(-1)).squeeze(-1)
    def reg(S,p):return (p[1][:,:,1:]**2).mean((1,2,3,4)).sum()
    def ops(S,p):return torch.linalg.solve(p[1].sum(2).unsqueeze(2),p[1][:,:,1:])
import rdt_core as RC
class V2(Psd):
    def parts(S,x,xq,u):h,_=LFT.parts(S,x,xq,u);return h,RC.partition(S.A(xq).view(E,-1,k+1,d,d),float(os.environ.get('FLOOR','.001')))
    def reg(S,p):return RC.penalty(p[1]).mean(1).sum()
class Ctx(nn.Module):
    def __init__(S):super().__init__();S.B=ml(nx+k,2,o.width,d*(1+m))
    def parts(S,x,xq,u):return x,u
    def apply(S,p,lam):x,u=p;B=S.B(torch.cat([x,2*lam],-1)).view(E,-1,d,1+m);return B[...,0]+torch.einsum('endm,enm->end',B[...,1:],u)
    def reg(S,p):return 0.
class CtxSpd(nn.Module):
    """mechanics-structured context baseline: f = H(q,lam)^-1 g(q,v,u,lam), H symmetric positive definite, g affine in u"""
    def __init__(S):super().__init__();S.g=ml(nx+k,2,o.width,d*(1+m));S.H=ml(nx+k,1,64,d*d,.01)
    def parts(S,x,xq,u):return x,xq,u
    def apply(S,p,lam):
        x,xq,u=p;h=S.g(torch.cat([x,2*lam],-1)).view(E,-1,d,1+m);h=h[...,0]+torch.einsum('endm,enm->end',h[...,1:],u);I=torch.eye(d,device=dev);L=S.H(torch.cat([xq,2*lam],-1)).view(E,-1,d,d)+I
        H=L@L.mT;H=H/(H.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None])+1e-3*I;return torch.linalg.solve(H,h.unsqueeze(-1)).squeeze(-1)
    def reg(S,p):return 0.
class Rte(nn.Module):
    R=32
    def __init__(S):super().__init__();S.u=ml(nx+m+d,2,o.width,d*S.R);S.v=ml(k,1,64,d*S.R)
    def parts(S,x,u,fa):return fa,S.u(torch.cat([x,u,fa],-1)).view(E,-1,d,S.R)
    def apply(S,p,phi):return p[0]+(p[1]*(S.v(2*phi)-S.v(0*phi)).view(E,-1,d,S.R)).sum(-1)/S.R**.5
def train(nm):
    torch.manual_seed(int(o.seeds[0])*97+11);net={'lft':LFT,'lftx':lambda:LFT(vel=True),'sym':Sym,'psd':Psd,'psd2':V2,'add':lambda:LFT(noA=True),'ctx':Ctx,'cspd':CtxSpd,'rte':Rte}[nm]().to(dev);P=list(net.parameters());op=torch.optim.AdamW(P,2e-3,weight_decay=1e-5,fused=dev.type=='cuda');sh=torch.optim.lr_scheduler.OneCycleLR(op,2e-3,o.steps,pct_start=.05);off=torch.arange(E,device=dev)[:,None];B=o.batch
    xx,qq,uu,yy=(z.reshape(E*NT,-1) for z in(Xt,Qt,Ut,Yt))
    for _ in range(o.steps):
        if nm=='rte':
            i=torch.randint(0,o.N,(E,B),device=dev);a=torch.randint(0,nt,(E,B),device=dev);t=torch.randint(0,nt,(E,B),device=dev);z=net.apply(net.parts(PX[off,i],PU[off,i],PY[off,a,i]),PL[t]-PL[a]);y=PY[off,t,i]+SIG*torch.randn(E,B,d,device=dev);rg=0.
        else:i=torch.randint(0,NT,(E,B),device=dev);j=(i+off*NT).view(-1);p=net.parts(xx[j].view(E,B,-1),qq[j].view(E,B,-1),uu[j].view(E,B,-1));z=net.apply(p,Lt[i]);y=yy[j].view(E,B,-1);rg=net.reg(p)
        l=2*Fn.huber_loss(z,y,delta=3.,reduction='none').mean((1,2)).sum()+o.mu*rg;op.zero_grad(set_to_none=True);l.backward()
        c=(1/(torch.stack([(q.grad**2).flatten(1).sum(1) for q in P]).sum(0).sqrt()+1e-6)).clamp(max=1.)   # gradient clipping, separately for every seed
        for q in P:q.grad.mul_(c.view(-1,1,1))
        op.step();sh.step()
    return net.eval()
# ---------- batched task inference ----------
@torch.no_grad()
def infer(net,parts,y,mask,lam0,n,it=12,s2=SIG**2+.02**2):
    """MAP of lam for J independent problems per seed. y (E,J,n,d), mask (E,J,n), lam0 (E,J,k); damped Gauss-Newton"""
    J=y.shape[1];M=mask[...,None].float();pr=lambda l:net.apply(parts,l[:,:,None].expand(E,J,n,k).reshape(E,J*n,k)).view(E,J,n,d);ob=lambda l,z:(((z-y)**2).clamp(max=9.)*M).sum((2,3))/s2+(l**2).sum(-1)/.25;lam=lam0.clone();z=pr(lam);c=ob(lam,z);dm=torch.full_like(c,1e-2);I=torch.eye(k,device=dev)
    for _ in range(it):
        G=torch.stack([(pr(lam+.01*I[j])-z)/.01 for j in range(k)],-1)*M[...,None];G=G.reshape(E,J,n*d,k);R=((y-z)*M).reshape(E,J,n*d,1);H=G.mT@G/s2+I/.25;g=(G.mT@R)[...,0]/s2-lam/.25;H=H+dm[...,None,None]*torch.diag_embed(H.diagonal(dim1=-2,dim2=-1));new=(lam+torch.linalg.solve(H,g.unsqueeze(-1))[...,0]).clamp(-.85,1.5);z1=pr(new);c1=ob(new,z1);b=c1<c
        lam=torch.where(b[...,None],new,lam);z=torch.where(b[...,None,None],z1,z);c=torch.where(b,c1,c);dm=torch.where(b,dm/3,dm*10).clamp(1e-6,1e8)
    return lam,c
def infer2(net,parts,y,mask,n,it=12):
    a,ca=infer(net,parts,y,mask,torch.zeros(E,y.shape[1],k,device=dev),n,it);b,cb=infer(net,parts,y,mask,torch.full((E,y.shape[1],k),-.15,device=dev),n,it);return torch.where((ca<=cb)[...,None],a,b)
# ---------- evaluation sets (identical for all methods) ----------
t0=time.time();NE=500;ES=[]
for s in o.seeds:
    r=np.random.default_rng(s+7000);q,v,u=sample(r,NE);S=dict(q=q,v=v,u=u,meta=[],lam=[],y=[],anc=[],cq=[],cv=[],cu=[],cy=[],cf=[]);single=np.stack([f(q,v,u,t) for t in tasks]);S['single']=single
    for reg,c in [('single',1)]+[(g,c) for g in('seen','unseen') for c in(2,3,4)]:
        for t in range(o.tasks):
            js=r.choice(k,c,replace=False);lam=np.zeros(k);lam[js]=r.choice(LV if reg!='unseen' else NEW,c);mg=int(g_ in js and(0 in js or 1 in js));S['meta'].append((reg,c,t,mg));S['lam'].append(lam);S['y'].append(f(q,v,u,lam));S.setdefault('dx',[]).append(np.stack([f(q,v,u,lam[a]*np.eye(k)[a])-single[0] if lam[a] else np.zeros((NE,d)) for a in range(k)]));j=js[np.argmax(np.abs(lam[js]))];S['anc'].append(1+4*j+np.argmin(np.abs(LV-lam[j])))
            if reg!='single' and c>=3:a,b,w=sample(r,20);S['cq'].append(a);S['cv'].append(b);S['cu'].append(w);S['cy'].append(f(a,b,w,lam)+0.);S['cf'].append(f(a,b,w,0*lam))
    S['noise']=r.normal(size=np.shape(S['cy']))*SIG;ES.append(S)
st=lambda z:np.stack([np.asarray(S[z]) for S in ES]);q,v,u,lamE=st('q'),st('v'),st('u'),st('lam');NTk=lamE.shape[1];yE=T(st('y')/sc[:,None]);okE=((yE-T(ym)[:,None]).abs().amax(-1)<10);xE,xqE,uE=fx(q,v),fq(q),T(u);meta=[S['meta'] for S in ES];sidx=[i for i,z in enumerate(meta[0]) if z[0]!='single' and z[1]>=3]
cq,cv,cu=st('cq'),st('cv'),st('cu');JC=cq.shape[1];fl=lambda z:z.reshape(E,JC*20,-1);cX,cXq,cU=fx(fl(cq),fl(cv)),fq(fl(cq)),T(fl(cu));cY=T(st('cy')/sc[:,None]+st('noise'));cF0=T(fl(st('cf'))/sc);dxE=T(st('dx')/sc[:,None,None]);singleE=T(st('single')/sc[:,None]);ancE=torch.as_tensor(st('anc'),device=dev);print('evaluation sets %.0fs'%(time.time()-t0),flush=True)
R=[];C=[]
def err(z,i):b=okE[:,i,:,None];return ((((z-yE[:,i])**2)*b).sum((1,2))/(b.sum((1,2))*d).clamp(min=1)).sqrt().cpu().numpy()
def rec(nm,i,K,er,le=None):
    for a,s in enumerate(o.seeds):g,c,t,mg=meta[a][i];R.append((o.env,s,nm,g,c,t,mg,K,float(er[a]),float('nan') if le is None else float(le[a])))
@torch.no_grad()
def evaluate(nm,net):
    ex=lambda l:l[:,None].expand(E,NE,k);LE=T(lamE);off=torch.arange(E,device=dev)
    if nm!='rte':p=net.parts(xE,xqE,uE)
    for i in range(NTk):
        if nm=='rte':a=ancE[:,i];pp=net.parts(xE,uE,singleE[off,a]);z=net.apply(pp,ex(LE[:,i]-T(tasks)[a]))
        else:z=net.apply(p,ex(LE[:,i]))
        rec(nm,i,'zero',err(z,i))
        if nm in('lft','sym','psd','psd2','lftx') and meta[0][i][0]!='single':   # exact singles + learned A (isolates the interaction rule); exact additive sum
            dx=dxE[:,i];tot=dx.sum(1);A=net.ops(p);l=LE[:,i];Mx=torch.einsum('ej,enjab->enab',l,A);h=sum(torch.einsum('e,enab,enb->ena',l[:,j],A[:,:,j],tot-dx[:,j]) for j in range(k));rec(nm,i,'oracle',err(singleE[:,0]+tot-torch.linalg.solve(torch.eye(d,device=dev)+Mx,h.unsqueeze(-1)).squeeze(-1),i))
            if nm=='lft':rec('xsum',i,'oracle',err(singleE[:,0]+tot,i))
    if nm=='rte':p=net.parts(xE,uE,singleE[:,0])
    # all n-shot problems at once: J = targets x context sizes
    nk=len(KS);mask=torch.zeros(E,JC,nk,20,device=dev)
    for a,n in enumerate(KS):mask[:,:,a,:n]=1
    rep=lambda z:z.view(E,JC,1,20,-1).expand(E,JC,nk,20,z.shape[-1]).reshape(E,JC*nk*20,-1);cp=net.parts(rep(cX),rep(cU),rep(cF0)) if nm=='rte' else net.parts(rep(cX),rep(cXq),rep(cU));yy=cY[:,:,None].expand(E,JC,nk,20,d).reshape(E,JC*nk,20,d);lh=infer2(net,cp,yy,mask.view(E,JC*nk,20),20).view(E,JC,nk,k)
    if nm=='add':   # span baseline: free ridge weights on all learned contrast functions
        h=cp[0].view(E,JC*nk,20,1+2*k,d);M=mask.view(E,JC*nk,20,1,1);G=(h[:,:,:,1:]*M).permute(0,1,2,4,3).reshape(E,JC*nk,20*d,2*k);rr=((yy-h[:,:,:,0])*M[...,0]).reshape(E,JC*nk,20*d,1);w=torch.linalg.solve(G.mT@G/(SIG**2+.02**2)+torch.eye(2*k,device=dev)/.25,G.mT@rr/(SIG**2+.02**2))[...,0].view(E,JC,nk,2*k)
    for a,i in enumerate(sidx):
        for b,n in enumerate(KS):
            rec(nm,i,n,err(net.apply(p,ex(lh[:,a,b])),i),(lh[:,a,b]-LE[:,i]).abs().mean(-1).cpu().numpy())
            if nm=='add':rec('span',i,n,err(p[0][:,:,0]+torch.einsum('ej,enjd->end',w[:,a,b],p[0][:,:,1:]),i))
# ---------- torque tracking, all episodes in lock-step ----------
def track(nm,net,lam,gain,seeds_ep,adapt):
    """lam (E,R,k) gain,seeds_ep,adapt (R). returns rms and saturated share, (E,R)"""
    Rn=lam.shape[1];W=E*Rn;models=[e.model(1+l) for l in lam.reshape(W,k)];A,om,ph,c=[np.empty((W,d)) for _ in range(4)]
    for i in range(W):g=np.random.default_rng(int(seeds_ep[i%Rn])+1000*int(o.seeds[i//Rn]));A[i],om[i],ph[i],c[i]=g.uniform(.3,.8,d)*(1 if d<7 else .5),g.uniform(1,2.5,d),g.uniform(0,2*np.pi,d),g.uniform(-.6,.6,d)
    des=lambda t:(c+A*np.sin(om*t+ph),A*om*np.cos(om*t+ph),-A*om**2*np.sin(om*t+ph));q,v,_=des(0.);lo,hi=e.cr.T;w=np.tile(gain,E)[:,None];cur=T(np.where(adapt[None,:,None],0.,lam));ad=np.flatnonzero(adapt);SE=np.zeros(W);sat=np.zeros(W);dead=np.zeros(W,bool);hist=[];rg=np.random.default_rng(5);scW=np.repeat(sc[:,0],Rn,0);UB=np.concatenate([np.zeros((1,m)),np.eye(m)]);S2=np.repeat(np.arange(W),m+1);m2=[models[i] for i in S2] if nm=='oracle' else None
    for t in range(o.track_len):
        qd,vd,acd=des(t*DT);ac=acd+2*w*(vd-v)+w*w*(qd-q)
        if nm=='oracle':y=((roll(m2,q[S2],v[S2],np.tile(.2*UB,(W,1))[:,None])[1][:,0]-v[S2])/DT).reshape(W,m+1,d);F=y[:,0];G=np.swapaxes((y[:,1:]-y[:,:1])/.2,1,2);u=np.linalg.solve(G,(ac-F)[...,None])[...,0]
        else:
            with torch.no_grad():
                qe,ve=q.reshape(E,Rn,nq),v.reshape(E,Rn,d);rp=lambda z:z[:,:,None].expand(E,Rn,m+1,z.shape[-1]).reshape(E,Rn*(m+1),-1);y=net.apply(net.parts(rp(fx(qe,ve)),rp(fq(qe)),T(UB)[None,None].expand(E,Rn,m+1,m).reshape(E,Rn*(m+1),m)),rp(cur)).view(E,Rn,m+1,d)*T(sc)[:,:,None];F=y[:,:,0];G=(y[:,:,1:]-y[:,:,:1]).mT;H=G.mT@G;H=H+1e-6*H.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None]*torch.eye(m,device=dev);u=torch.linalg.solve(H,G.mT@(T(ac).view(E,Rn,d)-F).unsqueeze(-1))[...,0].reshape(W,m).double().cpu().numpy()
        u=np.nan_to_num(u);sat+=((u<lo)|(u>hi)).any(1);u=np.clip(u,lo,hi);q1,v1=roll(models,q,v,u[:,None]);q1,v1=q1[:,0],v1[:,0]
        if len(ad) and nm!='oracle':
            hist.append((q.copy(),v.copy(),u,(v1-v)/DT/scW+SIG*rg.normal(size=v.shape)));hist=hist[-100:]
            if (t+1)%10==0 and t<200:
                z=[np.stack(h,1).reshape(E,Rn,len(hist),-1)[:,ad] for h in zip(*hist)];n=len(hist);fl_=lambda a:a.reshape(E,len(ad)*n,-1)
                with torch.no_grad():pp=net.parts(fx(fl_(z[0]),fl_(z[1])),fq(fl_(z[0])),T(fl_(z[2])));cur[:,ad]=infer2(net,pp,T(z[3]),torch.ones(E,len(ad),n,device=dev),n,5)
        q,v=q1,v1;bad=~np.isfinite(q).all(1)|(np.abs(np.nan_to_num(q,nan=99.)).max(1)>50);dead|=bad;q=np.where(bad[:,None],0.,q);v=np.where(bad[:,None],0.,v);SE+=((q-des((t+1)*DT)[0])**2).mean(1)
    return np.where(dead,5.,np.minimum(5.,np.sqrt(SE/o.track_len))).reshape(E,Rn),(sat/o.track_len).reshape(E,Rn)
arm=base in('ArmPayload','Arm7') and o.track>0
if arm:   # targets that the exact model can track without saturating the motors; same list for every method
    t0=time.time();nc=4*o.track;cand=np.zeros((E,nc,k))
    for a,s in enumerate(o.seeds):
        r=np.random.default_rng(s+900)
        for i in range(nc):js=r.choice(k,3,replace=False);cand[a,i,js]=r.choice(LV,3)
    _,sa=track('oracle',None,cand,np.full(nc,2.),np.arange(nc),np.zeros(nc,bool));pick=np.stack([np.concatenate([np.flatnonzero(sa[a]<.02),np.flatnonzero(sa[a]>=.02)])[:o.track] for a in range(E)]);TL=np.stack([cand[a,pick[a]] for a in range(E)]);GA=(2.,5.,15.);lamT=np.concatenate([TL]*len(GA),1);gT=np.repeat(GA,o.track);idT=np.tile(np.arange(o.track),len(GA))
    def dotrack(nm,net):
        ms=(False,) if nm=='oracle' else (False,True);x=np.concatenate([lamT]*len(ms),1);a_=np.repeat(ms,len(gT));rm,sa=track(nm,net,x,np.tile(gT,len(ms)),np.tile(idT,len(ms)),a_)
        for a,s in enumerate(o.seeds):
            for i in range(x.shape[1]):js=np.flatnonzero(x[a,i]);C.append((s,int(idT[i%len(gT)]),int(g_ in js and(0 in js or 1 in js)),float(gT[i%len(gT)]),nm+('+infer' if a_[i] else ''),float(rm[a,i]),float(sa[a,i])))
    dotrack('oracle',None);print('tracking targets %.0fs, oracle rms %.4f'%(time.time()-t0,np.mean([c[5] for c in C])),flush=True)
def show(nm):
    w=lambda reg,K:np.mean([z[8] for z in R if z[2]==nm and z[3]==reg and(reg=='single' or z[4]>2) and z[6]==0 and z[7]==K] or [np.nan]);print(f'  {nm:5s} single {w("single","zero"):.4f} | zero-shot seen {w("seen","zero"):.4f} new levels {w("unseen","zero"):.4f} | new levels n=5 {w("unseen",5):.4f} n=20 {w("unseen",20):.4f}',flush=True)
def save():
    csv.writer(open(f'{o.out}/{o.env}.csv','w',newline='')).writerows([('env','seed','method','levels','edits','task','mxg','k','err','lam_err')]+R)
    if C:csv.writer(open(f'{o.out}/track_{o.env}.csv','w',newline='')).writerows([('seed','task','mxg','gain','method','rms','sat')]+C)
for nm in o.methods:
    t0=time.time();net=train(nm);t1=time.time();evaluate(nm,net);t2=time.time()
    if arm and nm in('psd','lft','add','ctx'):dotrack(nm,net)
    torch.save(net.state_dict(),f'{o.out}/{o.env}_{nm}.pt');show(nm)
    if nm=='add':show('span')
    print(f'        train {t1-t0:.0f}s ({(t1-t0)/o.steps*1e3:.1f} ms/step for {E} seeds), evaluation {t2-t1:.0f}s, tracking {time.time()-t2:.0f}s'+(f', GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GB' if dev.type=='cuda' else ''),flush=True);save()
if C:print('  tracking, gain 2:',{z:round(float(np.mean([c[5] for c in C if c[4]==z and c[3]==2.])),4) for z in dict.fromkeys(c[4] for c in C)},flush=True)
open(f'{o.out}/{o.env}.done','w').close()
