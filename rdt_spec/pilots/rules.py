# same checkpoint, three composition rules: implicit (ours), additive sum of own singles, sequential chaining of own single transforms (all orders averaged error)
import sys,os,itertools
env,ck,meth=sys.argv[1:4];src=open('gpu_suite.py').read().split('for nm in o.methods:')[0].split("arm=base in(")[0]
sys.argv=['x','--env',env,'--seeds','0','1','--N','16000','--track','0','--methods',meth,'--out','/tmp/rl'];exec(compile(src,'p','exec'),globals())
src2=open('gpu_suite.py').read()
net={'lft':LFT,'psd':Psd,'psd2':V2}[meth]().to(dev);net.load_state_dict(torch.load(ck));res={}
with torch.no_grad():
    B=[sample(np.random.default_rng(9000+s),400) for s in o.seeds];q,v,u=[np.stack(b) for b in zip(*B)];p=net.parts(fx(q,v),fq(q),T(u));r=np.random.default_rng(3)
    ap=lambda l:net.apply(p,T(l).expand(E,400,k));f0=ap(np.zeros(k));h=p[0];A=net.ops(p);I=torch.eye(d)
    for c in range(1,k+1):
        for _ in range(16 if c<k else 12):
            l=np.zeros(k);js=r.choice(k,c,replace=False);l[js]=r.choice(NEW,c);y=T(np.stack([f(*b,l) for b in B])/sc);rm=lambda z:((z-y)**2).mean((1,2)).sqrt().mean().item()
            add=f0+sum(ap(l*np.eye(k)[j])-f0 for j in js);ch=[]
            for od in list(itertools.permutations(js))[:6]:
                z=f0
                for j in od:z=torch.linalg.solve(I+l[j]*A[:,:,j],(z+l[j]*h[:,:,1+j]).unsqueeze(-1)).squeeze(-1)
                ch.append(rm(z))
            res.setdefault(c,[]).append((rm(ap(l)),rm(add),np.mean(ch),rm(f0)))
print(env,meth);[print('  edits',c,'implicit %.4f additive %.4f chained %.4f nominal %.4f'%tuple(np.mean(x,0))) for c,x in res.items()]
