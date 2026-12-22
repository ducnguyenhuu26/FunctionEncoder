"""Exact interaction size of every test target, recomputed with the simulator (no learning).

    python tools/rho.py ENV DATA

Reads DATA/e1/<env>_test.csv, writes DATA/rho_<env>.csv. Needs mujoco==4.1.0 (the pinned version).
num = |f_lam - f_sum|, den = |f_lam - f_0| in normalized units, rho = num / den, rec = recorded exact_sum error.
"""
import sys, json
sys.path.insert(0,".")
import numpy as np, pandas as pd
from rdt.envs import make_env; from rdt.rng import stream; from rdt.config import plan
e=sys.argv[1]; D=sys.argv[2]
d=pd.read_csv(f"{D}/e1/{e}_test.csv"); d=d[d.method=="exact_sum"]
N=48000 if e=="Arm7" else 16000
env=make_env(e); k=env.k; out=[]; mx=0
qs=plan()["query_stream"].get("test","test")
for s,g in d.groupby("seed"):
    q,v,u=env.sample(stream(int(s),"train","states"),N*(2+4*k)); q,v,u=q[:N],v[:N],u[:N]
    sc=env.f(q,v,u,np.zeros(k)).std(0)+1e-6
    q,v,u=env.sample(stream(int(s),"panel","query",qs),500); f0=env.f(q,v,u,np.zeros(k)); c={}
    for r in g.itertuples():
        l=np.array(json.loads(r.lam)); y=env.f(q,v,u,l); a=f0.copy()
        for j in np.flatnonzero(l):
            if (j,l[j]) not in c: z=np.zeros(k); z[j]=l[j]; c[j,l[j]]=env.f(q,v,u,z)-f0
            a=a+c[j,l[j]]
        num=np.sqrt((((y-a)/sc)**2).mean()); den=np.sqrt((((y-f0)/sc)**2).mean())
        mx=max(mx,abs(num-r.rmse)/r.rmse); out.append((e,s,r.task_id,num/den,num,den,r.rmse))
pd.DataFrame(out,columns="env seed task_id rho num den rec".split()).to_csv(f"{D}/rho_{e}.csv",index=False)
print(e,"max rel diff to recorded exact_sum",mx,"rho median",np.median([o[3] for o in out]))
