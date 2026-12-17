"""results/*.csv -> tables (markdown, LaTeX, csv) and figures. Seeds are the unit of replication: mean +- sd over seeds; paired 95% bootstrap over seeds and targets."""
import csv,glob,os,sys,collections,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
D=sys.argv[1] if len(sys.argv)>1 else 'results';O=D+'/report';os.makedirs(O,exist_ok=True);rd=lambda p:[r for f in sorted(glob.glob(p)) for r in csv.DictReader(open(f))]
R=[r for r in rd(D+'/*.csv') if 'err' in r];C=[dict(r,env=os.path.basename(f)[6:-4]) for f in sorted(glob.glob(D+'/track_*.csv')) for r in csv.DictReader(open(f))]
if any(x['method']=='psd' for x in R):   # main method = psd; inside this file it is renamed to 'lft' ("Ours"), the free-A ablation to 'free'
    M_={'psd':'lft','psd+infer':'lft+infer','lft':'free','lft+infer':'free+infer'}
    for x in R+C:x['method']=M_.get(x['method'],x['method'])
NM=dict(free='Ours, free A',lft='Ours',add='Additive',ctx='Context',rte='Relational*',span='Span',lftx='Ours, A(q,v)');EN=[('Quad3D_fixg','Quad3D'),('ArmPayload_fixg','ArmPayload'),('AUV','AUV'),('Arm7','Arm7'),('Reacher_free','Reacher'),('IDP_free','Double pendulum'),('CartPole','CartPole'),('Acrobot','Acrobot'),('Vehicle','Vehicle'),('Satellite','Satellite'),('PowerGrid','Power grid'),('Enzyme','Enzyme chain'),('Circuit','Circuit (boundary)'),('Swimmer','Swimmer (boundary)'),('Quad3D','Quad3D + gravity change'),('ArmPayload','ArmPayload + gravity change')];md=['# Results','','Mean error over seeds (sd). Targets with 3-4 simultaneous changes. * our re-implementation; it receives the true anchor output.','']
V=collections.defaultdict(dict)
for r in R:
    if int(r['edits'])>=3 or r['levels']=='single':V[r['env'],r['levels'],r['k'],r['method'],r['mxg']][r['seed'],r['edits'],r['task']]=float(r['err'])
def ms(v):
    s=sorted({k[0] for k in v});a=[np.mean([x for k,x in v.items() if k[0]==z]) for z in s];return np.mean(a),(np.std(a,ddof=1) if len(a)>1 else 0.)
def ci(a,b):
    ks=sorted(set(a)&set(b));s=np.array([k[0] for k in ks]);d=np.array([a[k]-b[k] for k in ks]);u=np.unique(s);g=np.random.default_rng(0);return np.percentile([np.mean(np.concatenate([g.choice(d[s==q],(s==q).sum()) for q in g.choice(u,len(u))])) for _ in range(2000)],[2.5,97.5])
def table(title,name,lv,k,ml,mx='0',envs=EN):
    md.extend([f'## {title}','','| System | '+' | '.join(NM[m] for m in ml)+' | best baseline - ours, 95% CI |','|'+'---|'*(len(ml)+2)]);tex=[]
    for e,n in envs:
        c={m:V.get((e,lv,k,m,mx)) for m in ml}
        if not c['lft']:continue
        z={m:ms(v) for m,v in c.items() if v};b=min(z,key=lambda m:z[m][0]);base=[m for m in z if m not in('lft','lftx','free','xsum')];bb=min(base,key=lambda m:z[m][0]) if base else None;i=ci(c[bb],c['lft']) if bb else (np.nan,)*2
        md.append(f'| {n} | '+' | '.join('--' if m not in z else ('**' if m==b else '')+f'{z[m][0]:.3f} ({z[m][1]:.3f})'+('**' if m==b else '') for m in ml)+f' | {NM.get(bb)}: [{i[0]:.3f}, {i[1]:.3f}] |');tex.append(n+' & '+' & '.join('--' if m not in z else (r'\textbf{%.3f}' if m==b else '%.3f')%z[m][0]+r'{\scriptsize\,$\pm$\,%.3f}'%z[m][1] for m in ml)+r'\\')
    md.append('');open(f'{O}/{name}.tex','w').write('\n'.join(tex)+'\n')
Z=['lft','free','add','ctx','rte'];S=['lft','free','add','span','ctx','rte']
table('Single changes (sanity check; Relational is trivially 0 here)','single','single','zero',['lft','free','add','ctx']);table('Zero-shot, seen levels','zero_seen','seen','zero',Z);table('Zero-shot, new levels','zero_new','unseen','zero',Z)
for n in(3,5,10,20):table(f'n-shot, unknown target, n={n}, new levels',f'shot{n}_new','unseen',str(n),S)
table('Limit: gravity and mass change together, zero-shot, seen levels','gravity','seen','zero',Z,'1')
if C:
    md+=['## Torque tracking (rms error, rad; +infer = target unknown, identified online)','','| System | gain | '+' | '.join(['lft','add','ctx','lft+infer','add+infer','ctx+infer','oracle'])+' | add - lft, 95% CI |','|'+'---|'*10]
    for e,n in EN:
        for w in sorted({float(r['gain']) for r in C}):
            G=collections.defaultdict(dict)
            for r in C:
                if r['env']==e and float(r['gain'])==w:G[r['method']][r['seed'],'',r['task']]=float(r['rms'])
            if G.get('lft') and G.get('add'):i=ci(G['add'],G['lft']);md.append(f'| {n} | {w:g} | '+' | '.join('--' if m not in G else f'{ms(G[m])[0]:.4f} ({ms(G[m])[1]:.4f})' for m in['lft','add','ctx','lft+infer','add+infer','ctx+infer','oracle'])+f' | [{i[0]:.4f}, {i[1]:.4f}] |')
open(O+'/report.md','w').write('\n'.join(md)+'\n')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e8e8e8','axes.axisbelow':True,'legend.frameon':False,'pdf.fonttype':42});CO=dict(lft='#f47230',add='#257de0',ctx='#00b894',rte='#8e5bd0',span='#777777');MK=dict(lft='s',add='o',ctx='^',rte='D',span='v');ev=[x for x in EN[:-2] if V.get((x[0],'unseen','zero','lft','0'))]
if ev:
    nc=min(5,len(ev));nr=-(-len(ev)//nc);f,ax=plt.subplots(nr,nc,figsize=(2.3*nc,2.3*nr+.3),squeeze=False);[a.axis('off') for a in ax.flat[len(ev):]]
    for a,(e,n) in zip(ax.flat,ev):
        for m in['lft','add','span','ctx','rte']:
            p=[(x,*ms(V[e,'unseen',str(x),m,'0'])) for x in(3,5,10,20) if V.get((e,'unseen',str(x),m,'0'))]
            if p:x,y,s=np.array(p).T;a.plot(x,y,'-'+MK[m],color=CO[m],lw=2,ms=5,label=NM[m]);a.fill_between(x,y-s,y+s,color=CO[m],alpha=.15,lw=0)
        a.set_xscale('log');a.set_xticks([3,5,10,20],[3,5,10,20]);a.minorticks_off();a.set_ylim(0);a.set_title(n,loc='left',fontsize=9);a.set_xlabel('target transitions')
    ax[0][0].set_ylabel('prediction error');h,l=ax[0][0].get_legend_handles_labels();f.tight_layout(rect=(0,0,1,1-.25/nr));f.legend(h,l,loc='upper center',ncol=5);f.savefig(O+'/fig_nshot.pdf');f.savefig(O+'/fig_nshot.png',dpi=140)
print('\n'.join(md))
