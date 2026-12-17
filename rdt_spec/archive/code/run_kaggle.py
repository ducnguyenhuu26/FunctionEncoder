"""Launches all environments over the available GPUs. Finished environments are skipped, so it can be restarted at any time."""
import subprocess,sys,os,time,argparse,glob,shutil,torch
a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--per_gpu',type=int,default=2);a.add_argument('--seeds',type=int,default=5);a.add_argument('--out',default='results');a.add_argument('--methods',nargs='+',default=['psd','lft','add','ctx','rte']);a.add_argument('--envs',nargs='+',default=['Reacher_free','IDP_free','Vehicle','Satellite','PowerGrid','Enzyme','CartPole','Acrobot','Circuit'] if os.environ.get('RDT_SET')=='2' else ['Arm7','Quad3D_fixg','ArmPayload_fixg','AUV','Swimmer','Quad3D','ArmPayload']);o=a.parse_args()
os.chdir(os.path.dirname(os.path.abspath(__file__)));out=o.out+('_smoke' if o.smoke else '');os.makedirs(out,exist_ok=True);n=torch.cuda.device_count();print('GPUs:',[torch.cuda.get_device_name(i) for i in range(n)] or 'none (CPU)',flush=True)
if o.smoke:shutil.rmtree(out);os.makedirs(out)
slots=[i for _ in range(o.per_gpu) for i in range(max(n,1))];todo=[e for e in o.envs if not os.path.exists(f'{out}/{e}.done')];print('already finished:',[e for e in o.envs if e not in todo],'| to do:',todo,flush=True);run=[];bad=[];t0=time.time();pos={}
def cmd(e):
    c=[sys.executable,'-u','-W','ignore','gpu_suite.py','--env',e,'--out',out,'--methods',*o.methods,'--threads',str(max(1,(os.cpu_count() or 2)//max(1,len(slots)))),'--seeds']+[str(s) for s in range(2 if o.smoke else o.seeds)]
    if o.smoke:return c+['--steps','40','--N','600','--tasks','2','--track','2','--track_len','60','--batch','256']
    return c+(['--steps','40000','--N','48000','--width','512','--batch','4096'] if e=='Arm7' else ['--steps','8000'] if os.environ.get('RDT_SET')=='2' else [])
while todo or run:
    while todo and slots:
        g=slots.pop(0);e=todo.pop(0);lf=f'{out}/log_{e}.txt';fh=open(lf,'w');run.append((e,g,subprocess.Popen(cmd(e),stdout=fh,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g) if n else '',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')),fh));print(f'[{(time.time()-t0)/60:5.1f} min] start {e} on GPU {g}',flush=True)
    time.sleep(3)
    for e in [r[0] for r in run]:   # live progress
        with open(f'{out}/log_{e}.txt') as fh:fh.seek(pos.get(e,0));s=fh.read();pos[e]=fh.tell()
        for l in s.splitlines():
            if l.strip() and 'WARN' not in l:print(f'    {e:16s}| {l}',flush=True)
    for r in run[:]:
        if r[2].poll() is not None:
            run.remove(r);slots.append(r[1]);r[3].close();ok=os.path.exists(f'{out}/{r[0]}.done');bad+=[] if ok else [r[0]];print(f'[{(time.time()-t0)/60:5.1f} min] {r[0]}','FINISHED' if ok else 'FAILED',flush=True)
            if not ok:print(open(f'{out}/log_{r[0]}.txt').read()[-3000:],flush=True)
print('ALL DONE' if not bad else f'FAILED: {bad}',f'in {(time.time()-t0)/60:.1f} min',flush=True);sys.exit(bool(bad))
