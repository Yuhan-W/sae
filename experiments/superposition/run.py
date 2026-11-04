"""Train independent toy models; save every run and held-out measurement."""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent

def forward(x, w, b, relu=True):
    # Batch storage: x [instance, sample, n], w [instance, m, n].
    y = (x @ w.transpose(1, 2)) @ w + b[:, None, :]
    return y.relu() if relu else y

def sample(g, count, n, p):
    shape = (len(p), count, n)
    return torch.rand(shape, generator=g) * (torch.rand(shape, generator=g) < p[:, None, None])

def train(spec, seed, steps, batch, lr, weight_decay, evaluate, log_every=500, state_path=None):
    torch.manual_seed(seed)
    n, m = spec['n'], spec['m']
    p = torch.tensor(spec['p'], dtype=torch.float32)
    imp = torch.tensor(spec['importance'], dtype=torch.float32)
    if imp.ndim == 1: imp = imp[None].expand(len(p), -1)
    # Per-model Xavier initialization avoids dependence on sweep size.
    w = torch.nn.Parameter(torch.stack([torch.nn.init.xavier_normal_(torch.empty(m, n)) for _ in p]))
    b = torch.nn.Parameter(torch.zeros(len(p), n))
    g = torch.Generator().manual_seed(seed + 100000)
    opt = torch.optim.AdamW([w, b], lr=lr, weight_decay=weight_decay)
    logs = []
    start = time.time()
    for step in range(1, steps + 1):
        x = sample(g, batch, n, p)
        losses = ((forward(x, w, b, spec['model']=='relu') - x).square()*imp[:, None]).mean((1,2))
        opt.zero_grad(); losses.sum().backward(); opt.step()
        if step == 1 or step % log_every == 0 or step == steps:
            logs.append({'step':step,'loss':losses.detach().tolist()})
    if state_path is not None:
        torch.save({'w':w.detach(),'b':b.detach(),'optimizer':opt.state_dict(),'generator':g.get_state()},state_path)
    with torch.no_grad():
        metrics = evaluate_models(w,b,p,imp,spec['model']=='relu',evaluate,seed+900000)
    return w.detach().numpy(), b.detach().numpy(), logs, metrics, time.time()-start

def evaluate_models(w,b,p,imp,relu,count,seed):
    g=torch.Generator().manual_seed(seed)
    totals=torch.zeros(len(p),w.shape[2],dtype=torch.float64)
    active_err=totals.clone(); inactive_err=totals.clone(); active=totals.clone()
    sq_total=torch.zeros(len(p),dtype=torch.float64)
    # Monte Carlo standard errors concern test sampling, not training-seed variation.
    for offset in range(0,count,2048):
        x=sample(g,min(2048,count-offset),w.shape[2],p)
        err=(forward(x,w,b,relu)-x).square()
        totals+=err.sum(1).double(); active_err+=(err*(x>0)).sum(1).double()
        inactive_err+=(err*(x==0)).sum(1).double(); active+=(x>0).sum(1).double()
        weighted=(err*imp[:,None]).mean(2)
        sq_total+=weighted.double().square().sum(1)
    mse=totals/count
    loss=(mse*imp).mean(1)
    se=((sq_total/count-loss.square()).clamp_min(0)/count).sqrt()
    variance=p/3-p.square()/4
    baseline=variance*imp.mean(1)
    gram=w.transpose(1,2)@w
    norm=gram.diagonal(dim1=1,dim2=2).clamp_min(0).sqrt()
    interference=(gram.square().sum(2)-norm.pow(4)).clamp_min(0)/norm.square().clamp_min(1e-12)
    results=[]
    for k in range(len(p)):
        row={'loss':loss[k].item(),'test_se':se[k].item(),'constant_baseline':baseline[k].item(),
             'normalized_loss':(loss[k]/baseline[k]).item(),'norms':norm[k].tolist(),
             'interference':interference[k].tolist(),'mse':mse[k].tolist(),
             'active_mse':[v if c>0 else None for v,c in zip((active_err[k]/active[k].clamp_min(1)).tolist(),active[k].tolist())],
             'inactive_mse':[v if c<count else None for v,c in zip((inactive_err[k]/(count-active[k]).clamp_min(1)).tolist(),active[k].tolist())],
             'active_count':active[k].tolist(),'represented':int((norm[k]>.5).sum()),
             'represented_low':int((norm[k]>.25).sum()),'represented_high':int((norm[k]>.75).sum()),
             'gram':gram[k].tolist()}
        if w.shape[1]==1 and w.shape[2]==2:
            both=bool((norm[k]>.5).all())
            row['regime']='Shared' if both and (w[k,0,0]*w[k,0,1]<0) else ('Feature 1' if norm[k,0]>.5 and norm[k,1]<=.5 else ('Feature 2' if norm[k,1]>.5 and norm[k,0]<=.5 else 'Other'))
        results.append(row)
    return results

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config.json'));ap.add_argument('--pilot',action='store_true');ap.add_argument('--out');args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text());torch.set_num_threads(cfg['threads']);torch.use_deterministic_algorithms(True)
    out=Path(args.out) if args.out else ROOT/'results';out.mkdir(parents=True,exist_ok=True)
    allrows=[]; start=time.time()
    for name,spec in cfg['experiments'].items():
        for seed in (spec['seeds'][:1] if args.pilot else spec['seeds']):
            target=out/f'{name}_seed{seed}.json'
            if target.exists() and not args.pilot:
                saved=json.loads(target.read_text())
                if saved['config_sha256']!=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(): raise ValueError('Existing run has another config')
                allrows+=saved['rows'];continue
            steps=100 if args.pilot else cfg['steps']
            w,b,logs,metrics,seconds=train(spec,seed,steps,cfg['batch'],cfg['lr'],cfg['weight_decay'],2048 if args.pilot else cfg['test_samples'], state_path=None if args.pilot else out/f'{name}_seed{seed}_state.pt')
            rows=[]
            for k,metric in enumerate(metrics):
                rows.append(dict(experiment=name,seed=seed,index=k,p=spec['p'][k],n=spec['n'],m=spec['m'],model=spec['model'],importance=(spec['importance'][k] if isinstance(spec['importance'][0],list) else spec['importance']),w=w[k].tolist(),b=b[k].tolist(),**metric))
            result={'config_sha256':hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),'seconds':seconds,'steps':steps,'rows':rows,'training':logs}
            target.write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(out/f'{name}_seed{seed}.npz',w=w,b=b)
            allrows+=rows
            print(f'{name} seed={seed} models={len(rows)} steps={steps} seconds={seconds:.1f}',flush=True)
    (out/'all_runs.json').write_text(json.dumps(allrows)+'\n')
    (out/'environment.json').write_text(json.dumps({'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','threads':cfg['threads'],'deterministic':True,'total_seconds':time.time()-start},indent=2)+'\n')

if __name__=='__main__':main()
