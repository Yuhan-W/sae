"""Controlled TopK SAE experiment. CPU, float32, deterministic seeded data.

Run: python experiment.py --out /path/to/sae_experiment [--steps 8000]
The source-coefficient representation is an exact shortcut for pixel-space PCA:
the six rendering templates are orthonormal, so PCA can be computed in 6D.
"""
import argparse, copy, csv, json, platform, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def draw(n, seed):
    r=np.random.default_rng(seed)
    return ((r.random((n,6)) < .3)*r.uniform(.5,1.,(n,6))).astype('float32')

def templates():
    y,x=np.mgrid[-3:4,-3:4]
    masks=[(abs(y)<=0)&(abs(x)<=3), (abs(x)<=0)&(abs(y)<=3),
           (x*x+y*y>=4)&(x*x+y*y<=10), (x==0)|(y==0),
           x==y, (abs(x)<=1)&(abs(y)<=1)]
    P=np.zeros((1024,6),np.float32)
    for j,(cy,cx) in enumerate([(8,5),(8,15),(8,25),(23,5),(23,15),(23,25)]):
        im=np.zeros((32,32),np.float32)
        im[cy-3:cy+4,cx-3:cx+4]=masks[j]/np.linalg.norm(masks[j])
        P[:,j]=im.ravel()
    return P

class SAE(torch.nn.Module):
    def __init__(self,n,k,seeds):
        super().__init__(); self.n=n; self.k=k; self.seeds=seeds
        ds=[]
        for s in seeds:
            g=torch.Generator().manual_seed(1000+s)
            d=torch.randn(6,n,generator=g)
            d=d/d.norm(dim=0,keepdim=True); ds.append(d)
        d=torch.stack(ds)
        self.D=torch.nn.Parameter(d)
        self.E=torch.nn.Parameter(d.transpose(1,2).clone())
        self.be=torch.nn.Parameter(torch.zeros(len(seeds),n))
        self.bd=torch.nn.Parameter(torch.zeros(len(seeds),6))
    def forward(self,h):
        u=torch.bmm(h-self.bd[:,None,:],self.E.transpose(1,2))+self.be[:,None,:]
        v,idx=torch.topk(torch.relu(u),self.k,dim=-1)
        z=torch.zeros_like(u).scatter_(-1,idx,v)
        out=torch.bmm(z,self.D.transpose(1,2))+self.bd[:,None,:]
        return out,z

def encode_np(h,state):
    u=np.maximum((h-state['bd'])@state['E'].T+state['be'],0)
    ix=np.argpartition(u,-state['k'],axis=1)[:,-state['k']:]
    z=np.zeros_like(u); np.put_along_axis(z,ix,np.take_along_axis(u,ix,axis=1),axis=1)
    return z

def evaluate(state, data, out, label):
    a=data['test']; ac=data['cal']; Q=data['Q']; mu=data['mu']
    h=(a-mu)@Q; hc=(ac-mu)@Q
    z=encode_np(h,state); zc=encode_np(hc,state)
    hh=z@state['D'].T+state['bd']
    err=(hh-h)@Q.T
    C=Q@state['D']; norms=np.linalg.norm(C,axis=0)
    cos=C/(norms+1e-15)
    active=(z>1e-7).mean(0); alive=active>=1e-4
    alive_cal=(zc>1e-7).mean(0)>=1e-4
    matching=np.abs(cos).copy(); matching[:,~alive]=0
    ri,ci=linear_sum_assignment(-matching)
    fidelity=float(matching[ri,ci].mean())
    best=matching.max(1)
    purity=(cos*cos).max(0)
    energy=(z*z).mean(0)*norms**2
    mixture=float(energy[purity<.9].sum()/max(energy.sum(),1e-15))
    rec_sse=(err*err).sum(1)
    denom=float(((a-mu)**2).sum(1).mean())
    row=dict(label=label,N=state['n'],k=state['k'],seed=state['seed'],
        mse_per_latent=float(rec_sse.mean()/6),nmse=float(rec_sse.mean()/denom),
        pixel_mse=float(rec_sse.mean()/1024),l0=float((z>1e-7).sum(1).mean()),
        dead=int((active==0).sum()),near_dead=int((active<1e-4).sum()),
        recovery=fidelity,recovered_095=int((best>=.95).sum()),
        mixture_energy_fraction=mixture,best_step=state['best_step'])
    groups=[]
    for m in range(7):
        ix=(a>0).sum(1)==m
        groups.append(dict(label=label,N=state['n'],k=state['k'],seed=state['seed'],
            count=m,n=int(ix.sum()),mse_per_latent=float(rec_sse[ix].mean()/6)))
    # Single latent: calibrate each z_j = intercept + slope * a_i, then
    # replace just that coefficient with its predicted value at target t.
    # The latent index is selected on calibration edit MSE, never test data.
    target=.75; edits=[]; display={}
    for i in range(6):
        delta=target-a[:,i]; dc=target-ac[:,i]
        centered=ac[:,i]-ac[:,i].mean()
        slope=centered@zc/max(float(centered@centered),1e-12)
        intercept=zc.mean(0)-slope*ac[:,i].mean()
        target_z=np.maximum(intercept+target*slope,0)
        changes=target_z-zc
        scores=(changes**2).mean(0)*(C*C).sum(0)-2*(changes*dc[:,None]).mean(0)*C[i]+(dc*dc).mean()
        scores[~alive_cal]=np.inf
        j=int(np.argmin(scores))
        dz=target_z[j]-z[:,j]
        achieved=dz[:,None]*C[:,j]
        error=achieved.copy(); error[:,i]-=delta
        target_mse=float((error[:,i]**2).mean())
        collateral=float((np.delete(error,i,axis=1)**2).sum(1).mean())
        scale=float((delta**2).mean())
        # Geometry-only direction edit: true current source coefficient supplied.
        jdir=int(np.argmax(np.where(alive_cal,abs(cos[i]),-1)))
        v=C[:,jdir]*C[i,jdir]/max(float(C[:,jdir]@C[:,jdir]),1e-12)
        # Up to 3 fixed decoder directions, selected by OMP; fit a linear
        # source readout from just these latents using calibration data.
        selected=[]; residual=np.eye(6)[i].copy()
        for _ in range(min(3,alive_cal.sum())):
            scores2=np.abs(cos.T@residual); scores2[~alive_cal]=-1; scores2[selected]=-1
            selected.append(int(scores2.argmax()))
            weights=np.linalg.lstsq(C[:,selected],np.eye(6)[i],rcond=None)[0]
            residual=np.eye(6)[i]-C[:,selected]@weights
        v3=C[:,selected]@weights
        Xc=np.column_stack([np.ones(len(ac)),zc[:,selected]])
        reg=np.linalg.lstsq(Xc,ac[:,i],rcond=None)[0]
        pred=np.column_stack([np.ones(len(a)),z[:,selected]])@reg
        e3=(target-pred)[:,None]*v3; e3[:,i]-=delta
        edits.append(dict(label=label,N=state['n'],k=state['k'],seed=state['seed'],factor=i,
            latent=j,direction_latent=jdir,slope=float(slope[j]),intercept=float(intercept[j]),
            target_nmse=target_mse/scale,collateral_nmse=collateral/scale,
            edit_nmse=(target_mse+collateral)/scale,
            direction_nmse=float(((v-np.eye(6)[i])**2).sum()),
            group3_nmse=float((e3*e3).sum(1).mean()/scale),
            group3_direction_nmse=float((residual*residual).sum()),
            selected3=';'.join(map(str,selected))))
        if i==0:
            display=dict(edited_a=a+achieved,group3_a=a+e3+delta[:,None]*np.eye(6)[i],
                direction_a=a+delta[:,None]*v,latent=j)
    for key in ['edit_nmse','target_nmse','collateral_nmse','direction_nmse','group3_nmse','group3_direction_nmse']:
        row[key]=float(np.mean([e[key] for e in edits]))
    # Linear source readout baseline: exactly identifiable, supervised calibration.
    reg=np.linalg.lstsq(np.column_stack([np.ones(len(ac)),hc]),ac,rcond=None)[0]
    row['linear_readout_mse']=float(((np.column_stack([np.ones(len(a)),h])@reg-a)**2).mean())
    np.savez_compressed(out/'checkpoints'/f'{label}_analysis.npz',C=C,active=active,cos=cos,
        a=a[:128],reconstructed_a=(hh@Q.T+mu)[:128],
        **{k:(v[:128] if isinstance(v,np.ndarray) else v) for k,v in display.items()})
    return row,groups,edits

def writecsv(path,rows):
    if not rows:return
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=8000);p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--widths',type=int,nargs='+',default=[6,12,24,48])
    p.add_argument('--ks',type=int,nargs='+',default=[1,2,3,4,6]);args=p.parse_args()
    out=args.out
    for d in ['data','checkpoints','figures','code']:(out/d).mkdir(parents=True,exist_ok=True)
    train=draw(65536,101); val=draw(8192,102); cal=draw(8192,103); test=draw(32768,104)
    mu=train.mean(0); cov=np.cov(train,rowvar=False)
    eig,Q=np.linalg.eigh(cov);Q=Q[:,::-1].copy().astype('float32')
    P=templates();data=dict(train=train,val=val,cal=cal,test=test,mu=mu,Q=Q,P=P)
    np.savez_compressed(out/'data'/'dataset.npz',**data)
    h=torch.from_numpy((train-mu)@Q); hv=torch.from_numpy((val-mu)@Q)
    checks=dict(template_orthonormal_maxerror=float(abs(P.T@P-np.eye(6)).max()),
        pca_orthonormal_maxerror=float(abs(Q.T@Q-np.eye(6)).max()),
        pca_reconstruction_maxerror=float(abs(((test-mu)@Q)@Q.T+mu-test).max()),
        latent_pixel_isometry_error=float(abs(np.linalg.norm((test[:20]-mu)@Q,axis=1)**2-
            np.linalg.norm((test[:20]-mu)@P.T,axis=1)**2).max()),
        oracle_encoder_reconstruction_maxerror=float(abs((((test-mu)@Q)@Q.T+mu)-test).max()))
    assert max(checks.values())<1e-5,checks
    meta=dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),
        device='CPU',threads=1,steps=args.steps,batch_size=256,seeds=args.seeds,
        widths=args.widths,ks=args.ks,learning_rate=.001,optimizer='Adam',
        betas=[.9,.999],aux_loss=False,decoder_bias=True,decoder_norm='unit columns; projected gradient',
        initialization='isotropic decoder; encoder transpose; zero biases',checks=checks)
    (out/'data'/'metadata.json').write_text(json.dumps(meta,indent=2))
    rows=[];group_rows=[];edit_rows=[];hist=[]
    start=time.time()
    for n in args.widths:
      for k in args.ks:
        labelbase=f'N{n}_k{k}'
        if k>n:continue
        seeds=list(range(args.seeds));model=SAE(n,k,seeds)
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        gen=torch.Generator().manual_seed(2026)
        best=np.full(len(seeds),np.inf);beststates=[None]*len(seeds);beststeps=[0]*len(seeds)
        t0=time.time()
        for step in range(1,args.steps+1):
            progress=step/args.steps
            lr=.001 if progress<=.8 else .001*(1-.95*(progress-.8)/.2)
            for pg in opt.param_groups:pg['lr']=lr
            ix=torch.randint(len(h),(256,),generator=gen)
            batch=h[ix][None].expand(len(seeds),-1,-1)
            pred,z=model(batch); loss=((pred-batch)**2).mean((1,2)).sum()
            opt.zero_grad();loss.backward()
            with torch.no_grad():
                g=model.D.grad; d=model.D; g.sub_(d*(g*d).sum(1,keepdim=True))
            opt.step()
            with torch.no_grad():model.D.div_(model.D.norm(dim=1,keepdim=True).clamp_min(1e-12))
            if step==1 or step%500==0 or step==args.steps:
                with torch.no_grad():
                    pv,zv=model(hv[None].expand(len(seeds),-1,-1))
                    losses=((pv-hv)**2).mean((1,2)).numpy()
                    for s in seeds:
                        hist.append(dict(N=n,k=k,seed=s,step=step,val_mse=float(losses[s]),
                            l0=float((zv[s]>1e-7).sum(-1).float().mean()),lr=lr))
                        if losses[s]<best[s]:
                            best[s]=losses[s];beststeps[s]=step
                            beststates[s]={key:v[s].detach().numpy().copy() for key,v in model.state_dict().items()}
        for s in seeds:
            state=beststates[s];state.update(n=n,k=k,seed=s,best_step=beststeps[s])
            label=f'{labelbase}_s{s}'
            np.savez_compressed(out/'checkpoints'/f'{label}.npz',**state)
            row,gr,er=evaluate(state,data,out,label);rows.append(row);group_rows+=gr;edit_rows+=er
        writecsv(out/'data'/'runs.csv',rows);writecsv(out/'data'/'by_density.csv',group_rows)
        writecsv(out/'data'/'edits.csv',edit_rows);writecsv(out/'data'/'learning_curves.csv',hist)
        print(json.dumps(dict(group=labelbase,seconds=round(time.time()-t0,1),
            elapsed=round(time.time()-start,1),nmse=round(np.mean([r['nmse'] for r in rows[-len(seeds):]]),5),
            recovery=round(np.mean([r['recovery'] for r in rows[-len(seeds):]]),5),
            edit=round(np.mean([r['edit_nmse'] for r in rows[-len(seeds):]]),5))),flush=True)
    meta['elapsed_seconds']=time.time()-start
    (out/'data'/'metadata.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':main()
