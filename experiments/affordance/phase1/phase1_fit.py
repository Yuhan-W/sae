"""Training-only ridge fits, dev selection and paired block-shuffle calibration."""
from __future__ import annotations
import math, os, sys, time, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np
from scipy.stats import t as student, rankdata
import phase1_inputs as q
from phase1_data import (NTR,NDEV,Archive,DIRECTIONS,FAMILIES,PRIMARY,SITES,TEXT,
                         LEVELS,LAYERS,TARGETS,numeric,require,digest,BASE,file_hash,atomic_json,read_json)
from experiments.visual_binding.common import atomic_npz, finish_shard, complete_shard
GRID=10.**np.arange(-2,7)
SEED=20261211
DRAWS=200
NULL=("endpoint","change","order","x","half","relative")
DATAFILES=("metrics.json","fit.npz","dev.npz")
LIMITS=np.array([64.,224.,np.inf])
def bound(a):
    return np.clip(a,-LIMITS,LIMITS)
def bank():
    rng=np.random.default_rng(SEED)
    ix=np.empty((DRAWS,NTR,3),dtype=int)
    for row in ix:
        p=rng.permutation(NTR)
        swap=rng.integers(0,2,size=NTR)
        row[:,0]=p*3
        row[:,1]=p*3+1+swap
        row[:,2]=p*3+2-swap
    return ix.reshape(DRAWS,-1)
class Ridge:
    def __init__(self,tr,level=True,keep=None,scale=None):
        x=np.asarray(tr,dtype=np.float64)
        self.n,self.h=x.shape
        self.level=level
        self.keep=np.ptp(x,axis=0)>0 if level else keep
        self.mu=x[:,self.keep].mean(0) if level else np.zeros(self.keep.sum())
        self.sd=x[:,self.keep].std(axis=0,ddof=0) if level else scale
        require((self.sd>0).all(),"Invalid training scale")
        z=(x[:,self.keep]-self.mu)/self.sd
        u,self.s,vt=np.linalg.svd(z,full_matrices=False)
        self.ut=u.T
        self.v=vt.T
    def weights(self,y,penalty):
        yy=np.asarray(y,dtype=np.float64).reshape(self.n,-1)
        mean=yy.mean(0) if self.level else np.zeros(yy.shape[1])
        beta=(self.ut@(yy-mean))*self.s[:,None]/(self.s[:,None]**2+self.n*np.atleast_1d(penalty))
        return mean,beta
    def original(self,y,penalty):
        mean,beta=self.weights(y,penalty)
        w=np.zeros((self.h,beta.shape[1]))
        w[self.keep]=(self.v@beta)/self.sd[:,None]
        return mean-self.mu@w[self.keep],w
    def project(self,X):
        return ((X[:,self.keep].astype(float)-self.mu)/self.sd)@self.v
    def predict(self,proj,y,penalty):
        base,beta=self.weights(y,penalty)
        return base+proj@beta
def best_lambda(values):
    require(np.isfinite(values).all() and len(values)==len(GRID),"Penalty grid")
    return GRID[len(GRID)-1-np.argmin(values[::-1],axis=0)]
def triplet(a,cols):
    return np.take(a,cols,axis=1)
def solve_template(x,targets,source,other,permutation):
    # x [view, group, image, order, feature]. No activations outside original train enter an SVD.
    h=x.shape[-1]
    tr=triplet(x[0,:NTR],source).mean(axis=2,dtype=float)
    val=triplet(x[0,NTR:],other).mean(axis=2,dtype=float)
    ys=triplet(targets[0,:NTR],source)
    yt=triplet(targets[0,NTR:],other)
    a=ys.reshape(-1,3)
    f=Ridge(tr.reshape(-1,h))
    qv=f.project(val.reshape(-1,h))
    pred=np.stack([f.predict(qv,a,z).reshape(NDEV,3,3) for z in GRID])
    loss=((bound(pred)[:,:,1:]-yt[:,1:])**2).mean((1,2))
    lam=best_lambda(loss)
    b,w=f.original(a,lam)
    raw=x[:,NTR:].astype(float)@w+b
    train=x[0,:NTR].mean(2,dtype=float)@w+b
    paired=raw.mean(3)
    np.testing.assert_allclose(triplet(paired[0],other),f.predict(qv,a,lam).reshape(yt.shape),rtol=1e-6,atol=1e-6)
    yp=a[permutation].transpose(1,0,2).reshape(len(a),-1)
    shuffled=f.predict(qv,yp,np.tile(lam,DRAWS)).reshape(NDEV,3,DRAWS,3).transpose(2,0,1,3)
    # Signed difference-only diagnostic. Take training level scales and no centering or intercept.
    dt=(tr[:,1:]-tr[:,:1]).reshape(-1,h)
    dv=(val[:,1:]-val[:,:1]).reshape(-1,h)
    fd=Ridge(dt,False,f.keep,f.sd)
    pd=fd.project(dv)
    truth=np.tile([-16.,16.],NTR)
    truth_dev=np.tile([-16.,16.],NDEV)
    predictions=np.stack([fd.predict(pd,truth,z).ravel() for z in GRID])
    dloss=((predictions-truth_dev)**2).mean(1)
    ld=best_lambda(dloss)
    bd,wd=fd.original(truth,ld)
    require(bd[0]==0,"Difference intercept")
    return (dict(w=w,b=b,lambda_level=lam,loss=loss,kept=f.keep,mu=np.where(f.keep,tr.reshape(-1,h).mean(0),0.),
                 sd=tr.reshape(-1,h).std(axis=0),lambda_diff=ld,w_diff=wd[:,0],diff_loss=dloss),
            dict(raw_orders=raw,raw_levels=paired,raw_train=train,raw_difference=(dv@wd).reshape(NDEV,2)),
            shuffled)
def cat_dict(rows):
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}
def eligible_mean(z,mask):
    n=mask.sum(1)
    good=n>0
    return (z*mask).sum(-1)[...,good]/n[good]
def classweights(values,mask):
    p=float((values[mask]>0).mean())
    require(0<p<1,"Missing class")
    return np.where(values>0,.5/p,.5/(1-p))
def ba(pred,truth,mask):
    return eligible_mean((.5+.5*np.sign(pred*truth))*classweights(truth,mask),mask)
def eligible(target):
    x=target[:,1:,1]
    rel=target[:,1:,2]
    half=np.abs(x)>=12
    disagreement=x*rel<0
    same=(target[:,1:,0]>=0)==(target[:,:1,0]>=0)
    require(half.sum()==58 and half.any(1).sum()==29 and disagreement.sum()==30
            and disagreement.any(1).sum()==15 and same.sum()==42 and same.any(1).all(),"Dev eligibility")
    return half,disagreement,same
def metrics(a,target,baseline):
    # a [draws, templates, group, level, target] or [templates,group,level,target].
    # Target axis is m, x, relative side. Return template-averaged per-group values.
    half,rel,same=eligible(target)
    diff=target[:,1:,0]-target[:,:1,0]
    pred=a[...,1:,:]
    d=a[...,1:,0]-a[...,:1,0]
    m=(pred[...,0]-target[:,1:,0])**2
    change=(d-diff)**2
    x=(pred[...,1]-target[:,1:,1])**2
    result={"endpoint":1-m.mean(-1)/baseline[0],"change":1-change.mean(-1)/256,
            "order":eligible_mean(.5+.5*np.sign(d*diff),same),
            "x":1-x.mean(-1)/baseline[1],"half":ba(pred[...,1],target[:,1:,1],half),
            "relative":ba(pred[...,2],target[:,1:,2],rel)}
    return {k:v.mean(-2) for k,v in result.items()}
def grouped_interval(a,cell,width):
    """Diagnostic dev interval. Withhold a singleton and flag an empirical zero-variance fallback."""
    x=np.asarray(a)
    require(len(x)==len(cell) and x.ndim==1 and np.isfinite(x).all(),"Group values")
    ns=np.bincount(cell,minlength=15)
    r=dict(mean=x.mean(),n=len(x),cells=ns,lo=None,hi=None)
    if ns.min()<2:
        return dict(**r,method="unavailable")
    v=np.array([series.var(ddof=1)*len(series)/len(x)**2 for series in (x[cell==j] for j in range(15))])
    total=v.sum()
    if total==0:
        h=np.sqrt(np.log(40)/2*(np.broadcast_to(width,x.shape)**2).sum())/len(x)
        r.update(method="bounded",lo=x.mean()-h,hi=x.mean()+h)
    else:
        df=total**2/(v**2/(ns-1)).sum()
        h=student.ppf(.975,df)*math.sqrt(total)
        r.update(method="student",lo=x.mean()-h,hi=x.mean()+h)
    return r
def ranges(target,baseline,cell):
    half,rel,same=eligible(target)
    maximum=(np.abs(target[:,1:,:2])+[64,224])**2
    m,x=(maximum.mean(1)/baseline[:2]).T
    out={"endpoint":(cell,m),"change":(cell,16640/256),"order":(cell,1.),"x":(cell,x)}
    for name,values,mask in [("half",target[:,1:,1],half),("relative",target[:,1:,2],rel)]:
        out[name]=(cell[mask.any(1)],eligible_mean(classweights(values,mask),mask))
    return out
def pair_controls(clipped,cols,target,cell,baseline):
    # Clipped shape [template, view, dev group, level, target].
    ix=np.take(clipped,cols,axis=3)
    original,mirrored,blank=[ix[:,v] for v in range(3)]
    real=metrics(original,target,baseline)
    base=metrics(blank,target,baseline)
    meta=ranges(target,baseline,cell)
    controls={}
    for key in ("endpoint","x","half","relative"):
        c,w=meta[key]
        controls[key]=dict(blank=grouped_interval(base[key],c,w),
                           gain=grouped_interval(real[key]-base[key],c,2*w))
    half,rel,_=eligible(target)
    x=target[:,1:,1]
    rel_truth=target[:,1:,2]
    for key,k,truth,mask in [("half",1,x,half),("relative",2,rel_truth,rel)]:
        both=((original[:,:,1:,k]*truth)>0)&((mirrored[:,:,1:,k]*truth)<0)
        score=eligible_mean(both,mask).mean(0)
        controls[key]["mirror_both"]=grouped_interval(score,cell[mask.any(1)],1.)
        controls[key]["mirror_sum"]=eligible_mean(original[:,:,1:,k]+mirrored[:,:,1:,k],mask).mean()
    # Absolute response per template and edit. Pool template-edit observations for dev calibration.
    active={family:np.median(abs(clipped[:,0,:,ids[1]:ids[2]+1,0]-clipped[:,0,:,:1,0]))
            for family,ids in FAMILIES.items()}
    smallest=min(active.values())
    drift={}
    for key,change in (("arc",clipped[:,0,:,5:6,0]-clipped[:,0,:,:1,0]),
                       ("rotation",clipped[:,0,:,6:7,0]-clipped[:,0,:,:1,0]),
                       ("mirror",mirrored[:,:,1:,0]-original[:,:,1:,0])):
        tol=np.quantile(abs(change),.95,method="linear")
        drift[key]=dict(signed=change.mean(),absolute=grouped_interval(abs(change).mean((0,2)),cell,128.),
                        q95=tol,calibrated=tol<smallest,n_values=change.size)
    return dict(blank_and_sign=controls,active_median=active,drift=drift),real,meta
def ratio_corr(a,b):
    u=np.ravel(a).astype(float)
    v=np.ravel(b).astype(float)
    u-=u.mean()
    v-=v.mean()
    norm=np.linalg.norm(u)*np.linalg.norm(v)
    return float(u@v/norm) if norm>0 else None
def side_correlations(raw,target):
    result={}
    for tag,eligible_rows in (("reachable",target[:,1:,0]>=0),("unreachable",target[:,1:,0]<0)):
        # Weighted midrank. Each group contributes one total unit within this stratum.
        w=np.broadcast_to(1/np.maximum(eligible_rows.sum(1,keepdims=True),1),eligible_rows.shape)[eligible_rows]
        w=w/w.sum()
        def mid(a):
            _,index=np.unique(a[eligible_rows],return_inverse=True)
            counts=np.bincount(index,weights=w)
            return (np.cumsum(counts)-.5*counts)[index]
        rt=mid(target[:,1:,0])
        vals=[]
        for v in raw:
            rp=mid(v[:,1:,0])
            a=(rp-rp@w)*np.sqrt(w)
            b=(rt-rt@w)*np.sqrt(w)
            den=np.linalg.norm(a)*np.linalg.norm(b)
            vals.append(float(a@b/den) if den>0 else None)
        result[tag]=vals
    return result
def summarize_direction(data,key,direction,params,pred,shuffled):
    site,block=key
    source,other=(FAMILIES[k] for k in DIRECTIONS[direction])
    goal=triplet(data.Y[0,NTR:],other)
    center=triplet(data.Y[0,:NTR],source).mean((0,1))
    denom=((goal[:,1:]-center)**2).mean((0,1))
    require(denom[0]==512 and center[0]==0,"Wrong baseline")
    cell=data.design[NTR:,0]
    raw=pred["raw_levels"]
    clipped=bound(raw)
    target_levels=np.take(clipped[:,0],other,axis=2)
    raw_levels=np.take(raw[:,0],other,axis=2)
    all_null=metrics(bound(shuffled),goal,denom)
    null_array=np.stack([all_null[k].mean(-1) for k in NULL],axis=1)
    q95=np.quantile(null_array,.95,axis=0,method="linear")
    floors=np.maximum(q95,[0,0,.5,0,.5,.5])
    floors[2]=.5
    controls,real,meta=pair_controls(clipped,other,goal,cell,denom)
    delta=target_levels[:,:,1:,0]-target_levels[:,:,:1,0]
    change_error=delta-[-16.,16.]
    level_error=target_levels[:,:,1:,0]-goal[:,1:,0]
    raw_change=raw_levels[:,:,1:,0]-raw_levels[:,:,:1,0]
    raw_change_error=raw_change-[-16.,16.]
    same=eligible(goal)[-1]
    n=target_levels.shape[0]
    per_template=[]
    for k,arr in enumerate(target_levels):
        v=metrics(arr[None],goal,denom)
        per_template.append({name:x.mean() for name,x in v.items()})
    by_order=[]
    for o in range(pred["raw_orders"].shape[4]):
        a=bound(np.take(pred["raw_orders"][:,0,:,:,o],other,axis=2))
        v=metrics(a,goal,denom)
        by_order.append({k:s.mean() for k,s in v.items()})
    # Dev-only diagnostics of each family from the same level weights.
    own=triplet(data.Y[0,NTR:],source)
    own_pred=np.take(clipped[:,0],source,axis=2)
    own_den=((own[:,1:]-center)**2).mean((0,1))
    within=metrics(own_pred,own,own_den)
    rank=side_correlations(raw_levels,goal)
    behavior=data.behavior[0,NTR:,:,:4].mean((2,3))[:,other]
    diff_only=pred["raw_difference"]
    g_summaries={k:grouped_interval(arr,*meta[k]) for k,arr in real.items()}
    scores={k:v["mean"] for k,v in g_summaries.items()}
    raw_stats=metrics(raw_levels,goal,denom)
    polarity={}
    if n==4:
        for tag,indices in (("positive",slice(0,2)),("negative",slice(2,4))):
            polarity[tag]={k:z.mean() for k,z in metrics(target_levels[indices],goal,denom).items()}
    diag=dict(n_templates=n,lambda_level=params["lambda_level"],lambda_difference=params["lambda_diff"],
              n_features=params["kept"].sum(1),train_mean=center,denominator=denom,
              rmse=np.sqrt(np.mean(level_error**2)),change_rmse=np.sqrt(np.mean(change_error**2)),
              raw_change_rmse=np.sqrt(np.mean(raw_change_error**2)),signed_gain_mean=np.mean(delta/[-16,16]),
              predicted_change_by_sign=delta.mean((0,1)),change_error_bias=change_error.mean(),
              change_abs_error_q=np.quantile(abs(change_error),[.5,.9,.95,.99,1]),
              level_abs_error_q=np.quantile(abs(level_error),[.5,.9,.95,.99,1]),
              side_rank=rank,behavior_corr=ratio_corr(raw_levels[:,:,1:,0].mean(0),behavior[:,1:]),
              difference_only_rmse=np.sqrt(((diff_only-[-16,16])**2).mean()),
              difference_only_r2=1-((diff_only-[-16,16])**2).mean()/256,
              controls=controls,dev=scores,interval_preview=g_summaries,
              raw_dev={k:z.mean() for k,z in raw_stats.items()},
              saturation=np.sum(np.abs(raw)>LIMITS,axis=(0,2,3)),saturation_total=raw.shape[0]*NDEV*7,
              real_endpoint_clips=(np.abs(raw_levels[:,:,1:])>LIMITS).sum((0,1,2)),
              real_level_clips=(np.abs(raw_levels)>LIMITS).sum((0,1,2)),
              null_q95=dict(zip(NULL,q95)),floors=dict(zip(NULL,floors)),polarity=polarity,
              null_mean=dict(zip(NULL,null_array.mean(0))),per_template=per_template,by_order=by_order,
              within_family={k:z.mean() for k,z in within.items()})
    for name,mask in [("same",same),("crossing",~same)]:
        diag[name]=dict(changes=mask.sum(),groups=mask.any(1).sum(),
                        change_rmse=np.sqrt(eligible_mean(change_error**2,mask).mean()),
                        order=eligible_mean(.5+.5*np.sign(delta*[-16,16]),mask).mean(),
                        signed_gain=eligible_mean(delta/[-16,16],mask).mean())
    diag["position_rmse"]=np.sqrt(np.mean((target_levels[:,:,1:,1]-goal[:,1:,1])**2))
    pred.update(null_draws=null_array,change_error=change_error,level_error=level_error,
                **{"group_"+k:a for k,a in real.items()})
    return diag
def fit_one(data,site,block,permutation):
    x=data.features(site,block)
    metrics_all={}
    fits={}
    dev={}
    for direction,(a,b) in DIRECTIONS.items():
        pack=[solve_template(x[:,:,:,t],data.Y,FAMILIES[a],FAMILIES[b],permutation) for t in range(x.shape[3])]
        params=cat_dict([p[0] for p in pack])
        pred=cat_dict([p[1] for p in pack])
        shuffled=np.stack([p[2] for p in pack],axis=1)
        m=summarize_direction(data,(site,block),direction,params,pred,shuffled)
        metrics_all[direction]=m
        fits.update({direction+"_"+k:v for k,v in params.items()})
        dev.update({direction+"_"+k:v for k,v in pred.items()})
    return numeric(metrics_all),fits,dev
def select(all_metrics):
    def criterion(key):
        m=all_metrics[key].values()
        return (max(r["change_rmse"] for r in m),max(r["rmse"] for r in m),key[1],key[0]!="image_mean")
    eligible=[(s,l) for s in PRIMARY for l in LAYERS]
    return min(eligible,key=criterion)
def analyze(data,output,threads=6):
    start=time.monotonic()
    perm=bank()
    spec=dict(version="Q4-dev-v1",archive=data.fingerprint,run_id=data.run_id,
              software=dict(numpy=np.__version__,python=sys.version.split()[0],scipy=__import__("scipy").__version__),
              scripts={name:file_hash(BASE/name) for name in ("phase1_inputs.py","phase1_capture.py","phase1_data.py","phase1_fit.py")},
              seed=SEED,draws=DRAWS,permutation=digest(perm.tolist()),grid=GRID.tolist(),
              sites=SITES,blocks=LAYERS,primary=PRIMARY,slots=LEVELS,directions=DIRECTIONS,targets=TARGETS,
              null_keys=NULL,visual_per_template=data.vary,quantile="linear",group_ids=data.ids,views=q.VIEWS,
              control_design={"half_cutoff_px":12,"half_dev":[58,29],"relative_dev":[30,15],"same_dev":[42,30],
                 "BA":"Use inverse twice the eligible class frequency per endpoint. Average inside groups first.",
                 "ordering":"Each group averages eligible edits. Ties receive half credit.",
                 "mirror_sign":"Both original and reversed signs must be strictly correct.",
                 "drift":"Pool absolute template-edit changes. Use dev q95 below both family medians.",
                 "change_width_px2":16640,"single_edit_width_px2":20736,
                 "range_note":"The paired mean of (lo-ref+16)^2 and (hi-ref-16)^2 is convex. Its maximum over the eight clipped vertices is 16640.",
                 "dev_intervals":"Diagnostic only. No test decision or new method lock."})
    identifier=digest(spec)
    q.exact(output/"fit_run.json",dict(id=identifier,config=spec))
    metrics_all={}
    def worker(site,block):
        key=f"{site}_{block}"
        sub=output/key
        if not complete_shard(sub,identifier):
            result,wp,dev=fit_one(data,site,block,perm)
            atomic_json(sub/"metrics.json",result)
            atomic_npz(sub/"fit.npz",**wp)
            atomic_npz(sub/"dev.npz",**dev)
            finish_shard(sub,identifier,DATAFILES)
        require(complete_shard(sub,identifier) and set(read_json(sub/"complete.json")["files"])==set(DATAFILES),"Missing result")
        return (site,block),read_json(sub/"metrics.json")
    with ThreadPoolExecutor(max_workers=threads) as pool:
        tasks=[pool.submit(worker,s,l) for l in LAYERS for s in SITES]
        for fut in as_completed(tasks):
            key,m=fut.result()
            metrics_all[key]=m
            print(key,[[round(m[d]["dev"][k],4) for k in NULL] for d in DIRECTIONS],flush=True)
    require(len(metrics_all)==33,"Incomplete fit grid")
    s,l=select(metrics_all)
    chosen=f"{s}_{l}"
    with np.load(output/chosen/"dev.npz",allow_pickle=False) as saved:
        diagnostic={k:saved[k] for k in saved.files}
    for d in DIRECTIONS:
        z=diagnostic[d+"_null_draws"]
        require(z.shape==(200,6) and np.isfinite(z).all(),"Shuffle count")
    atomic_npz(output/"selected_dev.npz",**diagnostic,permutation=perm,targets=data.Y,
               design=data.design,behavior=data.behavior,mass=data.mass,cues=data.cues,area=data.area[0])
    document=dict(id=identifier,selected=chosen,candidates={f"{a}_{b}":v for (a,b),v in sorted(metrics_all.items())},
                  questions=data.question_counts,capture=data.summary,diagnostic_hash=file_hash(output/"selected_dev.npz"),
                  selected_hashes=read_json(output/chosen/"complete.json")["files"])
    atomic_json(output/"results.json",numeric(document))
    print("SELECTED",chosen,"in",round(time.monotonic()-start,1),"s",file_hash(output/"results.json"),flush=True)

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--run",required=True)
    args.add_argument("--workers",default=6,type=int)
    z=args.parse_args()
    require(z.run.isalnum() and 1<=z.workers<=10,"Analysis name or worker count")
    start=time.monotonic()
    archive=Archive()
    print("loaded",archive.fingerprint,"visual variation",archive.vary,"in",round(time.monotonic()-start,1),flush=True)
    analyze(archive,BASE/("fit_"+z.run),z.workers)
