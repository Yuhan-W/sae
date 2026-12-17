"""A separate train-only diagnostic with nested selection and held-out groups."""
from __future__ import annotations
import os,sys,time,json
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import phase1_inputs as q
import phase1_capture as capture
from phase1_inputs import BASE,require,read_json,file_hash,digest,atomic_json
from phase1_data import numeric,PRIMARY,LAYERS,FAMILIES,DIRECTIONS
from experiments.visual_binding.common import complete_shard,atomic_npz

CANDIDATES=tuple(f"{s}_{b}" for s in PRIMARY for b in LAYERS)
GRID=10.**np.arange(-2,7)
SEED=(20261213,422)
REPEATS=8
CHECKS=("endpoint","change","order","gain","amplitude_mse","center_mse","offset_mse")
def read_training_site(p,visual_t,sites):
    require(sites.count("image_mean")==1,"Unique pooled site required")
    pool_index=sites.index("image_mean")
    a=p["final"]
    require(a.shape[:3]==(7,12,3),"Text shape")
    h=a.shape[-1]
    f=a[:,:8].reshape(7,4,2,3,h).mean(2,dtype=float)
    visual=p["visual"]
    require(visual.shape==(7,3,len(sites),h),"Visual shape")
    v=visual[:,:,pool_index][:,None]
    if visual_t==4:
        v=np.repeat(v.astype(float),4,axis=1)
        for j in range(7):
            name="order_visual_"+str(j)
            if name in p:
                v[j]=p[name][:8,:,pool_index].reshape(4,2,3,h).mean(1,dtype=float)
    else:
        require(visual_t==1 and not any(k.startswith("order_visual_") for k in p),"Visual template count")
    return f,v
def train_source(version):
    """Bind the complete capture, then use only the 60 original training groups."""
    cap=BASE/"captures"
    require(cap.resolve()==capture.RUNTIME_DIR.resolve(),"Capture location")
    summary=read_json(cap/"summary.json")
    meta=read_json(cap/"run.json")
    run=meta["run_id"]
    base=BASE/("fit_"+version)
    require((BASE/("fit_"+version+".code")).read_text().strip()=="0","Verified fit required")
    spec=read_json(base/"fit_run.json")
    require(digest(spec["config"])==spec["id"] and spec["config"]["run_id"]==run,"Fit binding")
    require(read_json(base/"analysis_spec.json")["input"]==file_hash(cap/"summary.json"),"Capture summary")
    require(run==digest(meta["config"])==summary["run_id"] and summary["groups"]==90,"Capture ID")
    require(file_hash(BASE/"phase1_inputs.py")==spec["config"]["scripts"]["phase1_inputs.py"] and
            file_hash(BASE/"phase1_data.py")==spec["config"]["scripts"]["phase1_data.py"],"Pinned imports")
    require(file_hash(capture.__file__)==spec["config"]["scripts"]["phase1_capture.py"]==meta["config"]["source_sha"],
            "Capture source hash")
    require(list(capture.SITES)==meta["config"]["sites"]==spec["config"]["sites"][:len(capture.SITES)],
            "Capture site order")
    markers=read_json(cap/"index.json")["markers"]
    require(summary["markers"]==digest(markers),"Shards")
    groups=[g for g in q.groups()[1] if g["split"]=="train"]
    require(len(groups)==60 and [g["group_id"] for g in groups]==spec["config"]["group_ids"][:60],"Training IDs")
    visual_t=4 if spec["config"]["visual_per_template"] else 1
    features={k:np.empty((60,7,visual_t if k.startswith("image") else 4,3584),dtype=np.float64) for k in CANDIDATES}
    labels=np.array([[g["images"][name]["m"] for name in q.LEVELS] for g in groups],dtype=float)
    design=np.array([[g["cell"],int(g["disagree"])] for g in groups])
    for i,g in enumerate(groups):
        gid=g["group_id"]
        sub=cap/"groups"/gid/"original"
        require(complete_shard(sub,run) and markers[gid+"/original"]==file_hash(sub/"complete.json"),"Training shard")
        with np.load(sub/"features.npz",allow_pickle=False) as p:
            f,v=read_training_site(p,visual_t,capture.SITES)
            for index,b in enumerate(LAYERS):
                features[f"image_mean_{b}"][i]=v[:,:,index]
                features[f"final_reach_{b}"][i]=f[:,:,index]
    require(all(np.isfinite(z).all() for z in features.values()),"Finite train data")
    return features,labels,design,dict(capture=run,fit=spec["id"],ids=[g["group_id"] for g in groups])
def partitions(design,repeats=REPEATS):
    require(design.shape==(60,2) and np.array_equal(np.bincount(2*design[:,0]+design[:,1]),np.full(30,2)),"Strata")
    result=[]
    for rep in range(repeats):
        rng=np.random.default_rng([*SEED,rep])
        ring=np.empty((4,15),dtype=int)
        for c in range(15):
            first=int(rng.integers(2))
            for a in (0,1):
                ids=np.flatnonzero((design[:,0]==c)&(design[:,1]==a))
                ring[(first+a)%2::2,c]=rng.permutation(ids)
        for k in range(4):
            te=ring[k]
            val=ring[(k+1)%4]
            tr=ring[[(k+2)%4,(k+3)%4]].ravel()
            require(np.array_equal(np.sort(np.r_[tr,val,te]),np.arange(60)),"Partition overlap")
            require(np.array_equal(np.sort(2*design[tr,0]+design[tr,1]),np.arange(30)),"Training balance")
            require(np.all(design[val,1]!=design[te,1]),"Validation balance")
            result.append((tr,val,te))
    return result
def estimates(a,y,b,penalties):
    """Predict a triplet table using the train Gram matrix and a training-only scale."""
    n=len(y)
    use=np.ptp(a,axis=0)>0
    u=a[:,use].astype(float)
    mean=u.mean(0)
    sd=u.std(0)
    z=(u-mean)/sd
    w=(b[:,use].astype(float)-mean)/sd
    lam=np.atleast_1d(penalties)
    val,vec=np.linalg.eigh(z@z.T)
    u=vec.T@(y-y.mean())
    coef=vec@(u[:,None]/(val[:,None]+n*lam[None,:]))
    pred=(w@z.T)@coef+y.mean()
    require(np.isfinite(pred).all(),"Finite dual solution")
    return pred.T.reshape(len(lam),-1,3).clip(-64,64)
def solve(x,y,ids,other,cols,target,lam=None):
    u=x[ids][:,cols]
    v=x[other][:,target]
    h=x.shape[-1]
    labels=y[ids][:,cols].ravel()
    truth=y[other][:,target]
    require(labels.mean()==0 and (truth[:,1:]**2).mean()==512,"Balanced margins")
    preds=[]; penalties=[]
    for t in range(x.shape[2]):
        trial=GRID if lam is None else lam[t:t+1]
        p=estimates(u[:,:,t].reshape(-1,h),labels,v[:,:,t].reshape(-1,h),trial)
        chosen=0
        if lam is None:
            losses=np.square(p[:,:,1:]-truth[:,1:]).mean((1,2))
            require(np.isfinite(losses).all(),"Finite loss")
            chosen=len(trial)-1-np.argmin(losses[::-1])
        preds.append(p[chosen])
        penalties.append(trial[chosen])
    return np.stack(preds),np.array(penalties)
def score(p,y):
    diff=p[:,:,1:]-p[:,:,:1]
    endpoint=p[:,:,1:]-y[:,1:]
    stay=(y[:,1:]>=0)==(y[:,:1]>=0)
    require(stay.any(1).all() and np.all(y[:,1:]-y[:,:1]==[-16.,16.]),"Eligible edits")
    order=((.5+.5*np.sign(diff*[-16,16]))*stay).sum(2)/stay.sum(1)
    center=p[:,:,1:].mean(2)
    amp=(p[:,:,2]-p[:,:,1])/2
    vals=np.stack([1-(endpoint**2).mean(2)/512,1-((diff-[-16,16])**2).mean(2)/256,
                  order,amp/16,(amp-16)**2,(center-p[:,:,0])**2,(center-y[:,0])**2],axis=-1)
    np.testing.assert_allclose((1-vals[:,:,0])*512,vals[:,:,4]+vals[:,:,6],atol=1.e-9)
    np.testing.assert_allclose((1-vals[:,:,1])*256,vals[:,:,4]+vals[:,:,5],atol=1.e-9)
    return vals.mean(0)
def key_for(scores,key):
    return (np.sqrt(256*(1-scores[:,1])).max(),np.sqrt(512*(1-scores[:,0])).max(),
            int(key.rsplit("_",1)[1]),key.startswith("final"))

def fold(inputs,labels,split):
    tr,val,te=split
    tuning=np.empty((6,2,15,len(CHECKS)),dtype=float)
    penalties={}
    for j,key in enumerate(CANDIDATES):
        x=inputs[key]
        for d,(a,b) in enumerate(DIRECTIONS.values()):
            src,target=FAMILIES[a],FAMILIES[b]
            p,lam=solve(x,labels,tr,val,src,target)
            tuning[j,d]=score(p,labels[val][:,target])
            penalties[(j,d)]=lam
    summaries=tuning.mean(2)
    winner=min(range(6),key=lambda j:key_for(summaries[j],CANDIDATES[j]))
    result=np.empty((6,2,2,2,15,len(CHECKS)))
    padded=np.zeros((6,2,4))
    for j,key in enumerate(CANDIDATES):
        x=inputs[key]
        for d,(a,b) in enumerate(DIRECTIONS.values()):
            src=FAMILIES[a]
            lam=penalties[(j,d)]
            padded[j,d,:len(lam)]=lam
            for k,train in enumerate((tr,np.r_[tr,val])):
                for h,test in enumerate((FAMILIES[b],src)):
                    p,again=solve(x,labels,train,te,src,test,lam)
                    require(np.array_equal(again,lam),"Changed penalty")
                    result[j,d,k,h]=score(p,labels[te][:,test])
    return winner,tuning,result,padded
def summary(tuning,held,choice):
    def summarize(r):
        v=r.reshape(-1,4,15,len(CHECKS)).mean((1,2))
        avg=r.mean((0,1))
        return dict(zip(CHECKS,avg)),v
    def describe(z):
        return {name:(float(val) if np.ndim(val)==0 else val) for name,val in zip(CHECKS,z)}
    rows={}
    for d,direction in enumerate(DIRECTIONS):
        z={}
        z["tune_30"]=summarize(tuning[np.arange(len(choice)),choice,d])[0]
        for tag,h in (("transfer",0),("within",1)):
            a,b=[summarize(held[np.arange(len(choice)),choice,d,n,h]) for n in range(2)]
            paired=b[1]-a[1]
            z[tag]=dict(n30=a[0],n45=b[0],difference=describe(paired.mean(0)),
                        per_repeat_change=paired[:,1],per_repeat_endpoint=paired[:,0],
                        per_repeat_order=paired[:,2])
        rows[direction]=z
    return rows
def crossfit(features,labels,design,threads,repeats=REPEATS):
    splits=partitions(design,repeats)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        rows=list(pool.map(lambda s:fold(features,labels,s),splits))
    choices,tuning,held,padded=[np.stack(k) for k in zip(*rows)]
    tr,val,te=[np.stack(k) for k in zip(*splits)]
    require(np.isfinite(tuning).all() and np.isfinite(held).all(),"Nonfinite outputs")
    fixed={key:summary(tuning,held,np.full(len(choices),j,dtype=int)) for j,key in enumerate(CANDIDATES)}
    doc=dict(n_folds=len(choices),repeats=repeats,seed=SEED,columns=CHECKS,directions=list(DIRECTIONS),
             candidates=CANDIDATES,frequencies=dict(zip(CANDIDATES,np.bincount(choices,minlength=6))),
             selected=summary(tuning,held,choices),fixed=fixed,
             choices=[dict(repeat=i//4,rotation=i%4,candidate=CANDIDATES[j]) for i,j in enumerate(choices)],
             caveat="This additional diagnostic is separate from the fixed 64 halves in the main analysis. The folds reuse groups. The 45-group refit includes tuning groups. Do not extrapolate a learning curve or use these scores for a decision.",
             convention="Held array indexes split, candidate, direction, train size [30,45], family [transfer,within], group, metric. Zero penalty denotes a missing template.")
    arrays=dict(train=tr,tune=val,held=te,choice=choices,penalty=padded,tune_scores=tuning,held_scores=held,
                design=design,margin=labels)
    return numeric(doc),arrays
def training_parity(inputs,y,version,fit_id):
    """After nested selection is complete, verify site identity on 60-group training predictions only."""
    root=BASE/("fit_"+version)
    errors={}
    for site,x in inputs.items():
        sub=root/site
        require(complete_shard(sub,fit_id),"Primary site fit record")
        with np.load(sub/"fit.npz",allow_pickle=False) as fit,np.load(sub/"dev.npz",allow_pickle=False) as saved:
            for name,(a,_) in DIRECTIONS.items():
                cols=FAMILIES[a]
                lam=fit[name+"_lambda_level"][:,0]
                ref=saved[name+"_raw_train"][:,:,:,0]
                check=x.transpose(2,0,1,3)@fit[name+"_w"][:,:,0][:,None,:,None]
                gap=np.max(np.abs(check[...,0]+fit[name+"_b"][:,0,None,None]-ref))
                require(gap<1.e-7,"Training tensor identity")
                ids=np.arange(60)
                pred,_=solve(x,y,ids,ids,cols,cols,lam)
                err=np.max(np.abs(pred-ref[:,:,cols].clip(-64,64)))
                require(err<1.e-6,"Full training refit")
                errors[site+"/"+name]=dict(raw=float(gap),dual_clipped=float(err))
    return errors
def run(version):
    start=time.monotonic()
    require(version.isalnum(),"Version identifier")
    target=BASE/("training_"+version)
    target.mkdir(exist_ok=False)
    inputs,y,design,ids=train_source(version)
    cpus=len(os.sched_getaffinity(0))
    workers=max(1,min(5,cpus,int(os.environ.get("SLURM_CPUS_PER_TASK",cpus))))
    print("Loaded",len(y),"original training groups",workers,"workers",flush=True)
    r,arr=crossfit(inputs,y,design,workers)
    r["training_parity"]=training_parity(inputs,y,version,ids["fit"])
    atomic_npz(target/"folds.npz",**arr)
    r.update(ids=ids,job=os.environ.get("SLURM_JOB_ID"),seconds=time.monotonic()-start,workers=workers,
             source=file_hash(__file__),scope=file_hash(BASE/"training-scope.md"),
             fold_hash=file_hash(target/"folds.npz"),numpy=np.__version__)
    atomic_json(target/"summary.json",numeric(r))
    import zipfile
    dest=BASE/("q4_p1_training_20261217_"+version+".zip")
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as f:
        for name in ("summary.json","folds.npz"):
            f.write(target/name,name)
    print("COMPLETE",dest.name,dest.stat().st_size,file_hash(dest),flush=True)
if __name__=="__main__":
    require(len(sys.argv)==2,"Expected one version string")
    run(sys.argv[1])
