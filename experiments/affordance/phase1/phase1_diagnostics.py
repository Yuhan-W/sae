"""Pre-test diagnostic fits and empirical training-size sensitivity using train/dev only."""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import phase1_inputs as q
import phase1_fit as f
from phase1_data import NTR,NDEV,DIRECTIONS,FAMILIES,SITES,PRIMARY,LAYERS,require,numeric,BASE,atomic_json,digest,file_hash
from experiments.visual_binding.common import atomic_npz,complete_shard

NAMES=("d","length","button_xy","relative_xy","arm_area","tip_gap","length_over_d","fixed_ratio")
def cue_features(data):
    d,l,bx,by,rx,ry,gap=np.moveaxis(data.cues,2,0)
    return dict(d=d[...,None],length=l[...,None],button_xy=np.stack([bx,by],2),relative_xy=np.stack([rx,ry],2),
                arm_area=data.area[0,:,:,0,None],tip_gap=gap[...,None],length_over_d=(l/d)[...,None])
def scalar_fit(x,y,indices,src,tgt,penalty=None,offset=0):
    h=x.shape[-1]
    train=f.triplet(x[indices],src).reshape(-1,h)
    goal=f.triplet(y[indices],src).ravel()-offset
    ridge=f.Ridge(train)
    val=f.triplet(x[NTR:],tgt)[:,1:].reshape(-1,h)
    truth=f.triplet(y[NTR:],tgt)[:,1:].ravel()-offset
    if penalty is None:
        p=ridge.project(val)
        error=np.array([np.mean((ridge.predict(p,goal,v)[:,0].clip(-64,64)-truth)**2) for v in f.GRID])
        penalty=f.best_lambda(error)
    b,w=ridge.original(goal,penalty)
    return dict(lam=penalty,w=w[:,0],b=b[0]+offset)
def apply(x,fit):
    return x@fit["w"]+fit["b"]
def component_score(pred,true):
    # [T, G, 3] and [G, 3]
    level=pred[:,:,1:]-true[:,1:]
    delta=pred[:,:,1:]-pred[:,:,:1]
    change=delta-[-16,16]
    return dict(level_rmse=np.sqrt(np.mean(level**2)),change_rmse=np.sqrt(np.mean(change**2)),
                level_r2=1-np.mean(level**2)/512,change_r2=1-np.mean(change**2)/256)
def cue_models(data):
    X=cue_features(data)
    d,l=data.cues[:,:,0],data.cues[:,:,1]
    summaries={}
    forecasts={}
    m=data.Y[0,:,:,0]
    for name,(tr,va) in DIRECTIONS.items():
        s,t=FAMILIES[tr],FAMILIES[va]
        forecast={}
        summary={}
        truth=f.triplet(m[NTR:],t)
        for cue in NAMES:
            if cue=="fixed_ratio":
                p=120*(l[NTR:]/d[NTR:]-1)
                lam=None
            else:
                model=scalar_fit(X[cue],m,np.arange(NTR),s,t)
                p=apply(X[cue][NTR:],model)
                lam=model["lam"]
            v=f.triplet(p,t)
            pred=v.clip(-64,64)
            score=component_score(pred[None],truth)
            score.update(lam=lam,clipped=int((abs(v)>64).sum()),raw=component_score(v[None],truth))
            summary[cue]=score
            forecast[cue]=pred
        summaries[name]=summary
        forecasts[name]=forecast
    return summaries,forecasts

def affine(x,y,newx):
    xx=x-x.mean()
    slope=np.sum(xx*(y-y.mean()))/np.sum(xx**2)
    return y.mean()+slope*(newx-x.mean())
def scale_check(data,name,train,dev):
    # Train and dev are frozen probe outputs, never analytic margin labels.
    a,b=(FAMILIES[v] for v in DIRECTIONS[name])
    L=data.cues[:,:,1]
    D=data.cues[:,:,0]
    cell=data.design[NTR:,0]
    held=data.design[:,2]
    out=[]
    scales={}
    for cue in (L-D,L/D):
        xt=f.triplet(cue[:NTR],a)
        xv=f.triplet(cue[NTR:],b)[:,1:]
        truth=np.take(dev,b,axis=2)[:,:,1:].clip(-64,64)
        labels=np.take(train,a,axis=2).clip(-64,64)
        pred=np.full_like(truth,np.nan)
        for length in (96,120,144):
            keep=held[:NTR]!=length
            test=held[NTR:]==length
            for i in range(len(truth)):
                pred[i,test]=affine(xt[keep],labels[i,keep],xv[test])
        require(np.isfinite(pred).all(),"Holdout coverage")
        out.append(((pred.clip(-64,64)-truth)**2).mean((0,2)))
    diff=out[1]-out[0]
    for l in (96,120,144):
        mask=held[NTR:]==l
        scales[str(l)]=[t[mask].mean() for t in out]+[diff[mask].mean()]
    return dict(additive_mse=out[0].mean(),ratio_mse=out[1].mean(),
                ratio_minus_additive=f.grouped_interval(diff,cell,2*128**2),by_scale=scales),diff
def halves(seed,rep,design):
    # One ordinary and one designated disagreement group within every geometry cell.
    rng=np.random.default_rng([f.SEED,seed,rep])
    z=np.array([[i*4+2*int(rng.integers(0,2))+r for r in (0,1)] for i in range(15)]).ravel()
    halves=(z,np.setdiff1d(np.arange(NTR),z))
    for ids in halves:
        require(np.array_equal(np.sort(2*design[ids,0]+design[ids,4]),np.arange(30)),
                "One group per disagreement stratum in each train cell required")
    return halves
def cosine(x,y):
    d=np.linalg.norm(x)*np.linalg.norm(y)
    return float(x.ravel()@y.ravel()/d) if d>0 else None
def subtraction(x,data):
    d,l=data.cues[:,:,0],data.cues[:,:,1]
    sa=FAMILIES["arm"]
    sr=FAMILIES["radial"]
    a,b=halves(710,0,data.design)
    length=[scalar_fit(x,l,h,sa,sa,offset=120) for h in (a,b)]
    distance=[scalar_fit(x,d,h,sr,sr,offset=120) for h in (b,a)]
    L=np.stack([apply(x[NTR:],z) for z in length])
    D=np.stack([apply(x[NTR:],z) for z in distance])
    w=np.mean([ld["w"]-dd["w"] for ld,dd in zip(length,distance)],axis=0)
    preds=L.mean(0)-D.mean(0)
    # Each L and d target is learned in 120-centered pixels. Bound only the final signed estimate for comparison.
    return preds,w,dict(lambda_L=[r["lam"] for r in length],lambda_d=[r["lam"] for r in distance],
                        component_rmse=[np.sqrt(((L.mean(0)-l[NTR:])**2).mean()),np.sqrt(((D.mean(0)-d[NTR:])**2).mean())])
def geometry(x):
    result={}
    means={}
    for name,cols in FAMILIES.items():
        z=f.triplet(x,cols)
        delta=z[:,1:]-z[:,:1]
        avg=delta[:NTR].mean(0)
        means[name]=delta[NTR:].mean(0)
        train=(delta[:NTR]-avg).reshape(2*NTR,-1)
        dev=(delta[NTR:]-avg).reshape(2*NDEV,-1)
        _,sv,vt=np.linalg.svd(train,full_matrices=False)
        tol=sv.max()*max(train.shape)*np.finfo(float).eps
        rank=int((sv>tol).sum())
        dev_ss=(dev**2).sum()
        dev_centered=dev-dev.mean(0)
        devvar=(dev_centered**2).sum()
        variance={}
        energy={}
        for k in (1,5,10,20,50):
            V=vt[:min(k,rank)].T
            variance[k]=((dev_centered@V)**2).sum()/devvar if devvar>0 else None
            energy[k]=((dev@V)**2).sum()/dev_ss if dev_ss>0 else None
        result[name]=dict(train_mean_norm=np.linalg.norm(avg,axis=1),dev_mean_norm=np.linalg.norm(means[name],axis=1),
                          rank=rank,train_sv=sv,dev_variance=variance,dev_energy=energy)
    result["dev_cos_by_sign"]=[cosine(r,a) for r,a in zip(means["radial"],means["arm"])]
    return result
def diagnostics(data,root,key,models):
    site,l=key
    sub=root/f"{site}_{l}"
    fid=f.read_json(root/"fit_run.json")["id"]
    require(complete_shard(sub,fid),"Fit shard")
    R=data.features(site,l)[0].mean(axis=3,dtype=float)
    # R has [90 groups, 7 levels, T templates, H features].
    aux={}
    geo=[]
    subvals=[]
    for i in range(R.shape[2]):
        geo.append(geometry(R[:,:,i]))
        subvals.append(subtraction(R[:,:,i],data))
    subtraction_pred=np.stack([s[0] for s in subvals])
    contrasts={}
    result=dict(geometry=geo,subtraction_fits=[s[2] for s in subvals])
    with np.load(sub/"fit.npz",allow_pickle=False) as wp,np.load(sub/"dev.npz",allow_pickle=False) as saved:
        for name,(a,b) in DIRECTIONS.items():
            t=FAMILIES[b]
            pred=saved[name+"_raw_levels"][:,0,:,:,0]
            train=saved[name+"_raw_train"][:,:,:,0]
            contrast,delta=scale_check(data,name,train,pred)
            direct=np.take(pred,t,axis=2).clip(-64,64)
            LmD=np.take(subtraction_pred,t,axis=2).clip(-64,64)
            goal=f.triplet(data.Y[0,NTR:,:,0],t)
            comp=component_score(LmD,goal)
            comp.update(endpoint_rmse_delta=comp["level_rmse"]-component_score(direct,goal)["level_rmse"],
                        rms_disagreement=np.sqrt(((LmD[:,:,1:]-direct[:,:,1:])**2).mean()),
                        cosine=[cosine(v[1],wp[name+"_w"][i,:,0]) for i,v in enumerate(subvals)])
            ce=saved[name+"_change_error"]
            real=(ce**2).mean((0,2))
            cue_minus_direct={}
            for tag,z in models[name].items():
                loss=((z[:,1:]-z[:,:1]-[-16.,16.])**2).mean(1)
                cue_minus_direct[tag]=f.grouped_interval(loss-real,data.design[NTR:,0],2*16640.)
                contrasts[name+"_"+tag]=loss-real
            contrasts[name+"_ratio_minus_additive"]=delta
            contrasts[name+"_LminusD"]=LmD
            result[name]=dict(subtraction=comp,scale=contrast,cue_change_mse_minus_direct=cue_minus_direct)
    return numeric(result),contrasts

def selected_halves(data,site,layer,path,ndraw=32):
    x=data.features(site,layer)[0].mean(axis=3,dtype=float)
    labels=data.Y[0,:,:,0]
    indices=np.stack([s for i in range(ndraw) for s in halves(731,i,data.design)])
    out={}
    with np.load(path/"fit.npz",allow_pickle=False) as fit:
        for name,(a,b) in DIRECTIONS.items():
            train,eval_cols=FAMILIES[a],FAMILIES[b]
            truth=f.triplet(labels[NTR:],eval_cols)
            res=[]
            for ids in list(indices)+[np.arange(NTR)]:
                preds=[]
                for t in range(x.shape[2]):
                    target=x[:,:,t]
                    lam=fit[name+"_lambda_level"][t,0]
                    w=scalar_fit(target,labels,ids,train,eval_cols,penalty=lam)
                    p=f.triplet(apply(target[NTR:],w),eval_cols)
                    preds.append(p.clip(-64,64))
                p=np.stack(preds)
                m=component_score(p,truth)
                out_delta=p[:,:,1:]-p[:,:,:1]
                same=(truth[:,1:]>=0)==(truth[:,:1]>=0)
                m["order"]=f.eligible_mean(.5+.5*np.sign(out_delta*[-16,16]),same).mean()
                res.append(m)
            out[name]=dict(full=res[-1],half_draws=res[:-1])
    return numeric(out),indices

def paired_behavior(data):
    """Order, truth and candidate diagnostics from the paired real/mirror/blank rows."""
    stats={}
    for tag,s in (("train",slice(0,NTR)),("dev",slice(NTR,None))):
        b=data.behavior[:,s]
        mass=data.mass[:,s]
        labels=data.Y[0,s]
        reach=labels[:,:,0]>=0
        side=labels[:,:,2]<0
        report={}
        for t,(j,tmpl) in enumerate(q.TEMPLATES):
            target=side if t>=4 else reach
            polarity=-1 if j=="reach_neg" else 1
            # Scores for reach have already been polarity-aligned, position is Left minus Right.
            r={}
            for truth in (False,True):
                m=target==truth
                z=b[2,:,:,t][m]*polarity
                r[str(truth)]=dict(n=int(m.sum()),mass=mass[2,:,:,t][m].mean(0),
                            blank_raw_margin=z.mean(0),blank_pair_margin=z.mean(),
                            first_listed_rate=(z*[1,-1]>=0).mean(0),blank_ties=(z==0).sum(0),
                            half_tie_first_rate=(.5+.5*np.sign(z*[1,-1])).mean(0))
            r["mirror_minus_original_aligned"]=np.mean(b[1,:,:,t]-b[0,:,:,t])
            r["blank_minus_original_aligned"]=np.mean(b[2,:,:,t]-b[0,:,:,t])
            report[j+"_"+tmpl]=r
        stats[tag]=report
    return numeric(stats)
def analyze(data,root,workers=5):
    fit=f.read_json(root/"results.json")
    require(fit["capture"]["run_id"]==data.run_id,"Capture identity")
    run=f.read_json(root/"fit_run.json")
    require(run["id"]==fit["id"] and run["config"]["archive"]==data.fingerprint,"Fit source")
    s,b=fit["selected"].rsplit("_",1)
    layer=int(b)
    summary,forecasts=cue_models(data)
    result={}
    paired={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={(site,l):pool.submit(diagnostics,data,root,(site,l),forecasts) for l in LAYERS for site in SITES}
        for key,task in tasks.items():
            r,contrasts=task.result()
            name=f"{key[0]}_{key[1]}"
            result[name]=r
            paired.update({name+"_"+k:v for k,v in contrasts.items()})
    curve,ids=selected_halves(data,s,layer,root/fit["selected"])
    for d in DIRECTIONS:
        for a,k in (("level_r2","endpoint"),("change_r2","change"),("order","order")):
            require(abs(curve[d]["full"][a]-fit["candidates"][fit["selected"]][d]["dev"][k])<1e-8,"Full refit")
    atomic_npz(root/"contrasts.npz",**paired,half_training_ids=ids,subtraction_ids=np.stack(halves(710,0,data.design)))
    atomic_json(root/"diagnostics.json",numeric(dict(fit=fit["id"],selected=fit["selected"],sites=result,
                source=file_hash(__file__),cue_baselines=summary,behavior=paired_behavior(data),
                curve=curve,split_hash=file_hash(root/"contrasts.npz"))))
    print("diagnostics complete",fit["selected"],file_hash(root/"diagnostics.json"),flush=True)
