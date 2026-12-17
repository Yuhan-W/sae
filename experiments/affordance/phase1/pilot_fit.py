"""Before viewing either pilot panel, fix both training-size readouts on the original settings."""
from __future__ import annotations
import os,time,sys
os.environ["CUDA_VISIBLE_DEVICES"]=""
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pilot_data as data
import phase1_fit as f
import phase1_dual as dual
from phase1_data import BASE,read_json,atomic_json,numeric,digest,require,file_hash
from experiments.visual_binding.common import atomic_npz,finish_shard,complete_shard
from pilot_data import PILOT,SITE,FAMILY,DIRECTIONS,PRIORS
DRAW=200
SEED=20261211
CHOICES=("n60","n120")
NAMES=("endpoint","change","order","x","half","relative")
def bank(n):
    rng=np.random.default_rng(SEED)
    out=[]
    for _ in range(DRAW):
        ids=rng.permutation(n)
        coins=rng.integers(2,size=n)
        out.append((3*ids[:,None]+np.stack([coins*0,coins+1,2-coins],1)).ravel())
    a=np.array(out)
    require(np.array_equal(np.sort(a,axis=1),np.broadcast_to(np.arange(3*n),a.shape)),"Null permutations")
    return a
def train(X,y,Z,lam,idx):
    """Independent dual check with fixed, target-specific penalties and block shuffles."""
    n=X.shape[0]
    model=f.Ridge(X)
    base,w=model.original(y,lam)
    projected=model.project(Z)
    truth=np.concatenate([y[:,None,:],y[idx].transpose(1,0,2)],axis=1)
    pred=model.predict(projected,truth.reshape(n,-1),np.tile(lam,len(idx)+1)).reshape(len(Z),len(idx)+1,3)
    np.testing.assert_allclose(pred[:,0],Z@w+base,atol=2.e-7,rtol=1.e-7)
    keep=np.ptp(X,axis=0)>0
    center=X[:,keep].mean(0)
    sd=X[:,keep].std(0,ddof=0)
    tr=(X[:,keep]-center)/sd
    z=(Z[:,keep]-center)/sd
    g=tr@tr.T
    prod=z@tr.T
    largest=0.
    for k,penalty in enumerate(lam):
        b=truth[:,:,k]
        dual_pred=b.mean(0)+prod@np.linalg.solve(g+n*penalty*np.eye(n),b-b.mean(0))
        largest=max(largest,float(abs(dual_pred-pred[:,:,k]).max()))
    require(largest<1.e-6,"Dual refit mismatch")
    return base,w,pred,largest
def cues(t):
    d,l,bx,by,rx,ry,gap=np.moveaxis(t.cues,2,0)
    return dict(d=d[...,None],length=l[...,None],button_xy=np.stack([bx,by],2),relative_xy=np.stack([rx,ry],2),
                arm_area=t.area[:,:,0,None],tip_gap=gap[...,None],length_over_d=(l/d)[...,None])
def cue_weights(training,src,template):
    y=training.y[:,src,0].reshape(-1)
    xc=cues(training)
    result={}
    for name,x in xc.items():
        a=x[:,src].reshape(len(y),-1)
        model=f.Ridge(a)
        lam=template[name]["lam"]
        b,w=model.original(y,lam)
        result[name]=dict(lam=lam,b=b.item(),w=w[:,0].tolist())
    return result
def predict_cues(weights,new):
    out={}
    for key,x in cues(new).items():
        w=weights[key]
        out[key]=x@np.array(w["w"])+w["b"]
    out["fixed_ratio"]=120*(new.cues[:,:,1]/new.cues[:,:,0]-1)
    return out
def scale_coefficients(train,src,raw):
    """Fit proxy scales to the probe's own clipped source outputs, holding out one base length."""
    length=train.cues[:,src,1]
    distance=train.cues[:,src,0]
    levels=train.design[:,2]
    values=raw[:,src,0].clip(-64,64)
    weights={}
    for held in (96,120,144):
        use=levels!=held
        require(use.sum()*3==len(train.ids)*2,"Two training scales")
        target=values[use].ravel()
        row={}
        for name,proxy in (("additive",length-distance),("ratio",length/distance)):
            x=proxy[use].ravel()
            centered=x-x.mean()
            slope=(centered@(target-target.mean()))/(centered@centered)
            row[name]=[target.mean()-slope*x.mean(),slope]
        weights[str(held)]=row
    return weights
def scale_errors(coeff,cues,design,dest,raw):
    length=cues[:,dest[1:],1]
    distance=cues[:,dest[1:],0]
    frozen=raw[:,dest[1:],0].clip(-64,64)
    out=np.full((len(frozen),2),np.nan)
    for held,params in coeff.items():
        rows=design[:,2]==int(held)
        for col,(name,proxy) in enumerate((("additive",length-distance),("ratio",length/distance))):
            bias,slope=params[name]
            z=np.clip(bias+slope*proxy[rows],-64,64)
            out[rows,col]=np.square(z-frozen[rows]).mean(1)
    require(np.isfinite(out).all(),"Unfilled scale loss")
    return out
def scale_summary(loss,design):
    def item(rows):
        additive,ratio=loss[rows].mean(0)
        return [additive,ratio,ratio-additive]
    return dict(overall=item(slice(None)),by_scale={str(k):item(design[:,2]==k) for k in (96,120,144)})
def drifting(v,cols):
    z=np.clip(v[:,:,:,0],-64,64)
    x=z[0]
    response={s:abs(x[:,i[1:]]-x[:,:1]) for s,i in FAMILY.items()}
    drift={"arc":x[:,5:6]-x[:,:1],"rotation":x[:,6:7]-x[:,:1],"mirror":z[1][:,cols[1:]]-x[:,cols[1:]]}
    return response,drift
def calibrate(training,dev,prefix,d,idx,params):
    a,b=DIRECTIONS[d]
    src,dest=FAMILY[a],FAMILY[b]
    X=training.x[0][:,src].reshape(-1,training.x.shape[-1])
    y=training.y[:,src].reshape(-1,3)
    z=dev.x[0][:,dest].reshape(-1,X.shape[-1])
    target=dev.y[:,dest]
    require(y[:,0].mean()==0 and np.mean(target[:,1:,0]**2)==512,"Endpoint weights")
    lam=PRIORS[d]
    offset,w,pred,err=train(X,y,z,lam,idx)
    full=dev.x@w+offset
    np.testing.assert_allclose(full[0][:,dest],pred[:,0].reshape(30,3,3),atol=1.e-7)
    scores=dual.quality(pred.transpose(1,0,2).reshape(DRAW+1,1,30,3,3),target,y.mean(0))
    observed=scores[0]
    samples=scores[1:]
    q95=np.quantile(samples,.95,axis=0)
    floor=np.maximum(q95,[0,0,.5,0,.5,.5])
    floor[2]=.5
    levels,drift=drifting(full,dest)
    active={k:np.median(v) for k,v in levels.items()}
    med=min(active.values())
    tol={k:np.quantile(abs(v),.95) for k,v in drift.items()}
    weights=cue_weights(training,src,params)
    report=dict(penalties=lam,train_center=y.mean(0),dual_error=err,dev=dict(zip(NAMES,observed)),
                null_q95=dict(zip(NAMES,q95)),floors=dict(zip(NAMES,floor)),active=active,q95=tol,
                calibrated={k:v<med for k,v in tol.items()},cues=weights)
    entries={prefix+"_"+k:v for k,v in dict(weight=w,offset=offset,old_dev_raw=full,null=samples).items()}
    return report,entries

def parity(report,values,d,dev,old_diag):
    root=BASE/"fit_v1"
    candidate=read_json(root/"results.json")["candidates"][SITE][d]
    pre="n60_"+d
    with np.load(root/SITE/"fit.npz",allow_pickle=False) as fit,np.load(root/SITE/"dev.npz",allow_pickle=False) as main:
        for src,dst in (("w","weight"),("b","offset")):
            np.testing.assert_allclose(fit[d+"_"+src][0],values[pre+"_"+dst],atol=1.e-8,rtol=1.e-8)
            # Reuse the original archived arrays only after comparing the independent refit.
            values[pre+"_"+dst]=fit[d+"_"+src][0].copy()
        np.testing.assert_array_equal(fit[d+"_lambda_level"][0],PRIORS[d])
        np.testing.assert_allclose(main[d+"_raw_levels"][0],values[pre+"_old_dev_raw"],atol=1.e-7,rtol=1.e-8)
        np.testing.assert_allclose(dev.x@values[pre+"_weight"]+values[pre+"_offset"],
                                   main[d+"_raw_levels"][0],atol=1.e-7,rtol=1.e-8)
        np.testing.assert_allclose(main[d+"_null_draws"],values[pre+"_null"],atol=1.e-7,rtol=1.e-8)
    for k in ("dev","floors","null_q95"):
        for j in NAMES:
            np.testing.assert_allclose(report[k][j],candidate[k][j],atol=1.e-8,rtol=1.e-8)
    for k,v in report["q95"].items():
        np.testing.assert_allclose(candidate["controls"]["drift"][k]["q95"],v,atol=1.e-7)
        require(candidate["controls"]["drift"][k]["calibrated"]==report["calibrated"][k],"Prior tolerance")
    for k,v in report["active"].items():
        np.testing.assert_allclose(candidate["controls"]["active_median"][k],v,atol=1.e-7)
    preds=predict_cues(report["cues"],dev)
    dest=FAMILY[DIRECTIONS[d][1]]
    for name,p in preds.items():
        z=p[:,dest].clip(-64,64)
        mse=np.square(z[:,1:]-z[:,:1]-[-16,16]).mean()
        np.testing.assert_allclose(1-mse/256,old_diag[name]["change_r2"],atol=1.e-7,rtol=1.e-7)
def run(tag):
    start=time.monotonic()
    out=PILOT/("freeze_"+tag)
    out.mkdir(exist_ok=False)
    original,dev=data.primary()
    capture=data.inputs()
    add=data.subset(capture,"addtrain")
    require(not(set(add.ids)&set(original.ids+dev.ids)) and len(dev.ids)==30,"Training identity")
    old_analysis=read_json(BASE/"fit_v1"/"diagnostics.json")
    require(old_analysis["fit"]==read_json(BASE/"fit_v1"/"results.json")["id"],"Cue origin")
    methods=data.scripts()
    params={};store={}
    for key,training in zip(CHOICES,(original,data.combine(original,add)),strict=True):
        n=len(training.y)
        require(n==int(key[1:]),"Training group count")
        ix=bank(n)
        if n==60:
            np.testing.assert_array_equal(ix,f.bank())
        store[key+"_map"]=ix
        store[key+"_training_cues"]=training.cues
        store[key+"_training_design"]=training.design
        store[key+"_training_area"]=training.area
        params[key]={}
        for d in DIRECTIONS:
            fixed=old_analysis["cue_baselines"][d]
            result,weights=calibrate(training,dev,key+"_"+d,d,ix,fixed)
            store.update(weights)
            if key=="n60":
                parity(result,store,d,dev,fixed)
            prefix=key+"_"+d
            src,dest=(FAMILY[i] for i in DIRECTIONS[d])
            raw=training.x[0]@store[prefix+"_weight"]+store[prefix+"_offset"]
            store[prefix+"_raw_train"]=raw
            coeff=scale_coefficients(training,src,raw)
            old_loss=scale_errors(coeff,dev.cues,dev.design,dest,store[prefix+"_old_dev_raw"][0])
            result["scale_coefficients"]=coeff
            result["dev_scale"]=scale_summary(old_loss,dev.design)
            if key=="n60":
                with np.load(BASE/"fit_v1"/SITE/"dev.npz",allow_pickle=False) as ref:
                    np.testing.assert_allclose(raw,ref[d+"_raw_train"][0],atol=1.e-7,rtol=1.e-8)
                original_scale=old_analysis["sites"][SITE][d]["scale"]["by_scale"]
                for k,v in result["dev_scale"]["by_scale"].items():
                    np.testing.assert_allclose(v,original_scale[k],atol=1.e-7,rtol=1.e-8)
            params[key][d]=result
        print("FROZEN",key,flush=True)
    atomic_npz(out/"weights.npz",**store)
    record=dict(stage="Before panel access",tag=tag,capture=capture.run,job=os.environ.get("SLURM_JOB_ID"),
            original=old_analysis["fit"],panels_scored=0,model=SITE,seed=SEED,shuffles=DRAW,methods=methods,
            provenance={"n60":"Archived primary weights checked against independent refit",
                        "n120":"New fit on original and addtrain groups with fixed primary penalties"},
            original_training=original.ids,add_training=add.ids,old_dev=dev.ids,add_rows=add.rows,
            weights=file_hash(out/"weights.npz"),settings=params,seconds=time.monotonic()-start)
    doc=numeric(record)
    atomic_json(out/"parameters.json",doc)
    identifier=digest(doc)
    finish_shard(out,identifier,("parameters.json","weights.npz"))
    require(complete_shard(out,identifier),"Parameter seal")
    print("FREEZE",identifier,"marker",file_hash(out/"complete.json"),flush=True)
if __name__=="__main__":
    require(len(sys.argv)==2 and sys.argv[1].isalnum(),"New parameter ID")
    run(sys.argv[1])
